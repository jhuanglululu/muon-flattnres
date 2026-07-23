"""Muon optimizer (single-GPU), vendored.

Muon = **M**oment**U**m **O**rthogonalized by **N**ewton-schulz. For a 2-D
weight matrix it takes the usual momentum buffer and replaces it with its
nearest (semi-)orthogonal matrix via a fixed-step Newton-Schulz iteration
before the update, which equalizes the update's singular values. It applies
only to hidden matmul weights; embeddings, the LM head, norm scales, and other
1-D / structurally-special params stay on AdamW.

Adapted from Keller Jordan's reference Muon (github.com/KellerJordan/Muon) and
the modded-nanoGPT single-GPU form: the ``max(1, rows/cols) ** 0.5`` update
scaling and the (3.4445, -4.7750, 2.0315) quintic coefficients are theirs.
The distributed all-gather is dropped — training here is single-GPU.

This project needs two things beyond the reference:

- **Batched Newton-Schulz.** flattnres' grouped weights are 3-D ``(G, d, e)``
  (a stack of ``G`` per-group matrices). The iteration works on the last two
  dims and batches over any leading dims, so each group slice is orthogonalized
  independently. Plain 2-D baseline weights are the ``G``-less special case.
- **One optimizer object for mixed groups.** The trainer keeps a single ``opt``
  and saves its state at every checkpoint, so this class also carries the
  AdamW-updated aux params in ``use_muon=False`` groups and applies a standard
  AdamW step to them — one integer-keyed ``state`` dict, saved like any other.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch.optim.optimizer import Optimizer


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int) -> torch.Tensor:
    """Newton-Schulz iteration returning an approximately (semi-)orthogonal
    matrix with the same shape as ``G``.

    Operates on the last two dims and batches over all leading dims, so a 3-D
    ``(G, d, e)`` grouped weight is orthogonalized per group. The quintic is
    tuned so the iteration pushes every singular value toward 1 (not to machine
    precision — Muon only needs the update's singular values roughly equalized).
    """
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    # bf16 is fine and fast on CUDA tensor cores; CPU bf16 matmul is poor/absent,
    # so fall back to fp32 there (keeps the smoke-muon CPU run working).
    ns_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(ns_dtype)
    transposed = X.size(-2) > X.size(-1)
    if transposed:  # iterate on the shorter side; transpose back at the end
        X = X.mT
    # normalize so the spectral norm is <= 1 going in (per-matrix over the batch)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X.to(G.dtype)


def muon_update_scale(g: torch.Tensor, in_out_layout: bool = False) -> float:
    """Muon's fan-out/fan-in update scale, ``sqrt(max(1, fan_out / fan_in))``.

    The last two dims are the matrix. nn.Linear stores weights ``(out, in)`` —
    the orientation Muon's scaling assumes — so the default reads ``size(-2)`` as
    fan_out. flattnres' grouped weights are stored ``(G, in, out)`` (transposed);
    passing ``in_out_layout=True`` reads ``size(-1)`` as fan_out instead, so those
    layers get the same scale their ``(out, in)`` equivalents would (without it,
    the ratio is inverted and the flat model runs a different, gentler Muon).
    """
    m2, m1 = g.size(-2), g.size(-1)
    fan_out, fan_in = (m1, m2) if in_out_layout else (m2, m1)
    return max(1.0, fan_out / fan_in) ** 0.5


class Muon(Optimizer):
    """Single-GPU Muon with mixed param groups.

    A group with ``use_muon=True`` gets the orthogonalized-momentum update
    (keys: ``lr``, ``momentum``, ``nesterov``, ``ns_steps``, ``weight_decay``,
    and optional ``scale_in_out`` — see ``muon_update_scale``; default False).
    A group with ``use_muon=False`` gets a standard decoupled-weight-decay AdamW
    update (keys: ``lr``, ``betas``, ``eps``, ``weight_decay``). Every group also
    carries ``base_lr`` so the trainer's cosine schedule can scale each group's
    own base rate rather than forcing one shared lr.

    Muon groups must hold only weights with ``ndim >= 2`` (the last two dims are
    the matrix; leading dims are batched).
    """

    def __init__(self, param_groups: list[dict]):
        # Fill per-group defaults so downstream code can read keys unconditionally.
        for g in param_groups:
            g.setdefault("use_muon", False)
            g.setdefault("base_lr", g.get("lr", 0.0))
            if g["use_muon"]:
                g.setdefault("momentum", 0.95)
                g.setdefault("nesterov", True)
                g.setdefault("ns_steps", 5)
                g.setdefault("weight_decay", 0.0)
            else:
                g.setdefault("betas", (0.9, 0.95))
                g.setdefault("eps", 1e-8)
                g.setdefault("weight_decay", 0.0)
        super().__init__(param_groups, defaults={})

    @torch.no_grad()
    # pyrefly: ignore[bad-override]  # base Optimizer.step is @overload-typed; a
    # single union signature is a benign mismatch every optimizer subclass has.
    def step(self, closure: Callable[[], float] | None = None) -> float | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            if group["use_muon"]:
                self._muon_step(group)
            else:
                self._adamw_step(group)
        return loss

    def _muon_step(self, group: dict) -> None:
        lr = group["lr"]
        momentum = group["momentum"]
        nesterov = group["nesterov"]
        ns_steps = group["ns_steps"]
        wd = group["weight_decay"]
        in_out = group.get("scale_in_out", False)
        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad
            assert g.ndim >= 2, "Muon groups take only >=2-D weights"
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(g)
            buf = state["momentum_buffer"]
            buf.mul_(momentum).add_(g)
            update = g.add(buf, alpha=momentum) if nesterov else buf
            update = zeropower_via_newtonschulz5(update, ns_steps)
            # RMS of an orthogonal update is ~1/sqrt(max(rows,cols)); this scale
            # matches the effective step to a well-tuned Adam step across shapes
            # (in_out corrects the ratio for flat's transposed weight storage).
            scale = muon_update_scale(g, in_out)
            if wd != 0.0:
                p.mul_(1 - lr * wd)
            p.add_(update, alpha=-lr * scale)

    def _adamw_step(self, group: dict) -> None:
        lr = group["lr"]
        beta1, beta2 = group["betas"]
        eps = group["eps"]
        wd = group["weight_decay"]
        for p in group["params"]:
            if p.grad is None:
                continue
            g = p.grad
            state = self.state[p]
            if "step" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            t = float(state["step"])
            exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
            exp_avg.mul_(beta1).add_(g, alpha=1 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1 - beta2)
            bias1 = 1 - beta1**t
            bias2 = 1 - beta2**t
            denom = (exp_avg_sq.sqrt() / (bias2**0.5)).add_(eps)
            if wd != 0.0:
                p.mul_(1 - lr * wd)
            p.addcdiv_(exp_avg, denom, value=-lr / bias1)
