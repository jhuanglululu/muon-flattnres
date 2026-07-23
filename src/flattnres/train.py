"""Epoch-based trainer for the baseline and flat models.

A run is fully identified by model variation + training variation + seed:

    uv run scripts/train.py --model tiny --training smoke
    uv run scripts/train.py --model flat2 --training full --seed 1

Artifacts (both trees share the <model>/<training>/<seed> addressing):

    records/<model>/<training>/<seed>/record.jsonl   meta line, then step/eval lines
    checkpoints/<model>/<training>/<seed>/
        metadata.json          model + training config and param count
        <step>.safetensors     top-3 checkpoints by val loss (model weights only)
        best.json              the ranked top-3 (step, val_loss, file)
        current.safetensors    always-latest full state (model + optimizer + RNG)
        current.json           sidecar: step / resume epoch / val loss

Resume an interrupted run with ``--resume`` (loads current.safetensors,
continues at epoch granularity). bf16 + torch.compile on cuda; fp32 on mps/cpu.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from tqdm import tqdm

from .data import WindowedDataset, ensure_smoke_data
from .device import get_device
from .model_baseline import BaselineTransformer
from .model_flat import FlatTransformer
from .muon import Muon
from .utils import count_params
from .variations import MODELS, TRAININGS, BaselineConfig, ModelConfig, TrainingConfig

# Fixed training mechanics — never swept, so constants rather than TrainingConfig
# fields (kept out of the run metadata).
GRAD_CLIP = 1.0
WARMUP_FRAC = 0.02  # warmup steps = 2% of total
TOP_K_CKPTS = 3  # keep the best-K checkpoints by validation loss


def run_dirs(
    model: str,
    training: str,
    seed: int,
    records_root: str = "records",
    ckpt_root: str = "checkpoints",
) -> tuple[str, str]:
    """(records dir, checkpoints dir) for a run — one addressing scheme for both."""
    sub = os.path.join(model, training, str(seed))
    return os.path.join(records_root, sub), os.path.join(ckpt_root, sub)


def build_model(name: str) -> tuple[torch.nn.Module, ModelConfig]:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; available: {sorted(MODELS)}")
    cfg = MODELS[name]
    if isinstance(cfg, BaselineConfig):
        return BaselineTransformer(cfg), cfg
    return FlatTransformer(cfg), cfg


def seed_all(seed: int, device: str) -> None:
    """Seed every RNG source before step 0 so model+training+seed determines the run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(seed)


def loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    assert logits.shape[:2] == targets.shape, "expected logits (B, T, V) vs targets (B, T)"
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))


def build_optimizer(model, tcfg: TrainingConfig):
    """Build the optimizer for a recipe. In both cases weight decay applies only
    to >=2-D matmul weights: RMSNorm scales (1-D) and the zero-init depth queries
    are excluded, because decaying the queries toward zero would fight the very
    differentiation that keeps the parallel groups from collapsing (see
    ARCHITECTURE.md). Every param group carries ``base_lr`` so the cosine
    schedule can scale each group's own base rate (``optimizer_step``).

    - ``adamw``: one AdamW over all params (decay / no-decay split), base_lr=lr.
    - ``muon``: Muon on the hidden matmul weights (base_lr=muon_lr); everything
      else — embeddings, the tied LM head, norms, and the depth queries — on an
      AdamW-updated group at base_lr=lr, mirroring how ``adamw`` treats them.
    """
    muon_w, decay, no_decay = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_matmul = p.ndim >= 2 and not name.endswith("query")
        if tcfg.optimizer == "muon" and is_matmul and name != "embed.weight":
            muon_w.append(p)  # hidden matmul weights -> Muon
        elif is_matmul:
            decay.append(p)  # embeddings (and, for adamw, all matmul weights)
        else:
            no_decay.append(p)  # 1-D norms + zero-init queries

    if tcfg.optimizer == "adamw":
        groups = [
            {"params": decay, "weight_decay": tcfg.weight_decay, "base_lr": tcfg.lr},
            {"params": no_decay, "weight_decay": 0.0, "base_lr": tcfg.lr},
        ]
        opt = torch.optim.AdamW(groups, lr=tcfg.lr, betas=(0.9, 0.95))
        for g in opt.param_groups:  # AdamW copies defaults; keep base_lr present
            g.setdefault("base_lr", tcfg.lr)
        return opt

    if tcfg.optimizer == "muon":
        # Muon group decay is independent of the aux/embed decay: decoupled decay
        # couples to Muon's larger lr, so it is tuned separately (see variations).
        muon_wd = (
            tcfg.muon_weight_decay if tcfg.muon_weight_decay is not None else tcfg.weight_decay
        )
        # Flat models store grouped weights (G, in, out) — transposed vs nn.Linear's
        # (out, in) — so Muon's fan-out/fan-in scale reads the axes backwards for
        # them. Correct it only when the recipe asks (muon_canonical_scale) and only
        # for flat; baseline is already (out, in), so the flag is a no-op there and
        # the default keeps existing `muon` recipes reproducing exactly.
        scale_in_out = tcfg.muon_canonical_scale and isinstance(model, FlatTransformer)
        groups = [
            {
                "params": muon_w,
                "use_muon": True,
                "lr": tcfg.muon_lr,
                "base_lr": tcfg.muon_lr,
                "weight_decay": muon_wd,
                "scale_in_out": scale_in_out,
            },
            {
                "params": decay,
                "use_muon": False,
                "lr": tcfg.lr,
                "base_lr": tcfg.lr,
                "weight_decay": tcfg.weight_decay,
                "betas": (0.9, 0.95),
            },
            {
                "params": no_decay,
                "use_muon": False,
                "lr": tcfg.lr,
                "base_lr": tcfg.lr,
                "weight_decay": 0.0,
                "betas": (0.9, 0.95),
            },
        ]
        return Muon(groups)

    raise ValueError(f"unknown optimizer {tcfg.optimizer!r}")


def cosine_lr(step: int, total: int, base: float, warmup: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    if step >= total:
        return base * min_ratio
    frac = (step - warmup) / max(1, total - warmup)
    return base * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * frac)))


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.SubprocessError):
        return None


def _fmt_elapsed(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _model_tensors(model) -> dict:
    """Model weights for a safetensors checkpoint (drop the tied lm_head, which
    duplicates embed.weight and would trip safetensors' shared-tensor check)."""
    return {
        k: v.detach().cpu().contiguous()
        for k, v in model.state_dict().items()
        if k != "lm_head.weight"
    }


def _optim_tensors(opt) -> dict:
    out = {}
    for i, st in opt.state_dict()["state"].items():
        for name, v in st.items():
            t = v if torch.is_tensor(v) else torch.tensor(v)
            out[f"opt.{i}.{name}"] = t.detach().cpu().contiguous()
    return out


def _rng_tensors(gen, device) -> dict:
    out = {"rng.torch": torch.get_rng_state(), "rng.gen": gen.get_state()}
    if device.startswith("cuda"):
        out["rng.cuda"] = torch.cuda.get_rng_state()
    return out


def load_resume(ckpt_dir: str, model, opt, gen, device: str) -> int:
    """Restore model + optimizer + RNG from current.safetensors; return the epoch
    to resume at (from the current.json sidecar)."""
    path = os.path.join(ckpt_dir, "current.safetensors")
    flat = load_file(path, device="cpu")
    # Only the tied lm_head may be absent (dropped on save); anything else means
    # the checkpoint was written by a different architecture — refuse rather than
    # silently train a hybrid (e.g. after a variation was redefined).
    missing, unexpected = model.load_state_dict(
        {k: v for k, v in flat.items() if not k.startswith(("opt.", "rng."))},
        strict=False,
    )
    if set(missing) - {"lm_head.weight"} or unexpected:
        raise ValueError(
            f"{path} does not match the current model: "
            f"missing {sorted(set(missing) - {'lm_head.weight'})}, unexpected {sorted(unexpected)}"
        )
    model.to(device)
    state: dict = {}
    for k, v in flat.items():
        if k.startswith("opt."):
            _, i, name = k.split(".", 2)
            state.setdefault(int(i), {})[name] = v.to(device) if name != "step" else v
    sd = opt.state_dict()
    sd["state"] = state
    opt.load_state_dict(sd)
    torch.set_rng_state(flat["rng.torch"])
    gen.set_state(flat["rng.gen"])
    if device.startswith("cuda") and "rng.cuda" in flat:
        torch.cuda.set_rng_state(flat["rng.cuda"])
    with open(os.path.join(ckpt_dir, "current.json")) as f:
        return int(json.load(f)["resume_epoch"])


# Validation loss is estimated over a fixed number of batches (not a fraction of
# the val set) so eval cost is constant regardless of corpus size.
@torch.no_grad()
def evaluate(model, val_ds: WindowedDataset, batch_size: int, val_batches: int, device: str):
    model.eval()
    losses = []
    for i, (x, y) in enumerate(val_ds.iter_epoch(batch_size)):
        if i >= val_batches:
            break
        x, y = x.to(device), y.to(device)
        losses.append(loss_fn(model(x), y).item())
    model.train()
    return sum(losses) / max(1, len(losses))


def train(
    model_name: str,
    training_name: str,
    seed: int = 0,
    resume: bool = False,
    device: str | None = None,
    records_root: str = "records",
    ckpt_root: str = "checkpoints",
):
    if training_name not in TRAININGS:
        raise ValueError(f"unknown training {training_name!r}; available: {sorted(TRAININGS)}")
    tcfg = TRAININGS[training_name]
    device = get_device(device)
    if device.startswith("cuda") and ":" in device:
        torch.cuda.set_device(device)  # pin the chosen GPU for all allocations
    # TF32 tensor cores for the fp32 matmuls that run OUTSIDE the bf16 autocast
    # (validation in evaluate()); applies to every model equally.
    torch.set_float32_matmul_precision("high")
    # Seed BEFORE build_model so weight init (nn.init.normal_) is reproducible per seed.
    seed_all(seed, device)
    model, cfg = build_model(model_name)
    model.to(device)
    if tcfg.compile and device.startswith("cuda"):
        model.compile()
    n_params = count_params(model)

    records_dir, ckpt_dir = run_dirs(model_name, training_name, seed, records_root, ckpt_root)
    os.makedirs(records_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    resuming = resume and os.path.exists(os.path.join(ckpt_dir, "current.safetensors"))
    if any(os.scandir(ckpt_dir)) and not resuming:
        print(f"WARNING: {ckpt_dir} already contains files; they may be overwritten")
    meta_path = os.path.join(ckpt_dir, "metadata.json")
    if resuming and os.path.exists(meta_path):
        # Refuse to resume a run written under a different model/config (e.g. a
        # variation redefined between rounds) — before the rewrite below erases it.
        with open(meta_path) as f:
            old = json.load(f)
        if old.get("model") != model_name or old.get("model_config") != cfg.model_dump():
            raise ValueError(
                f"refusing to resume: {ckpt_dir} was written by model "
                f"{old.get('model')!r} with a different config than the current "
                f"{model_name!r} variation; use a fresh seed or restore the old variation"
            )
    with open(meta_path, "w") as f:
        json.dump(
            {
                "model": model_name,
                "training": training_name,
                "seed": seed,
                "params": n_params,
                "device": device,
                "model_config": cfg.model_dump(),
                "training_config": tcfg.model_dump(),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(
        f"model={model_name} training={training_name} seed={seed} "
        f"params={n_params:,} device={device}"
    )

    if tcfg.synthetic_data:
        ensure_smoke_data(tcfg.data_dir)
    train_ds = WindowedDataset(
        os.path.join(tcfg.data_dir, "train.bin"), cfg.max_seq_len, tcfg.overlap
    )
    val_path = os.path.join(tcfg.data_dir, "val.bin")
    val_ds = (
        WindowedDataset(val_path, cfg.max_seq_len, tcfg.overlap)
        if os.path.exists(val_path)
        else None
    )

    steps_per_epoch = math.ceil(len(train_ds) / tcfg.batch_size)  # one optimizer step per batch
    total_steps = max(1, steps_per_epoch * tcfg.epochs)
    if tcfg.max_steps is not None:
        total_steps = min(total_steps, tcfg.max_steps)
    warmup = max(1, int(WARMUP_FRAC * total_steps))

    opt = build_optimizer(model, tcfg)
    use_amp = tcfg.amp_bf16 and device.startswith("cuda")
    gen = torch.Generator().manual_seed(seed)  # dataset-shuffle RNG (independent of global seed)

    # best_ckpts: (val_loss, step, path) sorted ascending, len <= TOP_K_CKPTS.
    best_ckpts: list = []
    start_epoch = 0
    if resuming:
        start_epoch = load_resume(ckpt_dir, model, opt, gen, device)
        best_path = os.path.join(ckpt_dir, "best.json")
        if os.path.exists(best_path):
            with open(best_path) as f:
                best_ckpts = [
                    (r["val_loss"], r["step"], os.path.join(ckpt_dir, r["file"]))
                    for r in json.load(f)
                ]
        print(f"resumed from current.safetensors at epoch {start_epoch}")

    # Append to the record on resume, truncate on a fresh run.
    record_f = open(os.path.join(records_dir, "record.jsonl"), "a" if resuming else "w")

    def record(**kw):
        record_f.write(json.dumps(kw) + "\n")

    if not resuming:
        record(
            type="meta",
            model=model_name,
            training=training_name,
            seed=seed,
            params=n_params,
            device=device,
            git_commit=git_commit(),
            started=datetime.now().isoformat(timespec="seconds"),
            config={"model": cfg.model_dump(), "training": tcfg.model_dump()},
        )

    model.train()
    t0 = time.time()
    step = start_epoch * steps_per_epoch  # LR schedule position (epoch-granular resume)
    tokens_seen = step * tcfg.batch_size * cfg.max_seq_len  # approximate on resume
    last_val: float | None = None
    last_loss = float("nan")

    def optimizer_step() -> tuple[float, float]:
        nonlocal step
        # One cosine multiplier scales each group's own base_lr, so recipes with
        # differing base rates (Muon's 0.02 hidden lr vs 3e-4 aux lr) keep their
        # ratio. For AdamW every base_lr == tcfg.lr, so this is behavior-identical
        # to scheduling a single lr; the recorded lr is the nominal tcfg.lr * mult.
        mult = cosine_lr(step, total_steps, 1.0, warmup)
        for g in opt.param_groups:
            g["lr"] = g["base_lr"] * mult
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        return tcfg.lr * mult, float(grad_norm)

    def val_line(epoch: int):
        """Persistent aligned validation line above the moving bar; diff is the
        generalization gap (val - train), the earliest overfitting warning."""
        assert last_val is not None  # only called right after a validation
        diff = last_val - last_loss
        tqdm.write(
            f"e{epoch + 1} | step {step:>5}/{total_steps} | {_fmt_elapsed(time.time() - t0):>7} "
            f"| loss {last_loss:6.3f} | val {last_val:6.3f} | diff {diff:+6.3f}"
        )

    def save_current(resume_epoch: int):
        """Always-overwritten checkpoint with full state for resume."""
        tensors = {**_model_tensors(model), **_optim_tensors(opt), **_rng_tensors(gen, device)}
        save_file(tensors, os.path.join(ckpt_dir, "current.safetensors"))
        sidecar = {
            "step": step,
            "resume_epoch": resume_epoch,
            "model": model_name,
            "training": training_name,
            "seed": seed,
            "val_loss": last_val,
        }
        with open(os.path.join(ckpt_dir, "current.json"), "w") as f:
            json.dump(sidecar, f, indent=2)

    def save_best(epoch: int):
        """Keep the TOP_K_CKPTS lowest-val-loss checkpoints (model weights only)."""
        if last_val is None:
            return
        if len(best_ckpts) >= TOP_K_CKPTS and last_val >= best_ckpts[-1][0]:
            return  # not better than the worst kept
        path = os.path.join(ckpt_dir, f"{step}.safetensors")
        if any(p == path for _, _, p in best_ckpts):
            return  # already saved this exact step
        save_file(
            _model_tensors(model),
            path,
            metadata={
                "step": str(step),
                "epoch": str(epoch),
                "val_loss": f"{last_val:.6f}",
                "model": model_name,
                "training": training_name,
            },
        )
        best_ckpts.append((last_val, step, path))
        best_ckpts.sort(key=lambda r: r[0])
        while len(best_ckpts) > TOP_K_CKPTS:
            _, _, evict = best_ckpts.pop()
            if os.path.exists(evict):
                os.remove(evict)
        with open(os.path.join(ckpt_dir, "best.json"), "w") as f:
            json.dump(
                [
                    {"rank": i + 1, "step": s, "val_loss": vl, "file": os.path.basename(p)}
                    for i, (vl, s, p) in enumerate(best_ckpts)
                ],
                f,
                indent=2,
            )

    def checkpoint(epoch: int, resume_epoch: int):
        save_best(epoch)  # top-K by val loss (model only)
        save_current(resume_epoch)  # always: latest full state for resume
        record_f.flush()

    def run_validation(epoch: int) -> None:
        nonlocal last_val
        assert val_ds is not None  # call sites are guarded
        last_val = evaluate(model, val_ds, tcfg.batch_size, tcfg.val_batches, device)
        record(
            type="eval",
            step=step,
            epoch=epoch,
            val_loss=last_val,
            time=round(time.time() - t0, 3),
        )
        val_line(epoch)

    done = step >= total_steps
    try:
        for epoch in range(start_epoch, tcfg.epochs):
            if done:
                break
            opt.zero_grad(set_to_none=True)
            pbar = tqdm(
                train_ds.iter_epoch(tcfg.batch_size, shuffle=True, generator=gen),
                total=min(steps_per_epoch, total_steps - epoch * steps_per_epoch),
                desc=f"{model_name}/{training_name} e{epoch + 1}",
            )
            for x, y in pbar:
                t_step = time.time()
                x, y = x.to(device), y.to(device)
                if use_amp:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = loss_fn(model(x), y)
                else:
                    loss = loss_fn(model(x), y)
                loss.backward()
                last_loss = loss.item()
                lr, grad_norm = optimizer_step()
                tokens_seen += x.numel()
                record(
                    type="step",
                    step=step,
                    epoch=epoch,
                    loss=round(last_loss, 6),
                    lr=lr,
                    grad_norm=round(grad_norm, 6),
                    tokens_seen=tokens_seen,
                    sec_per_step=round(time.time() - t_step, 4),
                )
                if val_ds is not None and step % tcfg.val_every == 0:
                    run_validation(epoch)
                    checkpoint(epoch, resume_epoch=epoch)  # mid-epoch -> resume restarts epoch
                postfix = {"loss": f"{last_loss:.3f}", "lr": f"{lr:.1e}"}
                if last_val is not None:
                    postfix["val"] = f"{last_val:.3f}"
                pbar.set_postfix(**postfix)
                if step >= total_steps:
                    done = True
                    break
            pbar.close()

            # End-of-epoch validation + checkpoint (resume anchor = next epoch).
            if val_ds is not None:
                run_validation(epoch)
            checkpoint(epoch, resume_epoch=epoch + 1)
            msg = f"epoch {epoch + 1}/{tcfg.epochs} done | train {last_loss:.4f}"
            if last_val is not None:
                msg += f" | val {last_val:.4f}"
            tqdm.write(f"{msg} | saved current.safetensors + top-{TOP_K_CKPTS}")
    finally:
        record_f.close()
    print(f"done. records={records_dir} checkpoints={ckpt_dir}")


def main():
    p = argparse.ArgumentParser(description="Train a model variation with a training recipe.")
    p.add_argument("--model", choices=sorted(MODELS), required=True)
    p.add_argument("--training", choices=sorted(TRAININGS), required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--resume", action="store_true", help="resume from current.safetensors in the run dir"
    )
    args = p.parse_args()
    train(args.model, args.training, seed=args.seed, resume=args.resume)


if __name__ == "__main__":
    main()
