"""flattnres — flattened attention residual transformer.

Homogeneous alternating layers (all-attn / all-mlp). Each layer has ``G``
parallel groups fused as a leading axis. Each group owns a zero-init *depth
query* that attends over a **pool** of all previous block outputs (kept
separate, not summed); its composed input is the attention-weighted sum of the
pool. The G group outputs are appended to the pool. The per-group query is what
stops the parallel groups from collapsing into one wide block.

See ``ARCHITECTURE.md`` for the full rationale. Shapes:
  B batch, T seq, d d_model, G groups, P current pool size, H heads/group, hd head_dim.

Note on the pool buffer: ARCHITECTURE.md prescribes a preallocated contiguous
buffer with in-place slice writes (an MLX-inference fusion concern). Training
needs autograd, which doesn't mix with in-place writes, so it grows the pool
with ``cat``; the buffered path serves no-grad inference.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modules import KVCache, RMSNorm, apply_rope, attend, build_rope_cache, rms_normalize
from .variations import ROPE_THETA, FlatConfig


def depth_attention(query: torch.Tensor, pool: torch.Tensor) -> torch.Tensor:
    """Cross attention over the pool along the *depth* axis (not the seq axis).

    query: (G, d) learned per-group depth queries, stacked as a length-G query
           sequence.
    pool:  (B, T, P, d) all prior block outputs, ALREADY RMS-normalized (each
           entry is normalized once when appended — see FlatTransformer), so it
           serves directly as keys and values. K and V share the pool.
    returns composed inputs (B, T, G, d).

    Inference (no-grad) is one scaled_dot_product_attention call with (B, T) as
    batch dims — a single fused kernel, which is the point at batch-1 decode.
    Training uses the algebraically identical einsum formulation: SDPA's
    efficient-attention *backward* is pathological at these shapes (B*T batch
    entries with tiny L=G / S=P and huge E=d — measured 20.2 GiB peak vs 5.6
    GiB for einsum at B=32, T=1024, G=2, P=25, d=512 on a 5090), while the
    einsum backward only materializes the (B, T, G, P) scores. A unit test
    pins the two paths equal.

    Scores are scaled by 1/sqrt(d) and softmaxed over the pool axis. With a
    zero query the softmax is uniform, so the composed input is the mean of the
    pool entries.

    A single-entry pool (the first layer: only the embedding) short-circuits to
    a broadcast of that entry — softmax over one score is 1 for ANY query, and
    the query's gradient through it is exactly zero, so this is an identity
    optimization, not an approximation. The first layer's queries stay at their
    zero init either way; checkpoints are unaffected.
    """
    if pool.shape[2] == 1:
        B, T, _, d = pool.shape
        return pool.expand(B, T, query.shape[0], d)
    if torch.is_grad_enabled():
        d = query.shape[-1]
        scores = torch.einsum("gd,btpd->btgp", query, pool) / math.sqrt(d)  # (B, T, G, P)
        return torch.einsum("btgp,btpd->btgd", torch.softmax(scores, dim=-1), pool)
    B, T = pool.shape[0], pool.shape[1]
    q = query.unsqueeze(0).unsqueeze(0).expand(B, T, -1, -1)  # (B, T, G, d)
    return F.scaled_dot_product_attention(q, pool, pool)


class GroupedAttnLayer(nn.Module):
    """One homogeneous attention layer: G parallel causal-attention blocks, each
    reading its own composed input from the pool."""

    def __init__(self, cfg: FlatConfig):
        super().__init__()
        self.G, self.H, self.hd = cfg.groups, cfg.n_head, cfg.head_dim
        d = cfg.d_model
        self.query = nn.Parameter(torch.zeros(self.G, d))  # zero-init depth query
        self.in_norm = RMSNorm(d)
        # Per-group (block-diagonal) projections — a leading group axis. q/k/v
        # are fused into one projection: decode at batch-1 is launch-bound, so
        # fewer kernel launches keeps the benchmark closer to production.
        self.Wqkv = nn.Parameter(torch.empty(self.G, d, 3 * d))
        self.Wo = nn.Parameter(torch.empty(self.G, d, d))
        for w in (self.Wqkv, self.Wo):
            nn.init.normal_(w, mean=0.0, std=0.02)

    def forward(self, pool, cos, sin, kv: KVCache | None = None):
        B, T = pool.shape[0], pool.shape[1]
        x = self.in_norm(depth_attention(self.query, pool))  # (B, T, G, d)
        d = x.shape[-1]
        q, k, v = torch.einsum("btgd,gde->btge", x, self.Wqkv).split(d, dim=-1)

        # (B, T, G, d) -> (B, G*H, T, hd) for batched attention (group as outer head).
        def heads(t):
            return (
                t.view(B, T, self.G, self.H, self.hd)
                .permute(0, 2, 3, 1, 4)
                .reshape(B, self.G * self.H, T, self.hd)
            )

        q, k, v = heads(q), heads(k), heads(v)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if kv is not None:
            k, v = kv.update(k, v)
        out = attend(q, k, v)  # (B, G*H, T, hd)
        out = (
            out.view(B, self.G, self.H, T, self.hd)
            .permute(0, 3, 1, 2, 4)
            .reshape(B, T, self.G, self.H * self.hd)
        )
        return torch.einsum("btgd,gde->btge", out, self.Wo)  # (B, T, G, d)


class GroupedMlpLayer(nn.Module):
    """One homogeneous MLP layer: G parallel SwiGLU blocks over composed inputs."""

    def __init__(self, cfg: FlatConfig):
        super().__init__()
        self.G = cfg.groups
        d, dff = cfg.d_model, cfg.d_ff
        self.dff = dff
        self.query = nn.Parameter(torch.zeros(self.G, d))  # zero-init depth query
        self.in_norm = RMSNorm(d)
        # gate and up fused into one projection (fewer launches; see attn note).
        self.Wgu = nn.Parameter(torch.empty(self.G, d, 2 * dff))
        self.Wd = nn.Parameter(torch.empty(self.G, dff, d))
        for w in (self.Wgu, self.Wd):
            nn.init.normal_(w, mean=0.0, std=0.02)

    def forward(self, pool, cos, sin, kv: KVCache | None = None):  # kv unused (no token mixing)
        x = self.in_norm(depth_attention(self.query, pool))  # (B, T, G, d)
        gate, up = torch.einsum("btgd,gdf->btgf", x, self.Wgu).split(self.dff, dim=-1)
        h = F.silu(gate) * up
        return torch.einsum("btgf,gfd->btgd", h, self.Wd)  # (B, T, G, d)


class FlatTransformer(nn.Module):
    def __init__(self, cfg: FlatConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(
            GroupedAttnLayer(cfg) if t == "attn" else GroupedMlpLayer(cfg) for t in cfg.layer_types
        )
        # Learned read-out query composes the full pool into the final hidden.
        self.readout_query = nn.Parameter(torch.zeros(1, cfg.d_model))
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # weights always tied
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
        self._rope_cache: tuple | None = None

    def _rope(self, start_pos, T, device, dtype):
        if (
            self._rope_cache is None
            or self._rope_cache[0].device != device
            or self._rope_cache[0].dtype != dtype
        ):
            cos, sin = build_rope_cache(
                self.cfg.max_seq_len, self.cfg.head_dim, ROPE_THETA, device, dtype
            )
            self._rope_cache = (cos, sin)
        cos, sin = self._rope_cache
        return cos[start_pos : start_pos + T], sin[start_pos : start_pos + T]

    def init_kv_cache(self) -> list[KVCache | None]:
        # Only attention layers hold a cache; mlp layers have no cross-token state.
        return [KVCache() if isinstance(layer, GroupedAttnLayer) else None for layer in self.layers]

    def forward(
        self, idx: torch.Tensor, caches: list | None = None, start_pos: int = 0
    ) -> torch.Tensor:
        # Training needs autograd, which doesn't mix with in-place buffer writes,
        # so it uses the cat path. Inference (no-grad) uses a preallocated pool
        # buffer with slice writes — no per-layer allocation/copy, and the pool
        # indexing is compile-time constant (B/T stay dynamic).
        if torch.is_grad_enabled():
            return self._forward_cat(idx, caches, start_pos)
        return self._forward_buffered(idx, caches, start_pos)

    def _forward_cat(self, idx, caches, start_pos):
        B, T = idx.shape
        x = self.embed(idx)  # (B, T, d)
        cos, sin = self._rope(start_pos, T, idx.device, x.dtype)
        # Pool entries are RMS-normalized once as they are appended (equivalent to
        # normalizing at use, since RMS-norm is per-entry): stores the pool once
        # instead of raw+normalized, ~halving pool activation memory.
        pool = rms_normalize(x).unsqueeze(2)  # (B, T, 1, d) — normalized embedding is entry 0
        for i, layer in enumerate(self.layers):
            kv = caches[i] if caches is not None else None
            out = layer(pool, cos, sin, kv)  # (B, T, G, d)
            pool = torch.cat([pool, rms_normalize(out)], dim=2)  # append G normalized entries
        final = depth_attention(self.readout_query, pool).squeeze(2)  # (B, T, d)
        return self.lm_head(self.final_norm(final))

    def _forward_buffered(self, idx, caches, start_pos):
        B, T = idx.shape
        x = self.embed(idx)  # (B, T, d)
        cos, sin = self._rope(start_pos, T, idx.device, x.dtype)
        G, P = self.cfg.groups, self.cfg.max_pool
        pool_buf = x.new_empty(B, T, P, self.cfg.d_model)  # one allocation
        pool_buf[:, :, 0, :] = rms_normalize(x)  # entry 0 = normalized embedding
        n = 1  # valid pool entries so far (compile-time constant per unrolled layer)
        for i, layer in enumerate(self.layers):
            kv = caches[i] if caches is not None else None
            out = layer(pool_buf[:, :, :n, :], cos, sin, kv)  # (B, T, G, d)
            pool_buf[:, :, n : n + G, :] = rms_normalize(out)  # in-place append
            n += G
        final = depth_attention(self.readout_query, pool_buf[:, :, :n, :]).squeeze(2)
        return self.lm_head(self.final_norm(final))
