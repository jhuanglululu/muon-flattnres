# flattnres — flattened attention residual

A ~44M-parameter **flattened attention residual** transformer and a size/FLOP-
matched baseline, trained on
[`erhwenkuo/wikipedia-zhtw`](https://huggingface.co/datasets/erhwenkuo/wikipedia-zhtw)
with the provided 8k-vocab tokenizer (`tokenizer.json`). The experiment: trade
sequential depth for parallel width (a **flattening sweep** over the same 24
blocks) and measure how validation loss and decode tok/s change. The mechanism
and rationale live in [`ARCHITECTURE.md`](ARCHITECTURE.md) — read it before
touching architecture code.

## Setup

```bash
uv sync
```

Dev/testing runs locally (CPU/MPS); real training runs on a CUDA box (the
trainer auto-picks a free GPU on shared servers and aborts if none is idle).
No env vars required.

## Usage

```bash
# smoke check (~seconds locally; self-builds datasets/smoke/, no download)
uv run scripts/train.py --model tiny --training smoke

# data prep (once per machine, before any `full` run)
uv run scripts/prepare_data.py --out-dir datasets/full --val-tokens 1000000

# real training
uv run scripts/train.py --model flat2 --training full --seed 0
uv run scripts/train.py --model flat2 --training full --resume   # after a crash

# inference / tok-s benchmark from a checkpoint (metadata.json sits beside it);
# real prompts need a full-vocab model — tiny smoke checkpoints take only --prompt ""
uv run scripts/generate.py --ckpt-path checkpoints/tiny/smoke/0/current.safetensors \
    --seed 0,1 --show-output
uv run scripts/generate.py --ckpt-path checkpoints/flat2/full/0/current.safetensors \
    --prompt "台灣" --rep-pen 1.2 --seed 0 --show-output

# benchmark an untrained preset (random weights; speed only)
uv run scripts/generate.py --fake flat12 --max-new-tokens 200

# tests + lint + types
uv run pytest
uv run ruff format . && uv run ruff check . && uv run pyrefly check
```

`generate.py` runs an untimed full-length warmup first (compile/autotune costs
land there), then reports prefill and decode tok/s separately, pooled across
`--seed` values. `--compile auto` turns torch.compile on for CUDA; `--dtype
f16|bf16` halves weight/KV-cache traffic.

## Variations

Purpose only — the numbers live in `src/flattnres/variations.py`.

**Model** (block-matched: same 24 blocks, ~44M params within 0.02%, FLOPs
within ~1%; only the wiring differs)

- `baseline` — the 24 blocks chained sequentially (12 × [attn, mlp]); the
  reference point
- `flat2` — flattened 2-wide: 12 alternating layers × 2 groups
- `flat3` — flattened 3-wide: 8 alternating layers × 3 groups
- `flat4` — flattened 4-wide: 6 alternating layers × 4 groups
- `flat6` — flattened 6-wide: 4 alternating layers × 6 groups
- `flat12` — flattened 12-wide: 2 alternating layers × 12 groups
- `tiny` / `tiny-baseline` — smoke runs, tests, and shape checks; never real
  results

**Training**

- `smoke` — ~50-step local sanity check on synthetic data (loss must visibly
  drop from ln 64 ≈ 4.16)
- `full` — the standard recipe, identical for every model so the sweep is fair

## Layout

- `records/<model>/<training>/<seed>/record.jsonl` — meta line, then per-step
  (`loss`, `lr`, `grad_norm`, `tokens_seen`, `sec_per_step`) and `eval` lines
- `checkpoints/<model>/<training>/<seed>/` — `metadata.json` (config + params),
  top-3 best `<step>.safetensors` (weights only) + `best.json`, and
  `current.safetensors` (full state: model + optimizer + RNG) for `--resume`
- `datasets/full/` (prepared corpus) and `datasets/smoke/` (self-built) —
  packed uint16 `train.bin` / `val.bin`

Tests assert properties — shapes, finite gradients, causality (future tokens
don't leak), zero-init query ⇒ uniform pool average, distinct queries ⇒
distinct group inputs, KV-cache decode ≡ full forward, SDPA depth attention ≡
einsum reference — rather than recomputing any op a second way.
