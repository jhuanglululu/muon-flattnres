"""Named variations on two independent axes: model (architecture) and training (recipe).

Every run is fully identified by ``--model``, ``--training``, and ``--seed`` —
nothing else. New experiment = new named variation here, never an ad-hoc flag.

The model presets are **block-matched**: all width presets are built from the
same 24 blocks (12 attn + 12 mlp, d_model=512, d_ff=1472, 8 heads) and differ
only in wiring — a flattening sweep (24 divides by 2, 3, 4, 6, and 12):

- ``baseline`` — the 24 blocks chained sequentially (12 layers x [attn, mlp]).
- ``flat2``    — the same stack flattened 2-wide: 12 alternating layers x 2 groups.
- ``flat3``    — flattened 3-wide: 8 alternating layers x 3 groups.
- ``flat4``    — flattened 4-wide: 6 alternating layers x 4 groups.
- ``flat6``    — flattened 6-wide: 4 alternating layers x 6 groups.
- ``flat12``   — flattened 12-wide: 2 alternating layers x 12 groups.

Each flat variant adds only its zero-init depth-attention queries (<0.05% of
params), so the sweep isolates how quality and decode speed change as
sequential depth is traded for parallel width. ``tiny`` / ``tiny-baseline``
exist for the verification ladder (fast CPU/MPS smoke runs and tests) and use
vocab 64 — pair them with the ``smoke`` recipe's synthetic data, not the real
corpus.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

LayerType = Literal["attn", "mlp"]


def _alternating(pairs: int) -> list[LayerType]:
    """Strict attn/mlp alternation: [attn, mlp] * pairs."""
    layers: list[LayerType] = ["attn", "mlp"]
    return layers * pairs


# Fixed architecture mechanic — identical for all models and never swept, so a
# constant (not a config field). Embeddings are always tied to the LM head:
# baked into the model code (a necessity at this size), not a toggle.
ROPE_THETA = 10000.0


class BaselineConfig(BaseModel):
    """A modern GPT-style decoder (RMSNorm + RoPE + SwiGLU, pre-norm residual)."""

    kind: Literal["baseline"] = "baseline"
    vocab_size: int = 8192
    d_model: int = 512
    n_layer: int = 12
    n_head: int = 8
    d_ff: int = 1472  # SwiGLU inner width
    max_seq_len: int = 1024

    @model_validator(mode="after")
    def _check(self):
        assert self.d_model % self.n_head == 0, "d_model must be divisible by n_head"
        return self

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head


class FlatConfig(BaseModel):
    """flattnres: homogeneous alternating layers, ``G`` parallel groups per layer,
    each group with a zero-init query cross-attending over a pool of all prior
    block outputs; outputs append to the pool instead of merging.

    ``layer_types`` lists one entry per layer. Default is strict alternation
    starting with attention and ending with mlp (see ARCHITECTURE.md).
    """

    kind: Literal["flat"] = "flat"
    vocab_size: int = 8192
    d_model: int = 512
    groups: int = 2  # G — parallel groups per layer
    n_head: int = 8  # heads *per group* for attn layers
    d_ff: int = 1472  # SwiGLU inner width for mlp layers (== baseline's)
    layer_types: list[LayerType] = Field(default_factory=lambda: _alternating(6))
    max_seq_len: int = 1024

    @model_validator(mode="after")
    def _check(self):
        assert self.d_model % self.n_head == 0, "d_model must be divisible by n_head"
        return self

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    @property
    def n_layer(self) -> int:
        return len(self.layer_types)

    @property
    def max_pool(self) -> int:
        """Pool entries: 1 (token embedding) + G per layer."""
        return 1 + self.groups * self.n_layer


ModelConfig = BaselineConfig | FlatConfig


class TrainingConfig(BaseModel):
    """One training recipe. Every knob that could differ between runs of the
    width sweep lives here so the comparison stays fair; fixed mechanics that
    are never swept (grad clip, warmup fraction, top-K checkpoints) are
    constants in ``train.py``."""

    data_dir: str  # holds train.bin / val.bin (packed uint16 streams)
    epochs: int
    batch_size: int
    overlap: int  # sliding-window overlap (window size = model max_seq_len)
    lr: float  # AdamW lr (adamw recipes: all params; muon recipes: the aux params only)
    weight_decay: float
    optimizer: Literal["adamw", "muon"] = "adamw"  # which optimizer build_optimizer selects
    muon_lr: float = 0.02  # Muon hidden-matrix lr (unused when optimizer == "adamw")
    # Weight decay for the Muon hidden-matrix group only (aux/embed decay stays
    # at `weight_decay`). None => same as `weight_decay`. Decoupled decay couples
    # to Muon's larger lr, so at the standard 0.02 lr a nominal 0.1 is ~66x the
    # effective decay AdamW applies at 3e-4 — this knob isolates that.
    muon_weight_decay: float | None = None
    # Correct Muon's fan-out/fan-in update scale for flat's (G, in, out) weight
    # storage, so flat and baseline get the same per-layer Muon rule. baseline's
    # nn.Linear (out, in) is already canonical => no-op there. Off by default so
    # existing `muon` recipes reproduce exactly (see muon.muon_update_scale).
    muon_canonical_scale: bool = False
    max_steps: int | None = None  # cap total optimizer steps (smoke)
    val_every: int = 500  # validate every N optimizer steps
    val_batches: int = 10  # fixed eval size, independent of corpus size
    amp_bf16: bool = True  # bf16 autocast — only takes effect on cuda
    compile: bool = True  # torch.compile — only takes effect on cuda
    synthetic_data: bool = False  # self-build data_dir via data.ensure_smoke_data


MODELS: dict[str, ModelConfig] = {
    "baseline": BaselineConfig(),  # 12 sequential layers = 24 sublayers
    "flat2": FlatConfig(),  # 2-wide: 12 layers x 2 groups = 24 blocks
    "flat3": FlatConfig(groups=3, layer_types=_alternating(4)),
    "flat4": FlatConfig(groups=4, layer_types=_alternating(3)),
    "flat6": FlatConfig(groups=6, layer_types=_alternating(2)),
    "flat12": FlatConfig(groups=12, layer_types=_alternating(1)),
    # Verification-ladder models: fast on CPU/MPS, vocab matches the smoke data.
    "tiny": FlatConfig(
        vocab_size=64,
        d_model=32,
        groups=3,
        n_head=4,
        d_ff=48,
        layer_types=["attn", "mlp", "attn"],
        max_seq_len=32,
    ),
    "tiny-baseline": BaselineConfig(
        vocab_size=64, d_model=32, n_layer=3, n_head=4, d_ff=48, max_seq_len=32
    ),
}

TRAININGS: dict[str, TrainingConfig] = {
    # ~50 steps on self-built synthetic data (see data.ensure_smoke_data):
    # finishes on the dev machine in ~2 minutes, loss visibly drops.
    "smoke": TrainingConfig(
        data_dir="datasets/smoke",
        epochs=1,
        batch_size=4,
        overlap=8,
        lr=3e-4,
        weight_decay=0.1,
        max_steps=50,
        val_every=20,
        val_batches=2,
        amp_bf16=False,
        compile=False,
        synthetic_data=True,
    ),
    # Muon counterpart of `smoke`: same synthetic sanity check, exercises the
    # Muon path (and its CPU fp32 Newton-Schulz) on the verification ladder.
    "smoke-muon": TrainingConfig(
        data_dir="datasets/smoke",
        epochs=1,
        batch_size=4,
        overlap=8,
        lr=3e-4,
        weight_decay=0.1,
        max_steps=50,
        val_every=20,
        val_batches=2,
        amp_bf16=False,
        compile=False,
        synthetic_data=True,
        optimizer="muon",
    ),
    # The real recipe, identical for every model in the sweep.
    "full": TrainingConfig(
        data_dir="datasets/full",
        epochs=3,
        batch_size=32,
        overlap=256,
        lr=3e-4,
        weight_decay=0.1,
    ),
    # `full` with Muon on the hidden matmul weights (aux params stay on AdamW at
    # `lr`, so the only variable vs `full` is the hidden-matrix optimizer). The
    # Muon group inherits weight_decay=0.1, which — coupled to lr 0.02 — is a much
    # stronger *effective* decay than AdamW's; the two variants below isolate it.
    "full-muon": TrainingConfig(
        data_dir="datasets/full",
        epochs=3,
        batch_size=32,
        overlap=256,
        lr=3e-4,
        weight_decay=0.1,
        optimizer="muon",
        muon_lr=0.02,
    ),
    # No weight decay on the Muon group (the modded-nanoGPT default). Aux/embed
    # params keep AdamW decay 0.1, exactly as in `full`.
    "full-muon-wd0": TrainingConfig(
        data_dir="datasets/full",
        epochs=3,
        batch_size=32,
        overlap=256,
        lr=3e-4,
        weight_decay=0.1,
        optimizer="muon",
        muon_lr=0.02,
        muon_weight_decay=0.0,
    ),
    # Muon group decay tuned so its *effective* per-step decay (muon_lr * wd)
    # matches AdamW's (lr * wd): 0.02 * 0.0015 == 3e-4 * 0.1 == 3e-5. This is the
    # apples-to-apples "same regularization, only the update rule differs" run.
    "full-muon-wdmatch": TrainingConfig(
        data_dir="datasets/full",
        epochs=3,
        batch_size=32,
        overlap=256,
        lr=3e-4,
        weight_decay=0.1,
        optimizer="muon",
        muon_lr=0.02,
        muon_weight_decay=0.0015,
    ),
    # --- Layout-consistent Muon (muon_canonical_scale=True) --------------------
    # Fixes flat's inverted fan-out/fan-in scale so flat and baseline get the same
    # per-layer Muon rule; the flat runs above used a gentler, inconsistent scale.
    # baseline is unaffected by the flag, so baseline/<name> == baseline/<name w/o
    # -fix>. These re-run the comparison on a level footing.
    "smoke-muon-fix": TrainingConfig(
        data_dir="datasets/smoke",
        epochs=1,
        batch_size=4,
        overlap=8,
        lr=3e-4,
        weight_decay=0.1,
        max_steps=50,
        val_every=20,
        val_batches=2,
        amp_bf16=False,
        compile=False,
        synthetic_data=True,
        optimizer="muon",
        muon_canonical_scale=True,
    ),
    "full-muon-fix": TrainingConfig(
        data_dir="datasets/full",
        epochs=3,
        batch_size=32,
        overlap=256,
        lr=3e-4,
        weight_decay=0.1,
        optimizer="muon",
        muon_lr=0.02,
        muon_canonical_scale=True,
    ),
    "full-muon-fix-wd0": TrainingConfig(
        data_dir="datasets/full",
        epochs=3,
        batch_size=32,
        overlap=256,
        lr=3e-4,
        weight_decay=0.1,
        optimizer="muon",
        muon_lr=0.02,
        muon_weight_decay=0.0,
        muon_canonical_scale=True,
    ),
    "full-muon-fix-wdmatch": TrainingConfig(
        data_dir="datasets/full",
        epochs=3,
        batch_size=32,
        overlap=256,
        lr=3e-4,
        weight_decay=0.1,
        optimizer="muon",
        muon_lr=0.02,
        muon_weight_decay=0.0015,
        muon_canonical_scale=True,
    ),
}


def model_config_from_dict(d: dict) -> ModelConfig:
    """Rebuild a model config from a metadata dict via the ``kind`` discriminator."""
    kinds = {"baseline": BaselineConfig, "flat": FlatConfig}
    return kinds[d["kind"]].model_validate(d)
