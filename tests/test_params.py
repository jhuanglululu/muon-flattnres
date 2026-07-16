"""Sanity: the sweep stays block-matched (see flattnres/variations.py) —
identical block dimensions, essentially identical sizes, comparable FLOPs —
and configs round-trip through their metadata dict form."""

import pytest

from flattnres.model_baseline import BaselineTransformer
from flattnres.model_flat import FlatTransformer
from flattnres.utils import baseline_flops_per_token, count_params, flat_flops_per_token
from flattnres.variations import MODELS, BaselineConfig, FlatConfig, model_config_from_dict

# Derived from MODELS so a new flat preset is covered without editing this file.
FLAT_KINDS = tuple(
    k for k, cfg in MODELS.items() if isinstance(cfg, FlatConfig) and not k.startswith("tiny")
)


def _baseline() -> BaselineConfig:
    cfg = MODELS["baseline"]
    assert isinstance(cfg, BaselineConfig)
    return cfg


def _flat(kind: str) -> FlatConfig:
    cfg = MODELS[kind]
    assert isinstance(cfg, FlatConfig)
    return cfg


def test_presets_shape_matched():
    b = _baseline()
    for kind in FLAT_KINDS:
        f = _flat(kind)
        assert b.d_model == f.d_model
        assert b.d_ff == f.d_ff
        assert b.n_head == f.n_head
        # same 24 blocks: baseline has 2 sublayers per layer, flat G per layer
        assert f.groups * f.n_layer == 2 * b.n_layer


def test_preset_sizes():
    base = count_params(BaselineTransformer(_baseline()))
    assert 40e6 <= base <= 50e6, f"baseline has {base:,} params, expected ~44M"
    for kind in FLAT_KINDS:
        flat = count_params(FlatTransformer(_flat(kind)))
        # each flat variant is the baseline's 24 blocks re-wired, differing
        # only in queries and norm bookkeeping — sizes essentially identical
        assert abs(flat - base) / base < 0.0005, (
            f"{kind} has {flat:,} params vs baseline {base:,}, expected <0.05% match"
        )


@pytest.mark.parametrize("kind", FLAT_KINDS)
def test_flops_are_comparable(kind):
    T = 1024
    bflops = baseline_flops_per_token(_baseline(), T)
    fflops = flat_flops_per_token(_flat(kind), T)
    ratio = fflops / bflops
    assert 0.95 <= ratio <= 1.05, f"FLOP ratio {kind}/baseline = {ratio:.3f} out of range"


@pytest.mark.parametrize("name", sorted(MODELS))
def test_config_roundtrips_through_metadata_dict(name):
    cfg = MODELS[name]
    assert model_config_from_dict(cfg.model_dump()) == cfg
