"""KV cache correctness: incremental decoding must reproduce the full forward.

This is the key property — rather than re-deriving expected values, we assert
that per-step cached logits equal a single full-sequence forward pass.
"""

import pytest
import torch

from flattnres.model_baseline import BaselineTransformer
from flattnres.model_flat import FlatTransformer
from flattnres.variations import MODELS, BaselineConfig, FlatConfig

torch.manual_seed(0)


def _models():
    b, f = MODELS["tiny-baseline"], MODELS["tiny"]
    assert isinstance(b, BaselineConfig) and isinstance(f, FlatConfig)
    return {
        "baseline": BaselineTransformer(b).eval(),
        "flat": FlatTransformer(f).eval(),
    }


@pytest.mark.parametrize("name", ["baseline", "flat"])
def test_incremental_matches_full_forward(name):
    model = _models()[name]
    T = 16
    idx = torch.randint(0, model.cfg.vocab_size, (1, T))
    with torch.no_grad():
        full = model(idx)  # (1, T, vocab)
        caches = model.init_kv_cache()
        for t in range(T):
            step = model(idx[:, t : t + 1], caches, start_pos=t)  # (1, 1, vocab)
            assert torch.allclose(step[0, 0], full[0, t], atol=1e-4), f"mismatch at position {t}"


@pytest.mark.parametrize("name", ["baseline", "flat"])
def test_prefill_then_decode_matches_full(name):
    # Prefill a prompt in one pass, then decode the rest one token at a time.
    model = _models()[name]
    T, prefill = 16, 6
    idx = torch.randint(0, model.cfg.vocab_size, (1, T))
    with torch.no_grad():
        full = model(idx)
        caches = model.init_kv_cache()
        pre = model(idx[:, :prefill], caches, start_pos=0)
        assert torch.allclose(pre[0, -1], full[0, prefill - 1], atol=1e-4)
        for t in range(prefill, T):
            step = model(idx[:, t : t + 1], caches, start_pos=t)
            assert torch.allclose(step[0, 0], full[0, t], atol=1e-4), f"mismatch at position {t}"
