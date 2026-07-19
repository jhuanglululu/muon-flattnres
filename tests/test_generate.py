"""Generation: rep-penalty math, checkpoint save->load round-trip, and
deterministic/length-bounded sampling."""

import json
import os
import sys

import torch

# scripts/ is not part of the installed package; import it from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flattnres.model_flat import FlatTransformer  # noqa: E402
from flattnres.variations import MODELS, FlatConfig  # noqa: E402
from scripts.generate import apply_rep_pen, generate_ids, load_model  # noqa: E402


def _tiny() -> FlatConfig:
    cfg = MODELS["tiny"]
    assert isinstance(cfg, FlatConfig)
    return cfg


def test_rep_pen_pushes_seen_tokens_down():
    logits = torch.tensor([2.0, -2.0, 0.5, 3.0])
    out = apply_rep_pen(logits, prev_ids=[0, 1, 3], pen=2.0)
    assert out[0].item() == 1.0  # positive: 2 / 2
    assert out[3].item() == 1.5  # positive: 3 / 2
    assert out[1].item() == -4.0  # negative: -2 * 2 (more negative)
    assert out[2].item() == 0.5  # untouched (not in prev_ids)
    # a no-op penalty leaves logits unchanged
    assert torch.equal(apply_rep_pen(logits, [0, 1], 1.0), logits)


def test_checkpoint_roundtrip(tmp_path):
    from safetensors.torch import save_file

    cfg = _tiny()
    model = FlatTransformer(cfg).eval()
    # save model weights as safetensors (drop tied lm_head, like the trainer does)
    sd = {k: v for k, v in model.state_dict().items() if k != "lm_head.weight"}
    save_file(sd, str(tmp_path / "100.safetensors"))
    with open(tmp_path / "metadata.json", "w") as f:
        json.dump({"model": "tiny", "model_config": cfg.model_dump()}, f)

    loaded, lcfg = load_model(str(tmp_path / "100.safetensors"), "cpu")
    assert lcfg == cfg
    idx = torch.randint(0, cfg.vocab_size, (1, 12))
    with torch.no_grad():
        assert torch.allclose(model(idx), loaded(idx), atol=1e-6)  # same weights -> same logits


def test_generate_is_deterministic_and_bounded():
    model = FlatTransformer(_tiny()).eval()
    prompt = [1, 2, 3]
    kw = dict(max_new_tokens=6, temperature=0.9, top_k=5, rep_pen=1.1, max_seq_len=32)

    torch.manual_seed(0)
    a = generate_ids(model, prompt, **kw)
    torch.manual_seed(0)
    b = generate_ids(model, prompt, **kw)

    assert a == b  # same seed -> same sample
    assert len(a) == 6  # exactly max_new_tokens, prompt excluded
    assert all(0 <= t < _tiny().vocab_size for t in a)


def test_greedy_generation_needs_no_seed():
    model = FlatTransformer(_tiny()).eval()
    kw = dict(max_new_tokens=5, temperature=0.0, top_k=0, rep_pen=1.0, max_seq_len=32)
    assert generate_ids(model, [1, 2], **kw) == generate_ids(model, [1, 2], **kw)


def test_embproj_only_generates_and_matches_config():
    from scripts.generate import EmbProjOnly

    cfg = _tiny()
    model = EmbProjOnly(cfg).eval()
    assert model.lm_head.weight is model.embed.weight  # tied like the real models
    out = model(torch.randint(0, cfg.vocab_size, (2, 8)))
    assert out.shape == (2, 8, cfg.vocab_size)
    ids = generate_ids(model, [0], max_new_tokens=12, max_seq_len=cfg.max_seq_len)
    assert len(ids) == 12 and all(0 <= i < cfg.vocab_size for i in ids)
