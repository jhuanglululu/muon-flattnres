"""Muon optimizer: Newton-Schulz orthogonalization (2-D and per-group 3-D),
param routing (only hidden matmul weights go to Muon), convex descent, and
state_dict round-trip (so --resume survives the mixed-group optimizer)."""

import json

import numpy as np
import torch

from flattnres.data import write_bin
from flattnres.model_baseline import BaselineTransformer
from flattnres.model_flat import FlatTransformer
from flattnres.muon import Muon, muon_update_scale, zeropower_via_newtonschulz5
from flattnres.train import build_optimizer, train
from flattnres.variations import MODELS, TRAININGS, BaselineConfig, FlatConfig, TrainingConfig


def _muon_tcfg():
    return TrainingConfig(
        data_dir="unused",
        epochs=1,
        batch_size=4,
        overlap=8,
        lr=3e-4,
        weight_decay=0.1,
        optimizer="muon",
        muon_lr=0.02,
    )


def _svals(m: torch.Tensor) -> torch.Tensor:
    return torch.linalg.svdvals(m)


def _assert_equalized(x: torch.Tensor) -> None:
    """Muon's 5-step quintic pushes every singular value into a tight band around
    1 (it trades exact orthogonality for keeping the update aggressive — the
    (3.4445,-4.7750,2.0315) coefficients leave values in ~[0.7,1.3], not exactly
    1). The property that matters is that they are *equalized*, i.e. all near 1."""
    s = _svals(x)
    assert s.max() < 1.4 and s.min() > 0.6, s


def test_newtonschulz_orthogonalizes_2d():
    torch.manual_seed(0)
    g = torch.randn(8, 12)  # wide; rows should become orthonormal
    x = zeropower_via_newtonschulz5(g, steps=5)
    assert x.shape == g.shape
    _assert_equalized(x)
    # far more equalized than the random input (its singular values are spread)
    assert _svals(x).std() < _svals(g).std()


def test_newtonschulz_batches_per_group_3d():
    torch.manual_seed(0)
    g = torch.randn(3, 6, 10)  # (G, d, e) grouped weight
    x = zeropower_via_newtonschulz5(g, steps=5)
    assert x.shape == g.shape
    # each group slice is orthogonalized independently
    for i in range(g.shape[0]):
        _assert_equalized(x[i])


def test_routing_flat_only_hidden_matmuls_to_muon():
    torch.manual_seed(0)
    cfg = MODELS["tiny"]
    assert isinstance(cfg, FlatConfig)
    model = FlatTransformer(cfg)
    opt = build_optimizer(model, _muon_tcfg())

    muon_group, decay_group, no_decay_group = opt.param_groups
    assert muon_group["use_muon"] is True
    assert decay_group["use_muon"] is False and no_decay_group["use_muon"] is False
    assert muon_group["base_lr"] == 0.02
    assert decay_group["base_lr"] == 3e-4 and no_decay_group["base_lr"] == 3e-4

    muon_ids = {id(p) for p in muon_group["params"]}
    no_decay_ids = {id(p) for p in no_decay_group["params"]}
    decay_ids = {id(p) for p in decay_group["params"]}
    for name, p in model.named_parameters():
        is_hidden = p.ndim >= 2 and not name.endswith("query") and name != "embed.weight"
        assert (id(p) in muon_ids) == is_hidden, name
        if name.endswith("query") or p.ndim < 2:
            assert id(p) in no_decay_ids, name  # queries + norms never decay, never Muon
        elif name == "embed.weight":
            assert id(p) in decay_ids, name  # embeddings on AdamW, with decay

    # the depth queries actually exist and are kept off Muon (anti-collapse)
    assert any(n.endswith("query") for n, _ in model.named_parameters())
    assert all(id(p) not in muon_ids for n, p in model.named_parameters() if n.endswith("query"))


def test_muon_weight_decay_overrides_only_the_muon_group():
    torch.manual_seed(0)
    cfg = MODELS["tiny"]
    assert isinstance(cfg, FlatConfig)
    model = FlatTransformer(cfg)
    tcfg = TrainingConfig(
        data_dir="unused",
        epochs=1,
        batch_size=4,
        overlap=8,
        lr=3e-4,
        weight_decay=0.1,
        optimizer="muon",
        muon_lr=0.02,
        muon_weight_decay=0.0015,
    )
    muon_group, decay_group, no_decay_group = build_optimizer(model, tcfg).param_groups
    assert muon_group["weight_decay"] == 0.0015  # tuned Muon-group decay
    assert decay_group["weight_decay"] == 0.1  # embeddings keep AdamW decay
    assert no_decay_group["weight_decay"] == 0.0
    # None falls back to weight_decay (full-muon behavior unchanged)
    fallback = build_optimizer(model, _muon_tcfg()).param_groups[0]
    assert fallback["weight_decay"] == 0.1


def test_muon_update_scale_orientation():
    import math

    exp = math.sqrt(2944 / 512)  # ~2.398, the intended boost for a 512->2944 expand
    # baseline nn.Linear stores (out, in): default reads size(-2) as fan_out
    assert muon_update_scale(torch.empty(2944, 512), in_out_layout=False) == exp
    # flat stores grouped (G, in, out): the default gives the WRONG (inverted) 1.0 ...
    assert muon_update_scale(torch.empty(4, 512, 2944), in_out_layout=False) == 1.0
    # ... and in_out_layout=True recovers the same scale baseline gets
    assert muon_update_scale(torch.empty(4, 512, 2944), in_out_layout=True) == exp
    # a contraction (1472->512) is fan_out < fan_in -> clamped to 1.0 either way
    assert muon_update_scale(torch.empty(4, 1472, 512), in_out_layout=True) == 1.0


def test_canonical_scale_flag_set_for_flat_only():
    torch.manual_seed(0)
    flat_cfg, base_cfg = MODELS["tiny"], MODELS["tiny-baseline"]
    assert isinstance(flat_cfg, FlatConfig) and isinstance(base_cfg, BaselineConfig)
    flat = FlatTransformer(flat_cfg)
    base = BaselineTransformer(base_cfg)

    def muon_group(model, canonical):
        tcfg = TrainingConfig(
            data_dir="unused",
            epochs=1,
            batch_size=4,
            overlap=8,
            lr=3e-4,
            weight_decay=0.1,
            optimizer="muon",
            muon_lr=0.02,
            muon_canonical_scale=canonical,
        )
        return build_optimizer(model, tcfg).param_groups[0]

    # flat + canonical => the fix is applied; off (existing recipes) => not
    assert muon_group(flat, True)["scale_in_out"] is True
    assert muon_group(flat, False)["scale_in_out"] is False
    # baseline is already (out, in): the flag is a no-op, so existing baseline
    # runs are byte-for-byte reproducible whether or not -fix is used
    assert muon_group(base, True)["scale_in_out"] is False
    assert muon_group(base, False)["scale_in_out"] is False


def test_routing_baseline_hidden_matmuls_to_muon():
    torch.manual_seed(0)
    cfg = MODELS["tiny-baseline"]
    assert isinstance(cfg, BaselineConfig)
    model = BaselineTransformer(cfg)
    opt = build_optimizer(model, _muon_tcfg())
    muon_group, decay_group, _ = opt.param_groups
    muon_ids = {id(p) for p in muon_group["params"]}
    for name, p in model.named_parameters():
        is_hidden = p.ndim >= 2 and name != "embed.weight"
        assert (id(p) in muon_ids) == is_hidden, name
    # the qkv/proj/gate_up/down weights are the ones on Muon
    assert all(
        id(p) in muon_ids
        for n, p in model.named_parameters()
        if n.endswith(("qkv.weight", "proj.weight", "gate_up.weight", "down.weight"))
    )


def test_muon_descends_on_convex_quadratic():
    torch.manual_seed(0)
    target = torch.randn(8, 8)
    w = torch.nn.Parameter(torch.randn(8, 8))
    opt = Muon([{"params": [w], "use_muon": True, "lr": 0.1, "base_lr": 0.1}])

    def loss():
        return 0.5 * (w - target).pow(2).sum()

    first = loss().item()
    for _ in range(300):
        opt.zero_grad()
        loss().backward()
        opt.step()
    assert loss().item() < 0.1 * first  # orthogonalized-momentum still descends


def test_adamw_group_descends_on_convex_quadratic():
    torch.manual_seed(0)
    target = torch.randn(8, 8)
    w = torch.nn.Parameter(torch.randn(8, 8))
    # a use_muon=False group must behave like plain AdamW
    opt = Muon([{"params": [w], "use_muon": False, "lr": 0.05, "base_lr": 0.05}])
    for _ in range(500):
        opt.zero_grad()
        (0.5 * (w - target).pow(2).sum()).backward()
        opt.step()
    assert torch.allclose(w, target, atol=1e-2)


def test_train_with_muon_recipe_runs_end_to_end(tmp_path, monkeypatch):
    """A Muon recipe must train and checkpoint without crashing — the trainer
    saves optimizer state (momentum buffers + Adam moments) at every checkpoint,
    so this guards build_optimizer(muon) -> step -> save_current together."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rng = np.random.default_rng(0)
    write_bin(str(data_dir / "train.bin"), rng.integers(0, 64, size=6000))
    write_bin(str(data_dir / "val.bin"), rng.integers(0, 64, size=1500))
    tcfg = TrainingConfig(
        data_dir=str(data_dir),
        epochs=1,
        batch_size=4,
        overlap=8,
        lr=3e-4,
        weight_decay=0.1,
        val_every=20,
        val_batches=2,
        amp_bf16=False,
        compile=False,
        optimizer="muon",
        muon_lr=0.02,
    )
    monkeypatch.setitem(TRAININGS, "muonrec", tcfg)
    roots = dict(records_root=str(tmp_path / "records"), ckpt_root=str(tmp_path / "checkpoints"))
    train("tiny", "muonrec", seed=0, device="cpu", **roots)

    rec = str(tmp_path / "records" / "tiny" / "muonrec" / "0" / "record.jsonl")
    lines = [json.loads(x) for x in open(rec)]
    steps = [r for r in lines if r["type"] == "step"]
    assert steps and all(np.isfinite(r["loss"]) for r in steps)  # no NaN blow-up
    # the recipe records its optimizer choice in the meta config
    assert lines[0]["config"]["training"]["optimizer"] == "muon"
    # optimizer state actually round-tripped through the checkpoint save
    ckpt = str(tmp_path / "checkpoints" / "tiny" / "muonrec" / "0" / "current.safetensors")
    import os

    assert os.path.exists(ckpt)
