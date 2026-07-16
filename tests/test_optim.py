"""Optimizer param groups: weight decay must skip the zero-init depth queries
and 1-D norm scales (decaying the queries would fight the anti-collapse)."""

import torch

from flattnres.model_flat import FlatTransformer
from flattnres.train import build_optimizer
from flattnres.variations import MODELS, FlatConfig, TrainingConfig


def test_queries_and_norms_are_excluded_from_weight_decay():
    torch.manual_seed(0)
    cfg = MODELS["tiny"]
    assert isinstance(cfg, FlatConfig)
    model = FlatTransformer(cfg)
    tcfg = TrainingConfig(
        data_dir="unused", epochs=1, batch_size=4, overlap=8, lr=3e-4, weight_decay=0.1
    )
    opt = build_optimizer(model, tcfg)

    decay_group, no_decay_group = opt.param_groups
    assert decay_group["weight_decay"] == 0.1
    assert no_decay_group["weight_decay"] == 0.0

    no_decay_ids = {id(p) for p in no_decay_group["params"]}
    for name, p in model.named_parameters():
        should_skip = p.ndim < 2 or name.endswith("query")
        assert (id(p) in no_decay_ids) == should_skip, name

    # sanity: at least one query actually landed in no-decay, matmul weights decay
    assert any(n.endswith("query") for n, _ in model.named_parameters())
    assert all(
        id(p) not in no_decay_ids
        for n, p in model.named_parameters()
        if n.endswith("Wqkv") or n.endswith("Wgu")
    )
