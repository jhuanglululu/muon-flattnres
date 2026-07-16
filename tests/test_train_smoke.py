"""End-to-end smoke test: the trainer runs, writes records + safetensors
checkpoints (top-3 best + current + best.json + metadata), resumes from
current, and the record.jsonl follows the schema (meta line first, then
step/eval lines with the required fields).

Guards integration across data -> model -> loss -> optimizer -> checkpoint IO.
"""

import glob
import json
import os

import numpy as np
import pytest
from safetensors import safe_open

from flattnres.data import write_bin
from flattnres.train import train
from flattnres.variations import TRAININGS, TrainingConfig


def _write_data(tmp_path, vocab=64, n=6000):
    data_dir = tmp_path / "data"
    data_dir.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    write_bin(str(data_dir / "train.bin"), rng.integers(0, vocab, size=n))
    write_bin(str(data_dir / "val.bin"), rng.integers(0, vocab, size=n // 4))
    return str(data_dir)


def _register(monkeypatch, tmp_path, epochs) -> str:
    """Register a tiny test recipe under a temporary training-variation name."""
    tcfg = TrainingConfig(
        data_dir=_write_data(tmp_path),
        epochs=epochs,
        batch_size=4,
        overlap=8,
        lr=3e-4,
        weight_decay=0.1,
        val_every=20,
        val_batches=2,
        amp_bf16=False,
        compile=False,
    )
    monkeypatch.setitem(TRAININGS, "testrec", tcfg)
    return "testrec"


def _roots(tmp_path):
    return dict(records_root=str(tmp_path / "records"), ckpt_root=str(tmp_path / "checkpoints"))


@pytest.mark.parametrize("model", ["tiny", "tiny-baseline"])
def test_train_writes_artifacts_and_records(tmp_path, monkeypatch, model):
    training = _register(monkeypatch, tmp_path, epochs=2)
    train(model, training, seed=0, device="cpu", **_roots(tmp_path))

    ckpt_dir = str(tmp_path / "checkpoints" / model / training / "0")
    rec_path = str(tmp_path / "records" / model / training / "0" / "record.jsonl")

    meta = json.load(open(os.path.join(ckpt_dir, "metadata.json")))
    assert meta["model"] == model and meta["training"] == training and meta["seed"] == 0

    # always-saved full-state checkpoint for resume, with its sidecar
    assert os.path.exists(os.path.join(ckpt_dir, "current.safetensors"))
    sidecar = json.load(open(os.path.join(ckpt_dir, "current.json")))
    assert sidecar["model"] == model and sidecar["resume_epoch"] == 2

    # top-K best (model weights), tracked in best.json, at most 3, and no .pt files
    best = json.load(open(os.path.join(ckpt_dir, "best.json")))
    assert 1 <= len(best) <= 3
    steps = [
        p
        for p in glob.glob(os.path.join(ckpt_dir, "*.safetensors"))
        if not p.endswith("current.safetensors")
    ]
    assert len(steps) == len(best)
    assert not glob.glob(os.path.join(ckpt_dir, "*.pt"))
    # best.json is sorted ascending by val loss
    assert [r["val_loss"] for r in best] == sorted(r["val_loss"] for r in best)

    # a best checkpoint holds model weights but NOT the tied head or optimizer state
    with safe_open(steps[0], framework="pt") as f:
        keys = set(f.keys())
    assert "embed.weight" in keys
    assert "lm_head.weight" not in keys
    assert not any(k.startswith("opt.") for k in keys)

    # record.jsonl: meta line first, then step lines with the required fields
    lines = [json.loads(line) for line in open(rec_path)]
    assert lines[0]["type"] == "meta"
    assert lines[0]["model"] == model and "config" in lines[0]
    step_lines = [r for r in lines if r["type"] == "step"]
    eval_lines = [r for r in lines if r["type"] == "eval"]
    assert step_lines and eval_lines
    for r in step_lines[:5]:
        for field in ("step", "epoch", "loss", "lr", "grad_norm", "tokens_seen", "sec_per_step"):
            assert field in r, f"step line missing {field}"
    assert all("val_loss" in r and "step" in r for r in eval_lines)
    # steps are monotonically increasing
    steps_seen = [r["step"] for r in step_lines]
    assert steps_seen == sorted(steps_seen)


def test_resume_continues_from_current(tmp_path, monkeypatch):
    training = _register(monkeypatch, tmp_path, epochs=1)
    roots = _roots(tmp_path)
    train("tiny", training, seed=0, device="cpu", **roots)

    ckpt_dir = str(tmp_path / "checkpoints" / "tiny" / training / "0")
    assert json.load(open(os.path.join(ckpt_dir, "current.json")))["resume_epoch"] == 1

    # resume with a larger epoch budget: should start at epoch 1 and finish it
    training2 = _register(monkeypatch, tmp_path, epochs=2)
    train("tiny", training2, seed=0, device="cpu", resume=True, **roots)
    ckpt_dir2 = str(tmp_path / "checkpoints" / "tiny" / training2 / "0")
    assert json.load(open(os.path.join(ckpt_dir2, "current.json")))["resume_epoch"] == 2


def test_max_steps_caps_the_run(tmp_path, monkeypatch):
    tcfg = TrainingConfig(
        data_dir=_write_data(tmp_path),
        epochs=5,
        batch_size=4,
        overlap=8,
        lr=3e-4,
        weight_decay=0.1,
        max_steps=7,
        val_every=100,
        val_batches=1,
        amp_bf16=False,
        compile=False,
    )
    monkeypatch.setitem(TRAININGS, "capped", tcfg)
    train("tiny", "capped", seed=0, device="cpu", **_roots(tmp_path))
    rec_path = str(tmp_path / "records" / "tiny" / "capped" / "0" / "record.jsonl")
    steps = [json.loads(line) for line in open(rec_path)]
    assert max(r["step"] for r in steps if r["type"] == "step") == 7
