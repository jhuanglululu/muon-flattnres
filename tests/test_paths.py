"""Run-directory resolution: records/ and checkpoints/ share one addressing scheme."""

from flattnres.train import run_dirs


def test_default_layout_by_model_training_seed():
    rec, ckpt = run_dirs("baseline", "full", 0)
    assert rec == "records/baseline/full/0"
    assert ckpt == "checkpoints/baseline/full/0"


def test_roots_are_overridable():
    rec, ckpt = run_dirs("flat2", "smoke", 7, records_root="/tmp/r", ckpt_root="/tmp/c")
    assert rec == "/tmp/r/flat2/smoke/7"
    assert ckpt == "/tmp/c/flat2/smoke/7"
