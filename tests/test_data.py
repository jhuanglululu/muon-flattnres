"""Sliding-window dataset: coverage, stride, next-token round-trip, smoke data."""

import numpy as np
import torch

from flattnres.data import SMOKE_VOCAB, WindowedDataset, ensure_smoke_data, write_bin


def _make_bin(tmp_path, n=50):
    path = str(tmp_path / "toy.bin")
    write_bin(path, np.arange(n))  # ids are their own index -> easy to verify
    return path


def test_window_covers_stream_with_correct_stride(tmp_path):
    ds = WindowedDataset(_make_bin(tmp_path, 50), seq_len=8, overlap=2)
    assert ds.stride == 6  # seq_len - overlap
    # consecutive windows advance by exactly `stride` (except the tail-aligned last)
    diffs = [b - a for a, b in zip(ds.starts, ds.starts[1:])]
    assert all(d == ds.stride for d in diffs[:-1])
    # the final window ends exactly at the last token -> full coverage, no padding
    assert ds.starts[-1] + ds.row_len == 50


def test_next_token_roundtrip(tmp_path):
    ds = WindowedDataset(_make_bin(tmp_path, 50), seq_len=8, overlap=2)
    for s in ds.starts:
        x, y = ds._xy(s)
        assert x.shape == (8,) and y.shape == (8,)
        # y is x shifted by one token (the training objective), by construction
        assert torch.equal(y[:-1], x[1:])
        # because ids == position, x[i] must equal its absolute stream index
        assert torch.equal(x, torch.arange(s, s + 8))


def test_get_batch_shapes_and_dtype(tmp_path):
    ds = WindowedDataset(_make_bin(tmp_path, 200), seq_len=16, overlap=4)
    g = torch.Generator().manual_seed(0)
    x, y = ds.get_batch(5, generator=g)
    assert x.shape == (5, 16) and y.shape == (5, 16)
    assert x.dtype == torch.int64


def test_smoke_data_is_deterministic_and_in_vocab(tmp_path):
    d1, d2 = str(tmp_path / "a"), str(tmp_path / "b")
    ensure_smoke_data(d1)
    ensure_smoke_data(d1)  # idempotent — second call is a no-op
    ensure_smoke_data(d2)
    a = np.memmap(f"{d1}/train.bin", dtype=np.uint16, mode="r")
    b = np.memmap(f"{d2}/train.bin", dtype=np.uint16, mode="r")
    assert np.array_equal(a, b)  # deterministic across builds
    assert int(a.max()) < SMOKE_VOCAB  # fits the `tiny` models' vocab
    # windows exist even at the largest model's seq_len (+1 for the target)
    assert len(a) >= 1024 + 1
