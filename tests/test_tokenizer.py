"""Tokenizer: ids in range and a stable (idempotent) encode/decode round-trip."""

from flattnres.tokenizer import FlatTokenizer

SAMPLES = ["維基百科是一個自由的百科全書", "台灣位於東亞", "hello world 123"]


def test_ids_in_range():
    tok = FlatTokenizer()
    for s in SAMPLES:
        ids = tok.encode(s)
        assert all(0 <= i < tok.vocab_size for i in ids)


def test_encode_decode_is_stable():
    # decode() may not reproduce whitespace exactly, but re-encoding the decode
    # must reproduce the original ids — a round-trip that doesn't assume lossless
    # text reconstruction and doesn't reimplement tokenization.
    tok = FlatTokenizer()
    for s in SAMPLES:
        ids = tok.encode(s)
        assert tok.encode(tok.decode(ids)) == ids


def test_eos_appended():
    tok = FlatTokenizer()
    if tok.eos_id is not None:
        assert tok.encode("abc", add_eos=True)[-1] == tok.eos_id
