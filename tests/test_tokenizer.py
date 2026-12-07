"""Unit tests for Stage 3 Byte-level BPE Tokenizer (remove xfail once implemented)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tinyvibe.tokenizer import ByteBPETokenizer


@pytest.mark.xfail(raises=NotImplementedError, reason="Stage 3 TODO")
def test_bpe_train_encode_decode_roundtrip(tmp_path: Path) -> None:
    corpus = [
        "tối đi ăn lẩu ko bạn ơi 🍜",
        "tối nay bận rồi mai nhé 😂",
        "ok chốt 7h tối nha",
    ] * 10
    tok = ByteBPETokenizer()
    tok.train(corpus, vocab_size=300)

    sample = "chào bạn 🍜 tối đi lẩu ko!"
    ids = tok.encode(sample)
    assert len(ids) > 0
    assert tok.decode(ids) == sample

    save_path = tmp_path / "bpe.json"
    tok.save(save_path)
    loaded = ByteBPETokenizer.load(save_path)
    assert loaded.decode(loaded.encode(sample)) == sample
