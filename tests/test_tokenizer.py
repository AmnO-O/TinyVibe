"""Unit tests for Stage 3 Byte-level BPE Tokenizer (remove @pytest.mark.xfail once implemented)."""

from __future__ import annotations

from pathlib import Path

import pytest

from tinyvibe.tokenizer import ByteBPETokenizer

SAMPLE_CORPUS = [
    "tối đi ăn lẩu ko bạn ơi 🍜",
    "tối nay bận rồi mai nhé 😂",
    "ok chốt 7h tối nha",
    "đang ở đâu thế ra cf đi",
] * 15


@pytest.mark.xfail(raises=NotImplementedError, reason="Stage 3 TODO")
def test_bpe_roundtrip_vietnamese_and_emojis() -> None:
    tok = ByteBPETokenizer()
    tok.train(SAMPLE_CORPUS, vocab_size=320)

    sample = "chào bạn 🍜 tối đi lẩu ko?\nok chốt 7h 🐧\n"
    ids = tok.encode(sample)
    assert len(ids) > 0
    assert tok.decode(ids) == sample


@pytest.mark.xfail(raises=NotImplementedError, reason="Stage 3 TODO")
def test_bpe_merges_compress_frequent_pairs() -> None:
    tok = ByteBPETokenizer()
    tok.train(SAMPLE_CORPUS, vocab_size=320)

    phrase = "tối đi ăn lẩu ko"
    ids = tok.encode(phrase)
    raw_byte_len = len(phrase.encode("utf-8"))
    assert len(ids) < raw_byte_len
    assert len(tok.merges) > 0
    assert len(tok.vocab) <= 320


@pytest.mark.xfail(raises=NotImplementedError, reason="Stage 3 TODO")
def test_bpe_special_tokens_registered() -> None:
    tok = ByteBPETokenizer(special_tokens=["<|pad|>", "<|user|>", "<|assistant|>", "<|eos|>"])
    tok.train(SAMPLE_CORPUS, vocab_size=300)

    assert len(tok.special_token_ids) == 4
    assert all(idx >= 256 for idx in tok.special_token_ids.values())
    assert len(set(tok.special_token_ids.values())) == 4


@pytest.mark.xfail(raises=NotImplementedError, reason="Stage 3 TODO")
def test_bpe_empty_and_unseen_characters() -> None:
    tok = ByteBPETokenizer()
    tok.train(["xin chào", "tạm biệt"] * 5, vocab_size=280)

    assert tok.encode("") == []
    assert tok.decode([]) == ""

    unseen = "こんにちは 🫡 €"
    assert tok.decode(tok.encode(unseen)) == unseen


@pytest.mark.xfail(raises=NotImplementedError, reason="Stage 3 TODO")
def test_bpe_save_and_load_preserves_encoding(tmp_path: Path) -> None:
    tok = ByteBPETokenizer()
    tok.train(SAMPLE_CORPUS, vocab_size=320)

    sample = "tối đi ăn lẩu ko bạn ơi 🍜"
    ids_before = tok.encode(sample)

    save_path = tmp_path / "bpe.json"
    tok.save(save_path)
    loaded = ByteBPETokenizer.load(save_path)

    assert loaded.encode(sample) == ids_before
    assert loaded.decode(ids_before) == sample
