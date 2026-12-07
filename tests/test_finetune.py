"""Unit tests for Stage 4 ChatML tokenization and assistant-only loss masking."""

from __future__ import annotations

from tinyvibe.finetune.dataset import tokenize_chatml_with_assistant_mask


class _DummyTokenizer:
    """Minimal byte-level ChatML tokenizer for testing mask boundaries offline."""

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
    ) -> list[int]:
        parts = []
        for m in messages:
            parts.append(f"<{m['role']}>{m['content']}</{m['role']}>")
        if add_generation_prompt:
            parts.append("<assistant>")
        text = "".join(parts)
        return list(text.encode("utf-8")) if tokenize else text


def test_assistant_only_loss_masking() -> None:
    tok = _DummyTokenizer()
    messages = [
        {"role": "system", "content": "Đang nhắn với: Minh"},
        {"role": "user", "content": "tối đi lẩu ko"},
        {"role": "assistant", "content": "ok 7h"},
        {"role": "user", "content": "chỗ cũ nhé"},
        {"role": "assistant", "content": "chốt"},
    ]

    out = tokenize_chatml_with_assistant_mask(messages, tok, max_seq_len=512, enable_thinking=False)
    ids = out["input_ids"]
    labels = out["labels"]
    assert len(ids) == len(labels) == len(out["attention_mask"])

    unmasked_bytes = bytes(lbl for lbl in labels if lbl != -100).decode("utf-8")
    assert "ok 7h" in unmasked_bytes
    assert "chốt" in unmasked_bytes
    assert "Đang nhắn với: Minh" not in unmasked_bytes
    assert "tối đi lẩu ko" not in unmasked_bytes
    assert "chỗ cũ nhé" not in unmasked_bytes


def test_truncation_respects_max_seq_len() -> None:
    tok = _DummyTokenizer()
    messages = [
        {"role": "user", "content": "a" * 50},
        {"role": "assistant", "content": "b" * 50},
    ]
    out = tokenize_chatml_with_assistant_mask(messages, tok, max_seq_len=32)
    assert len(out["input_ids"]) == 32
    assert len(out["labels"]) == 32
    assert len(out["attention_mask"]) == 32
