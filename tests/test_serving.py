"""Unit tests for Stage 5 serving reply cleaning and ChatML message building."""

from __future__ import annotations

from tinyvibe.serving import build_messages, clean_reply


def test_clean_reply_strips_leaked_user_turns() -> None:
    assert clean_reply("m đi ra r\nuser\nm đi ra r\n:))") == "m đi ra r"
    assert clean_reply("ok 7h nha<|im_end|>ignored") == "ok 7h nha"
    assert clean_reply("user") == ""


def test_build_messages_includes_partner_and_history() -> None:
    history = [
        {"role": "user", "content": "alo"},
        {"role": "assistant", "content": "sao m"},
    ]
    msgs = build_messages("tối lẩu ko", history=history, partner="Minh", partner_memory="bạn thân")
    assert msgs[0] == {"role": "system", "content": "Đang nhắn với: Minh\nThông tin: bạn thân"}
    assert msgs[1:] == [
        {"role": "user", "content": "alo"},
        {"role": "assistant", "content": "sao m"},
        {"role": "user", "content": "tối lẩu ko"},
    ]
