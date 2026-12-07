"""Unit tests for the Messenger data pipeline using mock Facebook JSON."""

from __future__ import annotations

import json
from pathlib import Path

from tinyvibe.pipeline import (
    Message,
    chunk_session,
    extract_message,
    fix_encoding,
    merge_turns,
    process_thread,
    run_pipeline,
    scrub_pii,
    should_keep_thread,
    split_sessions,
    to_chatml_session,
)


def _mojibake(text: str) -> str:
    return text.encode("utf-8").decode("latin1")


def test_fix_encoding_restores_vietnamese_and_emojis() -> None:
    original = "chào bạn 🍜 tối đi lẩu ko"
    assert fix_encoding(_mojibake(original)) == original
    assert fix_encoding(original) == original


def test_scrub_pii_redacts_sensitive_fields() -> None:
    raw = "gọi 0912345678 hoặc +84987654321, stk 1903456789012, mail a@b.com"
    cleaned = scrub_pii(raw)
    assert "[SĐT]" in cleaned
    assert "[SỐ_TK]" in cleaned
    assert "[EMAIL]" in cleaned
    assert "0912345678" not in cleaned
    assert "1903456789012" not in cleaned
    assert "a@b.com" not in cleaned


def test_extract_message_handles_unsent_calls_and_media() -> None:
    assert extract_message({"sender_name": "A", "timestamp_ms": 1, "is_unsent": True, "content": "hi"}) is None
    assert extract_message({"sender_name": "A", "timestamp_ms": 1, "type": "Call", "call_duration": 12}) is None
    assert (
        extract_message(
            {
                "sender_name": "A",
                "timestamp_ms": 1,
                "content": _mojibake("Đã bày tỏ cảm xúc 😢 về tin nhắn của bạn"),
            }
        )
        is None
    )
    assert (
        extract_message(
            {
                "sender_name": "A",
                "timestamp_ms": 1,
                "content": _mojibake("Bạn đã đặt biệt danh cho Minh thành Béo."),
            }
        )
        is None
    )

    photo_msg = extract_message({"sender_name": "A", "timestamp_ms": 1, "photos": [{"uri": "x.jpg"}]})
    assert photo_msg == Message(sender="A", timestamp_ms=1, text="[ảnh]")

    sticker_msg = extract_message({"sender_name": "A", "timestamp_ms": 2, "sticker": {"uri": "s.png"}})
    assert sticker_msg == Message(sender="A", timestamp_ms=2, text="[sticker]")


def test_should_keep_thread_filters_groups_and_allowlist() -> None:
    dm = {"title": _mojibake("Minh Anh"), "thread_type": "Regular", "participants": [{"name": "A"}, {"name": "B"}]}
    group = {"title": _mojibake("Nhóm Lẩu"), "thread_type": "RegularGroup"}
    group_by_count = {"title": _mojibake("Nhóm Lớp"), "participants": [{"name": "A"}, {"name": "B"}, {"name": "C"}]}

    assert should_keep_thread(dm) is True
    assert should_keep_thread(group) is False
    assert should_keep_thread(group_by_count) is False
    assert should_keep_thread(group, allow_groups=True) is True
    assert should_keep_thread(group_by_count, allow_groups=True) is True
    assert should_keep_thread(dm, allowed_threads={"Minh Anh"}) is True
    assert should_keep_thread(dm, allowed_threads={"Người Khác"}) is False


def test_merge_turns_and_session_formatting() -> None:
    msgs = [
        Message(sender="Nam", timestamp_ms=100_000, text="ok đi"),
        Message(sender="Ban", timestamp_ms=20_000, text="lẩu ko"),
        Message(sender="Ban", timestamp_ms=10_000, text="yo"),
        Message(sender="Ban", timestamp_ms=20_000_000, text="mai nhé"),
    ]
    turns = merge_turns(msgs, max_gap_ms=120_000)
    assert len(turns) == 3
    assert turns[0].text == "yo\nlẩu ko"

    sessions = split_sessions(turns, session_gap_ms=4 * 3600 * 1000)
    assert len(sessions) == 2

    chatml = to_chatml_session(sessions[0], me_name="Nam")
    assert chatml == {
        "messages": [
            {"role": "user", "content": "yo\nlẩu ko"},
            {"role": "assistant", "content": "ok đi"},
        ]
    }
    assert to_chatml_session(sessions[1], me_name="Nam") is None

    icon_only = [
        Message(sender="Ban", timestamp_ms=1000, text="alo"),
        Message(sender="Nam", timestamp_ms=2000, text=":))\n<(\")"),
    ]
    assert to_chatml_session(icon_only, me_name="Nam") is None


def test_run_pipeline_end_to_end(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw" / "inbox" / "friend_1"
    raw_dir.mkdir(parents=True)
    out_dir = tmp_path / "processed"

    mock_thread = {
        "title": _mojibake("Bạn Thân"),
        "thread_type": "Regular",
        "messages": [
            {"sender_name": _mojibake("Nam"), "timestamp_ms": 200_000_000, "content": _mojibake("ok chốt 7h")},
            {"sender_name": _mojibake("Bạn Thân"), "timestamp_ms": 199_950_000, "content": _mojibake("tối ăn bún bò ko")},
            {"sender_name": _mojibake("Nam"), "timestamp_ms": 120_000, "content": _mojibake("đẹp vl")},
            {"sender_name": _mojibake("Bạn Thân"), "timestamp_ms": 100_000, "photos": [{"uri": "img.jpg"}]},
            {"sender_name": _mojibake("Bạn Thân"), "timestamp_ms": 90_000, "is_unsent": True, "content": "deleted"},
        ],
    }
    (raw_dir / "message_1.json").write_text(json.dumps(mock_thread), encoding="utf-8")

    counts = run_pipeline(raw_dir.parent.parent, out_dir, me_name="Nam", val_ratio=0.5)
    assert counts == {"dm_train": 1, "dm_val": 1, "group_train": 0, "group_val": 0}

    all_rows = [
        json.loads(line)
        for p in (out_dir / "dm_train.jsonl", out_dir / "dm_val.jsonl")
        for line in p.read_text(encoding="utf-8").splitlines()
    ]
    assert len(all_rows) == 2
    assert any(m["content"] == "[ảnh]" for row in all_rows for m in row["messages"])
    assert len(process_thread({"thread_type": "RegularGroup", "messages": []}, me_name="Nam")) == 0


def test_group_chat_prefix_and_separate_export(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw" / "inbox" / "group_1"
    raw_dir.mkdir(parents=True)
    out_dir = tmp_path / "processed"

    group_thread = {
        "title": _mojibake("Hội Lẩu"),
        "participants": [{"name": "Nam"}, {"name": "Minh"}, {"name": "Lan"}],
        "messages": [
            {"sender_name": "Nam", "timestamp_ms": 3000, "content": "oke 7h"},
            {"sender_name": "Lan", "timestamp_ms": 2000, "content": _mojibake("gửi bài tập")},
            {"sender_name": "Minh", "timestamp_ms": 1000, "content": _mojibake("lẩu ko")},
        ],
    }
    (raw_dir / "message_1.json").write_text(json.dumps(group_thread), encoding="utf-8")

    counts = run_pipeline(
        raw_dir.parent.parent,
        out_dir,
        me_name="Nam",
        val_ratio=0.0,
        allow_groups=True,
        include_partner=True,
    )
    assert counts["group_train"] == 1
    row = json.loads((out_dir / "group_train.jsonl").read_text(encoding="utf-8").strip())
    assert row["messages"][0] == {"role": "system", "content": "Đang nhắn trong nhóm: Hội Lẩu"}
    assert row["messages"][1] == {"role": "user", "content": "Minh: lẩu ko\nLan: gửi bài tập"}
    assert row["messages"][2] == {"role": "assistant", "content": "oke 7h"}


def test_chunk_session_and_include_partner() -> None:
    session = [
        Message(sender="Bạn" if i % 2 == 0 else "Nam", timestamp_ms=i * 1000, text=f"m{i}")
        for i in range(10)
    ]
    windows = chunk_session(session, max_turns=6, overlap_turns=2)
    assert len(windows) == 2
    assert len(windows[0]) == 6
    assert windows[1][0].text == "m4"

    thread = {
        "title": _mojibake("Minh Anh"),
        "participants": [{"name": "Nam"}, {"name": _mojibake("Minh Anh")}],
        "messages": [
            {"sender_name": "Nam", "timestamp_ms": 2000, "content": "oke"},
            {"sender_name": _mojibake("Minh Anh"), "timestamp_ms": 1000, "content": "đi ko"},
        ],
    }
    samples = process_thread(
        thread,
        me_name="Nam",
        include_partner=True,
        partner_memories={"Minh Anh": "bạn thân cùng lớp"},
    )
    assert samples[0]["messages"][0] == {
        "role": "system",
        "content": "Đang nhắn với: Minh Anh\nThông tin: bạn thân cùng lớp",
    }
