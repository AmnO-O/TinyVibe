"""Stateless filters for cleaning raw Facebook Messenger JSON messages."""

from __future__ import annotations

import re
from dataclasses import dataclass

_PHONE_RE = re.compile(r"(?<!\d)(?:\+84|0)(?:[\s.\-]?\d){8,10}(?!\d)")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_LONG_DIGITS_RE = re.compile(r"(?<!\d)\d{8,16}(?!\d)")
_SYSTEM_NOISE_RE = re.compile(
    r"^(?:"
    r"Đã bày tỏ cảm xúc .+ về tin nhắn của bạn|"
    r"Đã bỏ cảm xúc .+ về tin nhắn của bạn|"
    r"Reacted .+ to your message|"
    r".+ đã đặt biệt danh (?:cho|của) .+ (?:thành|là) .+|"
    r"Bạn đã đặt biệt danh (?:cho|của) .+ (?:thành|là) .+|"
    r".+ đã xóa biệt danh của .+|"
    r".+ đã đổi chủ đề.*|"
    r".+ đã đổi biểu tượng cảm xúc.*|"
    r".+ đã ghim một tin nhắn.*|"
    r"Bây giờ các bạn đã được kết nối trên Messenger\.?|"
    r"You are now connected on Messenger\.?|"
    r"Cuộc gọi (?:thoại|video) đã kết thúc\.?"
    r")$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Message:
    """Normalized chat message passed between pipeline filters."""

    sender: str
    timestamp_ms: int
    text: str


def fix_encoding(text: str) -> str:
    """Restore UTF-8 strings that Facebook Messenger exported as Latin-1 mojibake."""
    if not text:
        return text
    try:
        return text.encode("latin1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def scrub_pii(text: str) -> str:
    """Redact phone numbers, emails, and long numeric IDs/bank accounts."""
    text = _EMAIL_RE.sub("[EMAIL]", text)
    text = _PHONE_RE.sub("[SĐT]", text)
    text = _LONG_DIGITS_RE.sub("[SỐ_TK]", text)
    return text


def extract_message(raw_msg: dict) -> Message | None:
    """Convert a raw Messenger JSON message into a clean Message, or None to drop."""
    if raw_msg.get("is_unsent"):
        return None
    if raw_msg.get("type") == "Call" or "call_duration" in raw_msg:
        return None

    sender = fix_encoding(raw_msg.get("sender_name", "")).strip()
    timestamp_ms = raw_msg.get("timestamp_ms")
    if not sender or not isinstance(timestamp_ms, int):
        return None

    content = fix_encoding(raw_msg.get("content", "")).strip()
    if content:
        if _SYSTEM_NOISE_RE.match(content):
            return None
        text = scrub_pii(content)
    elif raw_msg.get("photos") or raw_msg.get("videos"):
        text = "[ảnh]"
    elif raw_msg.get("sticker"):
        text = "[sticker]"
    elif raw_msg.get("audio_files"):
        text = "[voice]"
    elif raw_msg.get("share"):
        text = "[link]"
    else:
        return None

    return Message(sender=sender, timestamp_ms=timestamp_ms, text=text)


def is_group_thread(thread_data: dict) -> bool:
    """Return True if the Messenger thread is a multi-person group chat."""
    thread_type = thread_data.get("thread_type")
    if thread_type is not None and thread_type != "Regular":
        return True
    participants = thread_data.get("participants")
    return isinstance(participants, list) and len(participants) > 2


def should_keep_thread(
    thread_data: dict,
    allowed_threads: set[str] | None = None,
    allow_groups: bool = False,
    max_group_participants: int | None = None,
) -> bool:
    """Filter out group chats (or oversized groups) and apply optional thread allowlist."""
    if is_group_thread(thread_data):
        if not allow_groups:
            return False
        participants = thread_data.get("participants")
        if (
            max_group_participants is not None
            and max_group_participants > 0
            and isinstance(participants, list)
            and len(participants) > max_group_participants
        ):
            return False

    if allowed_threads is not None:
        title = fix_encoding(thread_data.get("title", "")).strip()
        return title in allowed_threads
    return True


def merge_turns(messages: list[Message], max_gap_ms: int = 120_000) -> list[Message]:
    """Sort chronologically and merge consecutive bursts from the same sender."""
    if not messages:
        return []

    ordered = sorted(messages, key=lambda m: m.timestamp_ms)
    merged: list[Message] = [ordered[0]]

    for msg in ordered[1:]:
        prev = merged[-1]
        if msg.sender == prev.sender and (msg.timestamp_ms - prev.timestamp_ms) <= max_gap_ms:
            merged[-1] = Message(
                sender=prev.sender,
                timestamp_ms=msg.timestamp_ms,
                text=f"{prev.text}\n{msg.text}",
            )
        else:
            merged.append(msg)

    return merged
