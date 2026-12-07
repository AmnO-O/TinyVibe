"""Session splitting and ChatML JSONL formatting."""

from __future__ import annotations

import random
import re

from tinyvibe.pipeline.filters import Message

_PLACEHOLDER_RE = re.compile(r"\[(?:ảnh|sticker|voice|link|SĐT|EMAIL|SỐ_TK)\]")
_HAS_WORD_RE = re.compile(r"[0-9A-Za-zÀ-ỹ]")


def _has_meaningful_text(text: str) -> bool:
    """Return True if text contains at least one letter or digit outside placeholders."""
    stripped = _PLACEHOLDER_RE.sub("", text)
    return bool(_HAS_WORD_RE.search(stripped))


def split_sessions(
    messages: list[Message],
    session_gap_ms: int = 4 * 3600 * 1000,
) -> list[list[Message]]:
    """Split sorted turns into sessions whenever the silence gap exceeds session_gap_ms."""
    if not messages:
        return []

    sessions: list[list[Message]] = [[messages[0]]]
    for msg in messages[1:]:
        if msg.timestamp_ms - sessions[-1][-1].timestamp_ms > session_gap_ms:
            sessions.append([msg])
        else:
            sessions[-1].append(msg)
    return sessions


def chunk_session(
    session: list[Message],
    max_turns: int = 16,
    overlap_turns: int = 4,
) -> list[list[Message]]:
    """Split long sessions into overlapping windows so context fits max_seq_len."""
    if max_turns <= 0 or len(session) <= max_turns:
        return [session]

    step = max(1, max_turns - max(0, overlap_turns))
    chunks: list[list[Message]] = []
    for start in range(0, len(session), step):
        window = session[start : start + max_turns]
        chunks.append(window)
        if start + max_turns >= len(session):
            break
    return chunks


def to_chatml_session(
    session: list[Message],
    me_name: str,
    system_prompt: str | None = None,
    prefix_user_names: bool = False,
    drop_icon_only_assistant: bool = True,
) -> dict | None:
    """Serialize a multi-turn session into ChatML format, or None if no valid pair exists."""
    raw_turns = []
    for msg in session:
        is_me = msg.sender == me_name
        if is_me and drop_icon_only_assistant and not _has_meaningful_text(msg.text):
            continue
        role = "assistant" if is_me else "user"
        content = f"{msg.sender}: {msg.text}" if (prefix_user_names and not is_me) else msg.text
        if raw_turns and raw_turns[-1]["role"] == role:
            raw_turns[-1]["content"] = f"{raw_turns[-1]['content']}\n{content}"
        else:
            raw_turns.append({"role": role, "content": content})

    # Ensure each training sample starts with a user prompt and ends with an assistant reply.
    while raw_turns and raw_turns[0]["role"] != "user":
        raw_turns.pop(0)
    while raw_turns and raw_turns[-1]["role"] != "assistant":
        raw_turns.pop()

    if len(raw_turns) < 2:
        return None

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(raw_turns)
    return {"messages": messages}


def train_val_split(
    samples: list[dict],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Deterministically split serialized sessions into train and validation sets."""
    if not samples:
        return [], []

    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)

    if len(shuffled) < 2 or val_ratio <= 0:
        return shuffled, []

    val_count = max(1, int(len(shuffled) * val_ratio))
    return shuffled[val_count:], shuffled[:val_count]
