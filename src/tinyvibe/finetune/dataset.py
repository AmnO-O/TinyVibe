"""ChatML dataset loading and assistant-only loss masking."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any


def _apply_template(
    tokenizer: Any,
    messages: list[dict[str, str]],
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> list[int]:
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": add_generation_prompt,
    }
    try:
        ids = tokenizer.apply_chat_template(messages, enable_thinking=enable_thinking, **kwargs)
    except TypeError:
        ids = tokenizer.apply_chat_template(messages, **kwargs)
    if hasattr(ids, "input_ids"):
        return list(ids.input_ids)
    return list(ids)


def tokenize_chatml_with_assistant_mask(
    messages: list[dict[str, str]],
    tokenizer: Any,
    max_seq_len: int = 1024,
    enable_thinking: bool = False,
) -> dict[str, list[int]]:
    """Tokenize a ChatML session and mask non-assistant tokens with -100."""
    full_ids = _apply_template(
        tokenizer, messages, add_generation_prompt=False, enable_thinking=enable_thinking
    )
    labels = [-100] * len(full_ids)

    for idx, msg in enumerate(messages):
        if msg["role"] != "assistant":
            continue
        prompt_ids = _apply_template(
            tokenizer, messages[:idx], add_generation_prompt=True, enable_thinking=enable_thinking
        )
        upto_ids = _apply_template(
            tokenizer, messages[: idx + 1], add_generation_prompt=False, enable_thinking=enable_thinking
        )
        start = min(len(prompt_ids), len(full_ids))
        end = min(len(upto_ids), len(full_ids))
        for pos in range(start, end):
            labels[pos] = full_ids[pos]

    input_ids = full_ids[:max_seq_len]
    labels = labels[:max_seq_len]
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


def load_jsonl_sessions(
    paths: list[Path],
    max_samples: int | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load and optionally subsample ChatML sessions from one or more JSONL files."""
    rows: list[dict[str, Any]] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    if max_samples is not None and len(rows) > max_samples:
        rng = random.Random(seed)
        rows = rng.sample(rows, max_samples)
    return rows
