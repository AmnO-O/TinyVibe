"""Pipeline orchestrator and CLI for processing Messenger JSON exports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tinyvibe.pipeline.filters import (
    extract_message,
    fix_encoding,
    is_group_thread,
    merge_turns,
    should_keep_thread,
)
from tinyvibe.pipeline.formatter import chunk_session, split_sessions, to_chatml_session, train_val_split


def _build_system_prompt(
    thread_data: dict,
    system_prompt: str | None,
    include_partner: bool,
    is_group: bool,
    partner_memories: dict[str, str] | None = None,
) -> str | None:
    parts = [system_prompt] if system_prompt else []
    partner = fix_encoding(thread_data.get("title", "")).strip()
    if include_partner and partner and partner != "Facebook User":
        label = "Đang nhắn trong nhóm" if is_group else "Đang nhắn với"
        parts.append(f"{label}: {partner}")
    if partner_memories and partner in partner_memories:
        note = partner_memories[partner].strip()
        if note:
            parts.append(f"Thông tin: {note}")
    return "\n".join(parts) if parts else None


def process_thread(
    thread_data: dict,
    me_name: str,
    allowed_threads: set[str] | None = None,
    allow_groups: bool = False,
    max_group_participants: int | None = 15,
    max_gap_ms: int = 120_000,
    session_gap_ms: int = 4 * 3600 * 1000,
    max_turns: int = 16,
    overlap_turns: int = 4,
    system_prompt: str | None = None,
    include_partner: bool = False,
    partner_memories: dict[str, str] | None = None,
) -> list[dict]:
    """Run all pipeline filters and formatters on a single Messenger thread dict."""
    if not should_keep_thread(
        thread_data,
        allowed_threads=allowed_threads,
        allow_groups=allow_groups,
        max_group_participants=max_group_participants,
    ):
        return []

    is_group = is_group_thread(thread_data)
    raw_messages = thread_data.get("messages", [])
    cleaned = [m for raw in raw_messages if (m := extract_message(raw)) is not None]
    turns = merge_turns(cleaned, max_gap_ms=max_gap_ms)
    sessions = split_sessions(turns, session_gap_ms=session_gap_ms)
    effective_prompt = _build_system_prompt(
        thread_data, system_prompt, include_partner, is_group, partner_memories
    )

    samples = []
    for session in sessions:
        for window in chunk_session(session, max_turns=max_turns, overlap_turns=overlap_turns):
            sample = to_chatml_session(
                window,
                me_name=me_name,
                system_prompt=effective_prompt,
                prefix_user_names=is_group,
            )
            if sample is not None:
                samples.append(sample)
    return samples


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_pipeline(
    input_dir: Path,
    output_dir: Path,
    me_name: str,
    val_ratio: float = 0.1,
    allowed_threads: set[str] | None = None,
    allow_groups: bool = False,
    max_group_participants: int | None = 15,
    max_turns: int = 16,
    overlap_turns: int = 4,
    system_prompt: str | None = None,
    include_partner: bool = False,
    partner_memories: dict[str, str] | None = None,
) -> dict[str, int]:
    """Process all message_*.json files and write separate DM and Group JSONL files."""
    dm_samples: list[dict] = []
    group_samples: list[dict] = []
    for json_path in sorted(input_dir.rglob("message_*.json")):
        with json_path.open("r", encoding="utf-8") as f:
            thread_data = json.load(f)
        rows = process_thread(
            thread_data,
            me_name=me_name,
            allowed_threads=allowed_threads,
            allow_groups=allow_groups,
            max_group_participants=max_group_participants,
            max_turns=max_turns,
            overlap_turns=overlap_turns,
            system_prompt=system_prompt,
            include_partner=include_partner,
            partner_memories=partner_memories,
        )
        if is_group_thread(thread_data):
            group_samples.extend(rows)
        else:
            dm_samples.extend(rows)

    dm_train, dm_val = train_val_split(dm_samples, val_ratio=val_ratio)
    _write_jsonl(output_dir / "dm_train.jsonl", dm_train)
    _write_jsonl(output_dir / "dm_val.jsonl", dm_val)

    counts = {
        "dm_train": len(dm_train),
        "dm_val": len(dm_val),
        "group_train": 0,
        "group_val": 0,
    }
    if allow_groups:
        group_train, group_val = train_val_split(group_samples, val_ratio=val_ratio)
        _write_jsonl(output_dir / "group_train.jsonl", group_train)
        _write_jsonl(output_dir / "group_val.jsonl", group_val)
        counts["group_train"] = len(group_train)
        counts["group_val"] = len(group_val)

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean Messenger JSON exports into ChatML JSONL.")
    parser.add_argument("--input", type=Path, required=True, help="Directory containing raw Messenger JSONs.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for output JSONL files.")
    parser.add_argument("--me", type=str, required=True, help="Your exact Facebook display name.")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio.")
    parser.add_argument("--allow-groups", action="store_true", help="Also export group chats to group_*.jsonl.")
    parser.add_argument("--max-group-size", type=int, default=15, help="Max participants for group chats (0=unlimited).")
    parser.add_argument("--include-partner", action="store_true", help="Add partner/group name to system prompt.")
    parser.add_argument("--memory-file", type=Path, default=None, help="Optional JSON mapping partner name -> note.")
    parser.add_argument("--max-turns", type=int, default=16, help="Max turns per chunked session.")
    parser.add_argument("--overlap-turns", type=int, default=4, help="Overlapping turns between chunks.")
    parser.add_argument("--threads", nargs="*", default=None, help="Optional list of allowed thread titles.")
    args = parser.parse_args()

    allowed = set(args.threads) if args.threads else None
    max_group = args.max_group_size if args.max_group_size > 0 else None
    memories = json.loads(args.memory_file.read_text(encoding="utf-8")) if args.memory_file else None
    counts = run_pipeline(
        input_dir=args.input,
        output_dir=args.output,
        me_name=args.me,
        val_ratio=args.val_ratio,
        allowed_threads=allowed,
        allow_groups=args.allow_groups,
        max_group_participants=max_group,
        max_turns=args.max_turns,
        overlap_turns=args.overlap_turns,
        include_partner=args.include_partner,
        partner_memories=memories,
    )
    print(
        f"Done -> {args.output}: "
        f"DM({counts['dm_train']} train, {counts['dm_val']} val) | "
        f"Group({counts['group_train']} train, {counts['group_val']} val)"
    )


if __name__ == "__main__":
    main()
