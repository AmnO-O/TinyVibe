"""Pipeline orchestrator and CLI for processing Messenger JSON exports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tinyvibe.pipeline.filters import extract_message, fix_encoding, merge_turns, should_keep_thread
from tinyvibe.pipeline.formatter import chunk_session, split_sessions, to_chatml_session, train_val_split


def _build_system_prompt(
    thread_data: dict,
    system_prompt: str | None,
    include_partner: bool,
) -> str | None:
    parts = [system_prompt] if system_prompt else []
    if include_partner:
        partner = fix_encoding(thread_data.get("title", "")).strip()
        if partner and partner != "Facebook User":
            parts.append(f"Đang nhắn với: {partner}")
    return "\n".join(parts) if parts else None


def process_thread(
    thread_data: dict,
    me_name: str,
    allowed_threads: set[str] | None = None,
    allow_groups: bool = False,
    max_gap_ms: int = 120_000,
    session_gap_ms: int = 4 * 3600 * 1000,
    max_turns: int = 16,
    overlap_turns: int = 4,
    system_prompt: str | None = None,
    include_partner: bool = False,
) -> list[dict]:
    """Run all pipeline filters and formatters on a single Messenger thread dict."""
    if not should_keep_thread(thread_data, allowed_threads=allowed_threads, allow_groups=allow_groups):
        return []

    raw_messages = thread_data.get("messages", [])
    cleaned = [m for raw in raw_messages if (m := extract_message(raw)) is not None]
    turns = merge_turns(cleaned, max_gap_ms=max_gap_ms)
    sessions = split_sessions(turns, session_gap_ms=session_gap_ms)
    effective_prompt = _build_system_prompt(thread_data, system_prompt, include_partner)

    samples = []
    for session in sessions:
        for window in chunk_session(session, max_turns=max_turns, overlap_turns=overlap_turns):
            sample = to_chatml_session(window, me_name=me_name, system_prompt=effective_prompt)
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
    max_turns: int = 16,
    overlap_turns: int = 4,
    system_prompt: str | None = None,
    include_partner: bool = False,
) -> tuple[int, int]:
    """Process all message_*.json files under input_dir and write train/val JSONL."""
    samples: list[dict] = []
    for json_path in sorted(input_dir.rglob("message_*.json")):
        with json_path.open("r", encoding="utf-8") as f:
            thread_data = json.load(f)
        samples.extend(
            process_thread(
                thread_data,
                me_name=me_name,
                allowed_threads=allowed_threads,
                allow_groups=allow_groups,
                max_turns=max_turns,
                overlap_turns=overlap_turns,
                system_prompt=system_prompt,
                include_partner=include_partner,
            )
        )

    train_rows, val_rows = train_val_split(samples, val_ratio=val_ratio)
    _write_jsonl(output_dir / "train.jsonl", train_rows)
    _write_jsonl(output_dir / "val.jsonl", val_rows)
    return len(train_rows), len(val_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean Messenger JSON exports into ChatML JSONL.")
    parser.add_argument("--input", type=Path, required=True, help="Directory containing raw Messenger JSONs.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for train.jsonl and val.jsonl.")
    parser.add_argument("--me", type=str, required=True, help="Your exact Facebook display name.")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation split ratio.")
    parser.add_argument("--allow-groups", action="store_true", help="Include RegularGroup threads.")
    parser.add_argument("--include-partner", action="store_true", help="Add partner name to system prompt.")
    parser.add_argument("--max-turns", type=int, default=16, help="Max turns per chunked session.")
    parser.add_argument("--overlap-turns", type=int, default=4, help="Overlapping turns between chunks.")
    parser.add_argument("--threads", nargs="*", default=None, help="Optional list of allowed thread titles.")
    args = parser.parse_args()

    allowed = set(args.threads) if args.threads else None
    n_train, n_val = run_pipeline(
        input_dir=args.input,
        output_dir=args.output,
        me_name=args.me,
        val_ratio=args.val_ratio,
        allowed_threads=allowed,
        allow_groups=args.allow_groups,
        max_turns=args.max_turns,
        overlap_turns=args.overlap_turns,
        include_partner=args.include_partner,
    )
    print(f"Done: {n_train} train sessions, {n_val} val sessions -> {args.output}")


if __name__ == "__main__":
    main()
