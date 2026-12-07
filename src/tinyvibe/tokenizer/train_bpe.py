"""Train ByteBPETokenizer on processed Messenger chat JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tinyvibe.tokenizer.bpe import ByteBPETokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Byte-level BPE on chat JSONL.")
    parser.add_argument("--input", type=Path, default=Path("data/processed/dm_train.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("outputs/bpe_4k.json"))
    parser.add_argument("--vocab-size", type=int, default=4096)
    args = parser.parse_args()

    texts: list[str] = []
    with args.input.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            for msg in row["messages"]:
                if msg["role"] != "system":
                    texts.append(msg["content"])

    tok = ByteBPETokenizer()
    tok.train(texts, vocab_size=args.vocab_size)
    tok.save(args.output)
    print(f"Saved BPE tokenizer ({len(tok.vocab)} tokens) -> {args.output}")


if __name__ == "__main__":
    main()
