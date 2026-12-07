"""Mini-pretraining loop skeleton for TinyQwen35 on tokenized chat data."""

from __future__ import annotations

import argparse
from pathlib import Path

from tinyvibe.model.config import TinyQwen35Config
from tinyvibe.model.gpt import TinyQwen35


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrain TinyQwen35 from scratch.")
    parser.add_argument("--data", type=Path, default=Path("data/processed/dm_train.jsonl"))
    parser.add_argument("--tokenizer", type=Path, default=Path("outputs/bpe_4k.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/tiny_qwen35"))
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    cfg = TinyQwen35Config()
    model = TinyQwen35(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"TinyQwen35 initialized ({n_params:,} params)")
    # TODO: Load ByteBPETokenizer, build (x, y) batches, AdamW + CosineLR + clip_grad_norm_, save checkpoint.
    raise NotImplementedError("Implement pretraining loop in pretrain.py")


if __name__ == "__main__":
    main()
