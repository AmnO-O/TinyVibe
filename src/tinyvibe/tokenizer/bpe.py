"""Custom Byte-level BPE Tokenizer for Vietnamese chat & emojis."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

_PRETOKENIZE_RE = re.compile(r" ?\S+|\s+")


def _merge_pair(seq: list[int] | tuple[int, ...], p0: int, p1: int, new_id: int) -> list[int]:
    merged: list[int] = []
    i = 0
    n = len(seq)
    while i < n:
        if i < n - 1 and seq[i] == p0 and seq[i + 1] == p1:
            merged.append(new_id)
            i += 2
        else:
            merged.append(seq[i])
            i += 1
    return merged


class ByteBPETokenizer:
    """Byte-level BPE operating on raw UTF-8 bytes (zero <UNK> tokens)."""

    def __init__(self, special_tokens: list[str] | None = None) -> None:
        self.special_tokens = special_tokens or ["<|pad|>", "<|user|>", "<|assistant|>", "<|eos|>"]
        self.merges: dict[tuple[int, int], int] = {}
        # Base 256 byte tokens: id -> raw bytes
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special_token_ids: dict[str, int] = {}

    def train(self, texts: list[str], vocab_size: int = 4096) -> None:
        """Learn BPE merge rules from raw UTF-8 texts until vocab_size is reached."""
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.special_token_ids = {}
        min_vocab = 256 + len(self.special_tokens)

        if vocab_size < min_vocab:
            raise ValueError("vocab_size must be at least 256 + len(special_tokens).")

        chunk_counts: Counter[tuple[int, ...]] = Counter()
        for text in texts:
            for chunk in _PRETOKENIZE_RE.findall(text):
                chunk_counts[tuple(chunk.encode("utf-8"))] += 1

        num_merges = vocab_size - min_vocab
        for step in range(num_merges):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for seq, freq in chunk_counts.items():
                for i in range(len(seq) - 1):
                    pair_counts[(seq[i], seq[i + 1])] += freq

            if not pair_counts:
                break

            best_pair = max(
                pair_counts.keys(),
                key=lambda p: (pair_counts[p], self.vocab[p[0]], self.vocab[p[1]]),
            )
            new_id = 256 + step
            p0, p1 = best_pair
            self.vocab[new_id] = self.vocab[p0] + self.vocab[p1]
            self.merges[best_pair] = new_id

            new_chunk_counts: Counter[tuple[int, ...]] = Counter()
            for seq, freq in chunk_counts.items():
                new_chunk_counts[tuple(_merge_pair(seq, p0, p1, new_id))] += freq
            chunk_counts = new_chunk_counts

        next_id = len(self.vocab)
        for token in self.special_tokens:
            self.vocab[next_id] = token.encode("utf-8")
            self.special_token_ids[token] = next_id
            next_id += 1

    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            best_pair = min(
                ((ids[i], ids[i + 1]) for i in range(len(ids) - 1)),
                key=lambda p: self.merges.get(p, float("inf")),
            )
            if best_pair not in self.merges:
                break
            ids = _merge_pair(ids, best_pair[0], best_pair[1], self.merges[best_pair])
        return ids

    def encode(self, text: str) -> list[int]:
        """Encode a string into token IDs using learned BPE merges."""
        if not text:
            return []
        out: list[int] = []
        for chunk in _PRETOKENIZE_RE.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def decode(self, ids: list[int]) -> str:
        """Decode token IDs back into a UTF-8 string in O(1) per token via self.vocab."""
        return b"".join(self.vocab[tid] for tid in ids).decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        """Save merges and special tokens to a JSON file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "special_tokens": self.special_tokens,
            "special_token_ids": self.special_token_ids,
            "merges": [[p0, p1, new_id] for (p0, p1), new_id in self.merges.items()],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ByteBPETokenizer:
        """Load tokenizer merges and rebuild O(1) byte vocab table."""
        payload = json.loads(path.read_text(encoding="utf-8"))
        tok = cls(special_tokens=payload["special_tokens"])
        tok.special_token_ids = payload["special_token_ids"]
        for p0, p1, new_id in payload["merges"]:
            tok.merges[(p0, p1)] = new_id
            tok.vocab[new_id] = tok.vocab[p0] + tok.vocab[p1]
        for s_tok, s_id in tok.special_token_ids.items():
            tok.vocab[s_id] = s_tok.encode("utf-8")
        return tok
