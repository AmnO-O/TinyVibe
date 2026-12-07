"""Custom Byte-level BPE Tokenizer for Vietnamese chat & emojis."""

from __future__ import annotations

import json
from pathlib import Path


class ByteBPETokenizer:
    """Byte-level BPE operating on raw UTF-8 bytes (zero <UNK> tokens)."""

    def __init__(self, special_tokens: list[str] | None = None) -> None:
        self.special_tokens = special_tokens or ["<|pad|>", "<|user|>", "<|assistant|>", "<|eos|>"]
        self.merges: dict[tuple[int, int], int] = {}
        # Base 256 byte tokens: id -> raw bytes
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special_token_ids: dict[str, int] = {}

    def train(self, texts: list[str], vocab_size: int = 4096) -> None:
        """Learn BPE merge rules from raw UTF-8 texts until vocab_size is reached.

        TODO:
        1. Encode each text into a list of byte IDs (0..255).
        2. Repeat (vocab_size - 256 - len(special_tokens)) times:
           - Count adjacent pair frequencies across all sequences.
           - Pick the most frequent pair (p0, p1) and assign new_id.
           - Record merges[(p0, p1)] = new_id and vocab[new_id] = vocab[p0] + vocab[p1].
           - Replace all occurrences of (p0, p1) with new_id.
        3. Register special_tokens at the end of self.vocab / self.special_token_ids.
        """
        raise NotImplementedError("Implement ByteBPETokenizer.train()")

    def encode(self, text: str) -> list[int]:
        """Encode a string into token IDs using learned BPE merges.

        TODO:
        1. Convert text to UTF-8 byte IDs (0..255).
        2. Iteratively merge the pair with the lowest rank (earliest learned in self.merges)
           until no mergeable pair remains.
        """
        raise NotImplementedError("Implement ByteBPETokenizer.encode()")

    def decode(self, ids: list[int]) -> str:
        """Decode token IDs back into a UTF-8 string in O(1) per token via self.vocab.

        TODO:
        1. Concatenate self.vocab[i] for each id in ids (skipping or rendering special tokens).
        2. Decode combined bytes with .decode('utf-8', errors='replace').
        """
        raise NotImplementedError("Implement ByteBPETokenizer.decode()")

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
