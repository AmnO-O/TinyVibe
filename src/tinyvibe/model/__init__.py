"""From-scratch Tiny Hybrid Qwen3.5 Text Decoder (3:1 Gated DeltaNet + Gated Attention)."""

from tinyvibe.model.config import TinyQwen35Config
from tinyvibe.model.gpt import TinyQwen35

__all__ = ["TinyQwen35", "TinyQwen35Config"]
