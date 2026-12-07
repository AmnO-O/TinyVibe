"""Tiny Hybrid Qwen3.5 Language Model assembly and sampling."""

from __future__ import annotations

import torch
import torch.nn as nn

from tinyvibe.model.config import TinyQwen35Config
from tinyvibe.model.layers import HybridBlock, RMSNorm


class TinyQwen35(nn.Module):
    """Pure PyTorch Tiny Hybrid Decoder-only LM (3:1 GatedDeltaNet + GatedAttention)."""

    def __init__(self, cfg: TinyQwen35Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([HybridBlock(cfg, i) for i in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return (logits, optional cross-entropy loss).

        TODO:
        1. Embed input_ids -> (B, T, hidden_size).
        2. Pass through each HybridBlock in self.layers.
        3. Apply self.norm and self.lm_head -> logits (B, T, vocab_size).
        4. If targets is provided, compute F.cross_entropy (ignore_index=-100).
        """
        raise NotImplementedError("Implement TinyQwen35.forward()")

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_p: float = 0.9,
    ) -> torch.Tensor:
        """Autoregressive sampling with Temperature and Top-p (Nucleus) filtering.

        TODO: Implement next-token loop clipped to self.cfg.max_seq_len.
        """
        raise NotImplementedError("Implement TinyQwen35.generate()")
