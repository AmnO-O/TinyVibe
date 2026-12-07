"""Configuration for Tiny Hybrid Qwen3.5 Text Decoder."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TinyQwen35Config:
    """Scaled-down 3:1 Hybrid architecture inspired by Qwen/Qwen3.5-0.8B."""

    vocab_size: int = 4096
    hidden_size: int = 256
    num_hidden_layers: int = 4  # 3 GatedDeltaNet + 1 GatedAttention per cycle
    full_attention_interval: int = 4
    intermediate_size: int = 768
    max_seq_len: int = 256

    # Gated DeltaNet (linear attention layers)
    delta_num_heads: int = 4
    delta_head_dim: int = 64
    conv_kernel_size: int = 4

    # Gated Attention (full attention layers every 4th layer)
    attn_num_q_heads: int = 4
    attn_num_kv_heads: int = 2
    attn_head_dim: int = 64
    rope_dim: int = 32  # Partial RoPE: rotate first 32/64 dims
    rope_theta: float = 10000.0

    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        """Every 4th layer (index 3, 7, ...) uses full Gated Attention."""
        return (layer_idx + 1) % self.full_attention_interval == 0
