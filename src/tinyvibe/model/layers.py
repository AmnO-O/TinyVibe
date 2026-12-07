"""Building blocks for Tiny Hybrid Qwen3.5: RMSNorm, SwiGLU, PartialRoPE, GatedAttention, GatedDeltaNet."""

from __future__ import annotations

import torch
import torch.nn as nn

from tinyvibe.model.config import TinyQwen35Config


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: x * rsqrt(mean(x^2, dim=-1, keepdim=True) + eps) * weight
        raise NotImplementedError("Implement RMSNorm.forward()")


class SwiGLU(nn.Module):
    """SwiGLU Feed-Forward Network: down_proj(silu(gate_proj(x)) * up_proj(x))."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: Implement SwiGLU forward pass
        raise NotImplementedError("Implement SwiGLU.forward()")


class PartialRoPE(nn.Module):
    """Apply Rotary Position Embedding to the first rope_dim dimensions only."""

    def __init__(self, rope_dim: int, max_seq_len: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.rope_dim = rope_dim
        self.max_seq_len = max_seq_len
        self.theta = theta
        # TODO: Precompute cos/sin buffers (register_buffer, persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # TODO: Split q, k into [:rope_dim] (rotate) and [rope_dim:] (pass-through)
        raise NotImplementedError("Implement PartialRoPE.forward()")


class GatedAttention(nn.Module):
    """Full Causal Attention with GQA, Partial RoPE, and sigmoid output gate."""

    def __init__(self, cfg: TinyQwen35Config) -> None:
        super().__init__()
        self.num_q_heads = cfg.attn_num_q_heads
        self.num_kv_heads = cfg.attn_num_kv_heads
        self.head_dim = cfg.attn_head_dim
        q_dim = self.num_q_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim

        # Note: q_proj outputs Q + Gate (2 * q_dim) or use a separate gate_proj
        self.q_proj = nn.Linear(cfg.hidden_size, q_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=False)
        self.g_proj = nn.Linear(cfg.hidden_size, q_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, cfg.hidden_size, bias=False)
        self.rope = PartialRoPE(cfg.rope_dim, cfg.max_seq_len, cfg.rope_theta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO:
        # 1. Project q, k, v, g and reshape into heads.
        # 2. Apply PartialRoPE to q, k.
        # 3. Expand k, v heads for GQA (repeat_interleave).
        # 4. Run F.scaled_dot_product_attention(..., is_causal=True).
        # 5. Multiply by torch.sigmoid(g) and apply o_proj.
        raise NotImplementedError("Implement GatedAttention.forward()")


class GatedDeltaNet(nn.Module):
    """Linear Attention layer using Causal Conv1D + Gated Delta Rule."""

    def __init__(self, cfg: TinyQwen35Config) -> None:
        super().__init__()
        self.num_heads = cfg.delta_num_heads
        self.head_dim = cfg.delta_head_dim
        proj_dim = self.num_heads * self.head_dim

        self.in_proj_qkv = nn.Linear(cfg.hidden_size, proj_dim * 3, bias=False)
        self.in_proj_z = nn.Linear(cfg.hidden_size, proj_dim, bias=False)
        self.in_proj_a = nn.Linear(cfg.hidden_size, self.num_heads, bias=False)
        self.in_proj_b = nn.Linear(cfg.hidden_size, self.num_heads, bias=False)
        self.conv1d = nn.Conv1d(
            in_channels=proj_dim * 3,
            out_channels=proj_dim * 3,
            kernel_size=cfg.conv_kernel_size,
            padding=cfg.conv_kernel_size - 1,
            groups=proj_dim * 3,
            bias=False,
        )
        self.out_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.out_proj = nn.Linear(proj_dim, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO:
        # 1. qkv = silu(conv1d(in_proj_qkv(x).transpose(1, 2))[..., :T].transpose(1, 2))
        # 2. Split q, k, v; L2-normalize q and k along head_dim.
        # 3. Compute decay alpha = exp(-softplus(in_proj_a(x))) and write gate beta = sigmoid(in_proj_b(x)).
        # 4. Recurrent delta rule over t = 0..T-1:
        #    S = alpha_t * S * (I - beta_t * k_t @ k_t^T) + beta_t * v_t @ k_t^T
        #    y_t = S @ q_t
        # 5. Apply out_norm(y) * silu(z), reshape, and out_proj.
        raise NotImplementedError("Implement GatedDeltaNet.forward()")


class HybridBlock(nn.Module):
    """Pre-Norm Transformer/Hybrid block: Mixer (DeltaNet or GatedAttention) + SwiGLU FFN."""

    def __init__(self, cfg: TinyQwen35Config, layer_idx: int) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mixer: nn.Module = (
            GatedAttention(cfg) if cfg.is_full_attention_layer(layer_idx) else GatedDeltaNet(cfg)
        )
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg.hidden_size, cfg.intermediate_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: x = x + mixer(input_layernorm(x)); x = x + mlp(post_attention_layernorm(x))
        raise NotImplementedError("Implement HybridBlock.forward()")
