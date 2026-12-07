"""Unit tests for Stage 3 TinyQwen35 Hybrid model (remove xfail once implemented)."""

from __future__ import annotations

import pytest
import torch

from tinyvibe.model import TinyQwen35, TinyQwen35Config


def test_tiny_config_3_to_1_layout() -> None:
    cfg = TinyQwen35Config()
    assert [cfg.is_full_attention_layer(i) for i in range(4)] == [False, False, False, True]


@pytest.mark.xfail(raises=NotImplementedError, reason="Stage 3 TODO")
def test_tiny_qwen35_forward_and_causal() -> None:
    cfg = TinyQwen35Config(vocab_size=128, hidden_size=64, intermediate_size=128, max_seq_len=32)
    model = TinyQwen35(cfg)
    model.eval()

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss = model(x, targets=x)
    assert logits.shape == (2, 16, cfg.vocab_size)
    assert loss is not None and loss.item() > 0

    # Causal check: changing token at t=10 must not change logits at t<10
    x2 = x.clone()
    x2[:, 10] = (x2[:, 10] + 1) % cfg.vocab_size
    logits2, _ = model(x2)
    assert torch.allclose(logits[:, :10, :], logits2[:, :10, :], atol=1e-5)


@pytest.mark.xfail(raises=NotImplementedError, reason="Stage 3 TODO")
def test_tiny_qwen35_overfit_one_batch() -> None:
    torch.manual_seed(0)
    cfg = TinyQwen35Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        delta_num_heads=2,
        delta_head_dim=32,
        attn_num_q_heads=2,
        attn_num_kv_heads=1,
        attn_head_dim=32,
        rope_dim=16,
        max_seq_len=16,
    )
    model = TinyQwen35(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.roll(x, shifts=-1, dims=1)

    _, initial_loss = model(x, targets=y)
    for _ in range(30):
        opt.zero_grad()
        _, loss = model(x, targets=y)
        loss.backward()
        opt.step()
    _, final_loss = model(x, targets=y)
    assert final_loss.item() < initial_loss.item() * 0.5
