# TinyVibe Architecture & Reading Notes

TinyVibe follows a **Dual-Track Architecture**:
- **Track 1 (From Scratch):** Custom Byte-level BPE + Tiny Hybrid Text Decoder inspired by `Qwen/Qwen3.5-0.8B` (`3:1` Gated DeltaNet + Gated Attention) in pure PyTorch.
- **Track 2 (Practical Clone):** QLoRA fine-tuning on `Qwen/Qwen3.5-0.8B` (non-thinking chat mode, assistant-only loss masking) on Kaggle T4 (`fp16`).

---

## 1. End-to-End Flow

```mermaid
flowchart LR
    RAW["data/raw/*.json (Messenger)"] --> PIPE["Phase 2: Pipes & Filters"]
    PIPE --> DATA["data/processed/train.jsonl & val.jsonl"]
    DATA --> T1["Track 1: BPE + Tiny Hybrid Decoder (PyTorch)"]
    DATA --> T2["Track 2: QLoRA Qwen/Qwen3.5-0.8B (T4 fp16)"]
    T1 --> SERVE["Phase 5: Unified Engine & Chat UI"]
    T2 --> SERVE
```

---

## 2. Target Model Architecture (`Qwen/Qwen3.5-0.8B` & Tiny Scale-Down)

| Component | `Qwen/Qwen3.5-0.8B` (Reference) | Tiny Track 1 (Target Scale) |
| --- | --- | --- |
| **Hidden Dimension** | `1024` | `256` (or `384`) |
| **Layers** | `24` (`6 x (3 DeltaNet + 1 Gated Attn)`) | `4` or `8` (`1–2 x (3 DeltaNet + 1 Gated Attn)`) |
| **Gated DeltaNet** | 16 V heads, 16 QK heads, `head_dim=128` | 4 heads, `head_dim=64` |
| **Gated Attention** | 8 Q heads, 2 KV heads (GQA), `head_dim=256` | 4 Q heads, 2 KV heads (GQA), `head_dim=64` |
| **Partial RoPE** | `64` / `256` dims | `32` / `64` dims |
| **FFN (SwiGLU)** | `intermediate_dim = 3584` | `intermediate_dim = 768` |
| **Vocab & Embedding** | `248,320` (Tied LM Head) | `4,096`–`8,192` Byte-level BPE (Tied) |

```mermaid
flowchart TD
    IN["Token IDs (B, T)"] --> EMB["Token Embedding (Weight Tied)"]
    EMB --> CYCLE["Hybrid Stage x K (3:1 Pattern)"]

    subgraph CYCLE["4-Layer Hybrid Block"]
        direction TB
        D1["Layer 1: Gated DeltaNet (Conv1D + Delta Rule) -> SwiGLU"]
        D2["Layer 2: Gated DeltaNet (Conv1D + Delta Rule) -> SwiGLU"]
        D3["Layer 3: Gated DeltaNet (Conv1D + Delta Rule) -> SwiGLU"]
        F4["Layer 4: Gated Attention (GQA + Partial RoPE) -> SwiGLU"]
        D1 --> D2 --> D3 --> F4
    end

    CYCLE --> NF["Final RMSNorm"]
    NF --> HEAD["LM Head (Tied)"]
    HEAD --> OUT["Next-Token Logits (B, T, Vocab)"]
```

---

## 3. Core Papers to Read (Deep Dive)

1. **Gated Delta Networks** (*"Gated Delta Networks: Improving Mamba2 with Delta Rule"*, Yang et al.):
   - Focus on the block structure (causal `Conv1D` + SiLU + L2-norm on $Q, K$ + output gate) and the recurrent state update:
     $$S_t = \alpha_t S_{t-1}(I - \beta_t k_t k_t^\top) + \beta_t v_t k_t^\top$$
2. **Gated Attention & GQA + Partial RoPE**:
   - **Gated Attention:** Sigmoid output gate per attention head to suppress attention sinks.
   - **Grouped-Query Attention (GQA):** Sharing KV heads across Q head groups (4:1 ratio here) to cut KV cache memory.
   - **Partial RoPE:** Rotating only a subset of `head_dim` (`64/256`) to improve length generalization.
3. **Foundations (Reference):**
   - **RMSNorm**, **SwiGLU** (*GLU Variants Improve Transformer*), **RoFormer** (RoPE).
   - **QLoRA** (Dettmers et al., 2023) for 4-bit `nf4` fine-tuning in Stage 4.
