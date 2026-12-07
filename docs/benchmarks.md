# TinyVibe Benchmark Results

Track quantitative metrics and qualitative texting "vibe" checks across training runs.

---

## 1. Data Pipeline Stats (Phase 2)

| Metric | Value | Notes |
| --- | --- | --- |
| Raw threads processed | `-` | DM only (`Regular`) |
| Total merged turns | `-` | `max_gap = 2 min` |
| Train / Val sessions | `- / -` | `session_gap = 4 hours` |

---

## 2. Track 1: From-Scratch Tiny Model (Phase 3)

| Run | Architecture | Params | Vocab | Seq Len | Train Loss | Val Loss | Tokens/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `v0.1-baseline` | Tiny Hybrid (3:1) | `-` | `-` | `-` | `-` | `-` | `-` |

### Sample Generations (Sanity & Progression)
- **Step 0:** `...`
- **Step 1,000:** `...`
- **Step 5,000:** `...`

---

## 3. Track 2: QLoRA `Qwen/Qwen3.5-0.8B` on Kaggle T4 (Phase 4)

| Run | Quant / Dtype | LoRA (`r` / `alpha`) | Peak VRAM | Val Loss | Perplexity |
| --- | --- | --- | --- | --- | --- |
| `base` | `nf4` / `fp16` | `-` | `-` | `-` | `-` |
| `tinyvibe-qlora` | `nf4` / `fp16` | `16 / 32` | `-` | `-` | `-` |

### Qualitative Vibe Comparison (Anonymized)

| Prompt (`user`) | Base `Qwen3.5-0.8B` | TinyVibe (Fine-Tuned) | Verdict |
| --- | --- | --- | --- |
| `"tối đi lẩu ko"` | `-` | `-` | `-` |
| `"nay mệt quá"` | `-` | `-` | `-` |
| `"[ảnh]"` | `-` | `-` | `-` |
