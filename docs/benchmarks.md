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

## 3. Track 2: LoRA `Qwen/Qwen3.5-0.8B` on Kaggle 2x T4 (Phase 4)

| Run | Quant / Dtype | LoRA (`r` / `alpha`) | Train Time | Val Loss | Perplexity |
| --- | --- | --- | --- | --- | --- |
| `base` | `fp16` | `-` | `-` | `4.1171` | `61.3785` |
| `tinyvibe-lora-v8` | `fp16` (LoRA `fp32`) | `16 / 32` | `20m 31s` (`294` steps) | `2.8469` | `17.2338` |
| `tinyvibe-lora-v9` | `fp16` (DM-only, `lr=1e-4`) | `16 / 32` | `15m 23s` (`192` steps) | `2.9080` | `18.3204` |

### Qualitative Vibe Comparison (Anonymized)

| Prompt (`user`) | Base `Qwen3.5-0.8B` | TinyVibe (Fine-Tuned) | Verdict |
| --- | --- | --- | --- |
| `"tối đi ăn lẩu ko"` | Dài dòng kiểu trợ lý AI (*"Câu trả lời là: Có thể..."*) | Ngắn, đúng vibe (*"m đi ra r / chắc ra / :))"*) | Đúng chất nhưng bị trôi sang lượt `user` kế tiếp |
| `"cuối tuần rảnh ko đi cf"` | Văn mẫu AI (*"Hiện tại, không có thông tin cụ thể..."*) | Tự nhiên (*":)) / đi đc / 🐧 / coi sao"*) | Cần thêm `stop_strings` lúc inference |
