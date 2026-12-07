# TinyVibe

Personal Vietnamese conversational clone built with a **Dual-Track Architecture**:
1. **Track 1 (From Scratch):** Byte-level BPE tokenizer + Tiny GPT in pure PyTorch.
2. **Track 2 (Practical SLM):** QLoRA fine-tuning on a small Qwen Instruct model using personal Facebook Messenger exports.

See [plan.md](plan.md) for the full roadmap.

## Quickstart (Phase 1 & 2: Data Pipeline)

```bash
pip install -e ".[dev]"
pytest
```

Place your raw Facebook Messenger JSON files under `data/raw/` (ignored by Git) and run:

```bash
tinyvibe-pipeline --input data/raw --output data/processed --me "Your Facebook Name"
```
