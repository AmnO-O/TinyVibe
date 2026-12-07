**TinyVibe** is designed around a **Dual-Track Architecture**: Track 1 proves core engineering depth by building a BPE tokenizer and Tiny GPT model from scratch in pure PyTorch, while Track 2 delivers a genuinely usable conversational clone by fine-tuning an off-the-shelf Small Language Model (e.g., Qwen Instruct 0.5B–1.5B) on personal Facebook Messenger logs. Rather than living in scattered notebooks, the codebase is structured into clean, testable modules.

---

## 1. Project Folder Structure

This layout enforces clear separation between **Components** (independent modules) and **Connectors** (data transfer contracts), while keeping v1 lean and easy to iterate on:

```text
tiny-vibe/
├── data/                          # Local data storage (MUST be in .gitignore for privacy)
│   ├── raw/                       # Raw Facebook Messenger JSON exports
│   ├── interim/                   # Cleaned intermediate files (encoding fixed, scrubbed)
│   └── processed/                 # Training-ready datasets (JSONL / ChatML format)
├── src/
│   └── tinyvibe/
│       ├── __init__.py
│       ├── pipeline/              # [Pipes & Filters] Messenger data processing
│       │   ├── filters.py         # fix_encoding, scrub_noise_pii, filter_threads, merge_turns
│       │   ├── formatter.py       # Multi-turn session splitting & ChatML JSONL serialization
│       │   └── runner.py          # Pipeline CLI / orchestrator
│       ├── tokenizer/             # [From Scratch] Custom Byte-level BPE Tokenizer
│       │   ├── bpe.py             # Pair counting, merging, and O(1) vocab byte lookup
│       │   └── train_bpe.py       # Script to train vocab tailored to Vietnamese & slang
│       ├── model/                 # [From Scratch] Pure PyTorch Tiny GPT
│       │   ├── config.py          # Hyperparameters (n_layer, n_head, n_embd, vocab_size)
│       │   ├── layers.py          # RMSNorm, RoPE, SwiGLU, Causal Self-Attention
│       │   ├── gpt.py             # Complete Decoder-only Transformer assembly
│       │   └── pretrain.py        # Training loop (grad accumulation, checkpointing)
│       ├── finetune/              # [Practical Track] QLoRA fine-tuning for small Qwen Instruct
│       │   ├── config.yaml        # LoRA config (r, alpha, target_modules, fp16)
│       │   ├── train_qlora.py     # Training script optimized for Kaggle T4 (16GB VRAM)
│       │   └── evaluate.py        # Loss, Perplexity, and qualitative "vibe" benchmarks
│       └── serving/               # Inference & minimal chat UI
│           ├── engine.py          # Unified inference engine (Scratch GPT or LoRA Adapter)
│           └── ui.py              # Minimal CLI / Gradio chat testbed
├── notebooks/                     # Kaggle GPU runner notebooks
│   └── kaggle_train_t4.ipynb      # Thin wrapper importing directly from src/tinyvibe
├── tests/                         # Unit tests for data filters, BPE decode(), and tensor shapes
├── .gitignore                     # Strictly ignores data/, *.pt, *.safetensors, and .env
├── pyproject.toml                 # Dependency management & editable package install
└── README.md                      # Quickstart & architecture notes (polished after v1 works)
```

---

## 2. Step-by-Step Implementation Plan

The project is organized into **5 sequential phases**, each ending with a verifiable deliverable. Phases 1–3 can be built and tested right away using mock/public data even before you export your personal Messenger logs.

### Phase 1: Project Scaffolding & Privacy Guardrails (Day 1)

Establish a clean, reproducible codebase and enforce strict data privacy from the very first commit—without premature documentation boilerplate.

1. Initialize the `tiny-vibe` Git repository, configure `pyproject.toml` (using `uv` or `pip`), and set up an isolated Python virtual environment.
2. Configure `.gitignore` to strictly block `data/` (preventing accidental leaks of private chat logs) and heavy model weight files.
3. **Deliverable:** An installable local package (`pip install -e .`) with a clean `src/tinyvibe/` layout.

### Phase 2: Pipes-and-Filters Data Pipeline (Days 1–3)

Raw Messenger exports are notoriously messy; data quality determines roughly 80% of the final bot's realism. Implement each cleaning stage as a stateless, reusable filter sharing a standard message schema.

1. **Filter 1 – Mojibake Encoding Repair:** Facebook exports UTF-8 Vietnamese characters and emojis mangled as Latin-1 strings (e.g., `"chÃ o"` instead of `"chào"`). Implement `text.encode("latin1").decode("utf-8")` (with safe fallback) to cleanly restore Vietnamese diacritics and emojis.
2. **Filter 2 – Noise, Media Placeholders & PII Scrubber:** Drop unsent messages (`is_unsent`) and system noise (calls, reactions), replace standalone media/stickers with lightweight context placeholders (`[ảnh]`, `[sticker]`) so replies like *"đẹp vl"* keep context, and apply Regex rules to redact PII (phone numbers, bank accounts, passwords, addresses).
3. **Filter 3 – Thread & Pronoun Filtering:** Filter out multi-person group chats (`RegularGroup`) in v1 and support a thread/participant allowlist so close-friend DMs (*mày/tao*) don't mix with family/work chats (*con/mẹ*, *em/anh*).
4. **Filter 4 – Multi-Bubble Turn Merger:** Real texting rarely happens in single blocks—people send 3–4 short bursts in a row (*"yo"*, *"u free tonight?"*, *"hotpot?"*). Merge consecutive messages from the same sender sent within a short window (e.g., $\le 2$ minutes) into a single coherent conversational turn.
5. **Filter 5 – Multi-Turn Session Splitting & ChatML Formatting:** Segment chat history into conversation sessions (splitting whenever the time gap exceeds ~4 hours) and serialize **multi-turn sessions** (`[user, assistant, user, assistant, ...]`) clipped to `max_seq_len` into `train.jsonl` and `val.jsonl`.
6. **Deliverable:** Clean `train.jsonl` and `val.jsonl` datasets, backed by unit tests in `tests/test_pipeline.py` verifying every filter on mock Messenger JSON.

### Phase 3: Building Tiny GPT from Scratch (Days 4–8)

This track demonstrates first-principles mastery of LLM internals for your GitHub portfolio and resume. Because personal chat logs are small (a few MBs), keep the scratch model compact (~2M–10M params) to focus on architectural correctness and mechanics rather than deep semantics.

1. **Custom Byte-Level BPE Tokenizer (`tokenizer/bpe.py`):**
   * Implement byte-level BPE operating on raw UTF-8 bytes so Vietnamese text, slang, and emojis never trigger `<UNK>` tokens.
   * Train a compact vocabulary (~4,096 or 8,192 tokens) directly on your cleaned chat corpus.
   * Pre-compute the byte-mapping `vocab` table from learned `merges` to guarantee $O(1)$ lookup speed during `decode()`.
2. **Pure PyTorch GPT Architecture (`model/`):**
   * Build a modern Decoder-only Transformer (~2M–10M parameters) featuring **RMSNorm**, **RoPE** (Rotary Positional Embeddings), **SwiGLU**, and **Causal Multi-Head Attention** leveraging PyTorch's `F.scaled_dot_product_attention` for automatic FlashAttention support.
   * Apply **Weight Tying** between the token embedding layer and the final language modeling head to reduce parameter count and VRAM usage.
3. **Mini-Pretraining & Sampling (`model/pretrain.py`):**
   * Implement a clean training loop with Cosine Learning Rate Decay, Gradient Clipping, and inference sampling using Temperature + Top-p (Nucleus Sampling).
   * Verify with a quick 1-batch overfit check, then train on your processed chat logs (optionally mixed with a small public Vietnamese conversational dataset if personal logs are sparse) to observe convergence.
4. **Deliverable:** A trained Tiny GPT checkpoint, loss curve plots, and sample text generation logs tracking progression across training steps.

### Phase 4: Practical QLoRA Fine-Tuning on Kaggle T4 (Days 9–12)

A 2M–10M scratch model proves architectural skill and learns surface-level rhythm, but lacks deep semantic understanding. This phase produces a sharp, genuinely lifelike clone of your texting style.

1. **Base Model Selection:** Load a small, verified HuggingFace Qwen Instruct checkpoint (e.g., `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct`, or an available `Qwen3`/`Qwen3.5` small Instruct model), which offers strong Vietnamese fluency while fitting comfortably inside Kaggle's 16GB T4 VRAM.
2. **T4-Optimized QLoRA Setup (`finetune/train_qlora.py`):**
   * Enable 4-bit NormalFloat (`nf4`) quantization with double quantization and `bnb_4bit_compute_dtype=torch.float16` (T4 GPUs lack native `bf16` hardware support, making `fp16` mandatory).
   * Attach LoRA adapters to all linear projection layers (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`) with rank $r = 16$ and $\alpha = 32$.
   * **Assistant-Only Loss Masking:** Mask incoming `user` tokens with `-100` so cross-entropy loss is computed exclusively on *your* replies. This ensures the model adapts strictly to your personal vibe rather than mimicking your friends' writing habits.
3. **Qualitative & Quantitative Evaluation (`finetune/evaluate.py`):** Build a benchmark set of 20–30 typical prompts (dinner invites, study questions, rants, banter) and compare **Base Model** vs. **Fine-Tuned TinyVibe** outputs side-by-side.
4. **Deliverable:** Lightweight LoRA adapter weights (~30–60MB) and a structured evaluation comparison table.

### Phase 5: Minimal Serving & Portfolio Polish (Days 13–14)

Package your working models into an interactive chat app first, then polish docs once the bot speaks like you.

1. **Inference Engine & Chat UI (`serving/engine.py`, `serving/ui.py`):** Build a unified inference wrapper supporting a runtime switch between *"From-Scratch Tiny GPT"* and *"Fine-Tuned TinyVibe"*, paired with a minimal CLI / Gradio chat UI (with a `Temperature` slider and tokens/sec telemetry).
2. **Documentation & Showcase (`README.md`):** Add architecture diagrams, anonymized before/after chat comparisons, a 3-command quickstart guide, and optionally FastAPI / ADRs once v1.0 is solid.

---

## 3. Future Roadmap (Scaling to Multimodal & Agentic)

Once v1.0 (**Text SLM Chatbot**) is complete and polished, you can extend **TinyVibe**:

| Version | Key Upgrade | Architectural Style Applied |
| --- | --- | --- |
| **v1.5 – Local Edge** | Quantize and export the fine-tuned model to 4-bit **GGUF** to run locally on a laptop CPU via `llama.cpp`. | Performance Localization |
| **v1.8 – Multimodal Input** | Add an off-the-shelf Image Captioner/OCR (`[ảnh: ...]`) in front of the fine-tuned text SLM so it reacts to memes/photos in your style without training a VLM. | Modular Pipeline |
| **v2.0 – Persona Memory** | Add a central vector/relational store (SQLite/ChromaDB) tracking relationship profiles so the bot dynamically switches Vietnamese pronouns (*mày/tao* vs. *em/anh*). | **Repository Style** + RAG |
| **v2.5 – Auto-Reply Bot** | Subscribe to live incoming message webhooks (Telegram/Discord/Messenger) and dispatch asynchronous reply jobs through a message queue. | **Broadcast / Event-Driven Style** |
| **v3.0 – Agentic Vibe** | Equip the model with tool-calling capabilities to check your calendar, search nearby restaurants, or fetch info before replying to hangout invites. | **Agentic Architecture** |

---

Next step: scaffold Phase 1 (`.gitignore`, `pyproject.toml`, package layout) and build Phase 2 (`pipeline/` filters + unit tests using a realistic mock Messenger JSON sample) so everything is ready the moment you drop in your real `data/raw/` export.
