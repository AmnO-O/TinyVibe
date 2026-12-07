"""QLoRA fine-tuning script for Qwen3.5-0.8B optimized for Kaggle T4 (16GB VRAM)."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
import yaml
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

from tinyvibe.finetune.dataset import load_jsonl_sessions, tokenize_chatml_with_assistant_mask

DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")


class ChatMLDataset(Dataset):
    """Pre-tokenized ChatML sessions with assistant-only loss labels."""

    def __init__(self, samples: list[dict[str, list[int]]]) -> None:
        self.samples = [s for s in samples if any(lbl != -100 for lbl in s["labels"])]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return self.samples[idx]


def make_pad_collator(pad_token_id: int):
    """Pad variable-length input_ids, attention_mask, and labels (-100)."""

    def collate(batch: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        max_len = max(len(x["input_ids"]) for x in batch)
        input_ids, attention_mask, labels = [], [], []
        for item in batch:
            pad_len = max_len - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_token_id] * pad_len)
            attention_mask.append(item["attention_mask"] + [0] * pad_len)
            labels.append(item["labels"] + [-100] * pad_len)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


def train(
    config_path: Path,
    train_files: list[Path],
    val_files: list[Path],
    output_dir: Path | None = None,
    group_train: Path | None = None,
    group_limit: int | None = None,
) -> None:
    cfg: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model_id: str = cfg["model_id"]
    max_seq_len: int = cfg["max_seq_len"]
    enable_thinking: bool = cfg.get("enable_thinking", False)
    train_cfg = cfg["training"]
    out_dir = str(output_dir or train_cfg["output_dir"])

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    train_rows = load_jsonl_sessions(train_files, seed=train_cfg["seed"])
    if group_train and group_train.exists():
        train_rows.extend(load_jsonl_sessions([group_train], max_samples=group_limit, seed=train_cfg["seed"]))
    val_rows = load_jsonl_sessions(val_files, seed=train_cfg["seed"])

    train_ds = ChatMLDataset(
        [
            tokenize_chatml_with_assistant_mask(
                r["messages"], tokenizer, max_seq_len=max_seq_len, enable_thinking=enable_thinking
            )
            for r in train_rows
        ]
    )
    val_ds = ChatMLDataset(
        [
            tokenize_chatml_with_assistant_mask(
                r["messages"], tokenizer, max_seq_len=max_seq_len, enable_thinking=enable_thinking
            )
            for r in val_rows
        ]
    )
    print(f"Tokenized samples -> train: {len(train_ds)}, val: {len(val_ds)}")

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    device_map: dict[str, str] | str = {"": f"cuda:{local_rank}"} if torch.cuda.is_available() else "auto"
    load_in_4bit: bool = cfg.get("load_in_4bit", False)

    model_kwargs: dict[str, Any] = {
        "device_map": device_map,
        "torch_dtype": torch.float16,
        "trust_remote_code": True,
    }
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )

    model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
    model.config.use_cache = False
    if load_in_4bit:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()

    lora_cfg = cfg["lora"]
    peft_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["lora_alpha"],
        lora_dropout=lora_cfg["lora_dropout"],
        target_modules=lora_cfg["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    model.print_trainable_parameters()

    args = TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=float(train_cfg["learning_rate"]),
        warmup_steps=train_cfg["warmup_ratio"],
        lr_scheduler_type="cosine",
        logging_steps=train_cfg["logging_steps"],
        logging_first_step=True,
        eval_strategy="steps" if len(val_ds) > 0 else "no",
        eval_steps=train_cfg["eval_steps"],
        save_strategy="steps",
        save_steps=train_cfg["save_steps"],
        save_total_limit=2,
        fp16=train_cfg["fp16"],
        optim="paged_adamw_8bit" if load_in_4bit else "adamw_torch",
        ddp_find_unused_parameters=False if world_size > 1 else None,
        report_to="none",
        seed=train_cfg["seed"],
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds if len(val_ds) > 0 else None,
        data_collator=make_pad_collator(tokenizer.pad_token_id),
    )
    trainer.train()
    if trainer.is_world_process_zero():
        model.save_pretrained(out_dir)
        tokenizer.save_pretrained(out_dir)
        _save_training_logs(trainer.state.log_history, Path(out_dir))
        print(f"Saved LoRA adapter and logs to {out_dir}")


def _save_training_logs(log_history: list[dict[str, Any]], out_dir: Path) -> None:
    """Persist log_history JSON (with perplexity) and a loss curve PNG if matplotlib is available."""
    enriched = []
    for entry in log_history:
        row = dict(entry)
        if "eval_loss" in row:
            row["eval_perplexity"] = round(math.exp(min(row["eval_loss"], 20.0)), 4)
        enriched.append(row)
    (out_dir / "training_log.json").write_text(
        json.dumps(enriched, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    train_pts = [(e["step"], e["loss"]) for e in enriched if "loss" in e and "step" in e]
    eval_pts = [(e["step"], e["eval_loss"]) for e in enriched if "eval_loss" in e and "step" in e]
    if not train_pts:
        return

    plt.figure(figsize=(8, 4.5))
    plt.plot([p[0] for p in train_pts], [p[1] for p in train_pts], label="train_loss")
    if eval_pts:
        plt.plot([p[0] for p in eval_pts], [p[1] for p in eval_pts], marker="o", label="eval_loss")
    plt.xlabel("Step")
    plt.ylabel("Cross-Entropy Loss (Assistant-Only)")
    plt.title("TinyVibe Training & Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "loss_curve.png", dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for Qwen3.5-0.8B.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--train-files", type=Path, nargs="+", default=[Path("data/processed/dm_train.jsonl")])
    parser.add_argument("--val-files", type=Path, nargs="+", default=[Path("data/processed/dm_val.jsonl")])
    parser.add_argument("--group-train", type=Path, default=None, help="Optional group_train.jsonl to mix in.")
    parser.add_argument("--group-limit", type=int, default=800, help="Max group sessions to mix in.")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    train(
        config_path=args.config,
        train_files=args.train_files,
        val_files=args.val_files,
        output_dir=args.output_dir,
        group_train=args.group_train,
        group_limit=args.group_limit,
    )


if __name__ == "__main__":
    main()
