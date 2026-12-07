"""Quantitative (Val Loss & Perplexity) and qualitative evaluation: Base vs TinyVibe."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from tinyvibe.finetune.dataset import load_jsonl_sessions, tokenize_chatml_with_assistant_mask

DEFAULT_PROMPTS = [
    "tối đi ăn lẩu ko",
    "nay mệt quá chẳng muốn làm gì",
    "ê gửi tao cái link với",
    "[ảnh]",
    "cuối tuần rảnh ko đi cf",
]


def compute_val_metrics(
    model,
    tokenizer,
    val_file: Path,
    max_seq_len: int = 1024,
    max_samples: int = 100,
) -> dict[str, float]:
    """Compute assistant-only cross-entropy loss and perplexity on val_file."""
    rows = load_jsonl_sessions([val_file], max_samples=max_samples)
    total_loss = 0.0
    total_tokens = 0

    for row in rows:
        tok = tokenize_chatml_with_assistant_mask(
            row["messages"], tokenizer, max_seq_len=max_seq_len, enable_thinking=False
        )
        n_active = sum(1 for lbl in tok["labels"] if lbl != -100)
        if n_active == 0:
            continue
        input_ids = torch.tensor([tok["input_ids"]], device=model.device)
        attention_mask = torch.tensor([tok["attention_mask"]], device=model.device)
        labels = torch.tensor([tok["labels"]], device=model.device)
        with torch.no_grad():
            loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
        total_loss += float(loss.item()) * n_active
        total_tokens += n_active

    avg_loss = total_loss / max(1, total_tokens)
    return {
        "val_loss": round(avg_loss, 4),
        "val_perplexity": round(math.exp(min(avg_loss, 20.0)), 4),
        "eval_tokens": total_tokens,
    }


def generate_reply(
    model,
    tokenizer,
    user_text: str,
    system_prompt: str | None = None,
    max_new_tokens: int = 80,
    temperature: float = 0.7,
) -> str:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_text})

    try:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=0.9,
            repetition_penalty=1.15,
            pad_token_id=tokenizer.eos_token_id,
            stop_strings=["<|im_end|>", "<|im_start|>", "\nuser"],
            tokenizer=tokenizer,
        )
    new_tokens = out[0][inputs["input_ids"].shape[1] :]
    text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    for marker in ("\nuser", "<|im_end|>", "<|im_start|>"):
        if marker in text:
            text = text.split(marker, 1)[0].strip()
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Base vs Fine-tuned TinyVibe.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--val-file", type=Path, default=None, help="Optional dm_val.jsonl for loss/perplexity.")
    parser.add_argument("--partner", type=str, default=None, help="Optional partner name for system prompt.")
    args = parser.parse_args()

    sys_prompt = f"Đang nhắn với: {args.partner}" if args.partner else None
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True
    )
    base.eval()

    report: dict = {}
    if args.val_file and args.val_file.exists():
        report["base_metrics"] = compute_val_metrics(base, tokenizer, args.val_file)
    base_replies = [generate_reply(base, tokenizer, p, sys_prompt) for p in DEFAULT_PROMPTS]

    tuned = PeftModel.from_pretrained(base, str(args.adapter_dir))
    tuned.eval()
    if args.val_file and args.val_file.exists():
        report["tinyvibe_metrics"] = compute_val_metrics(tuned, tokenizer, args.val_file)
    tuned_replies = [generate_reply(tuned, tokenizer, p, sys_prompt) for p in DEFAULT_PROMPTS]

    report["comparisons"] = [
        {"prompt": p, "base": b, "tinyvibe": t}
        for p, b, t in zip(DEFAULT_PROMPTS, base_replies, tuned_replies)
    ]
    (args.adapter_dir / "eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if "base_metrics" in report:
        print(f"Base     -> {report['base_metrics']}")
        print(f"TinyVibe -> {report['tinyvibe_metrics']}")
    print("\n=== Base vs TinyVibe ===")
    for item in report["comparisons"]:
        print(f"\nUser: {item['prompt']}\n  Base    : {item['base']}\n  TinyVibe: {item['tinyvibe']}")


if __name__ == "__main__":
    main()
