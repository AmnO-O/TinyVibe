"""Side-by-side qualitative evaluation: Base Qwen3.5-0.8B vs Fine-tuned TinyVibe."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DEFAULT_PROMPTS = [
    "tối đi ăn lẩu ko",
    "nay mệt quá chẳng muốn làm gì",
    "ê gửi tao cái link với",
    "[ảnh]",
    "cuối tuần rảnh ko đi cf",
]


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
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = out[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Base vs Fine-tuned TinyVibe replies.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--partner", type=str, default=None, help="Optional partner name for system prompt.")
    args = parser.parse_args()

    sys_prompt = f"Đang nhắn với: {args.partner}" if args.partner else None
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        args.base_model, quantization_config=bnb, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True
    )
    base.eval()

    base_replies = [generate_reply(base, tokenizer, p, sys_prompt) for p in DEFAULT_PROMPTS]
    tuned = PeftModel.from_pretrained(base, str(args.adapter_dir))
    tuned.eval()
    tuned_replies = [generate_reply(tuned, tokenizer, p, sys_prompt) for p in DEFAULT_PROMPTS]

    print("\n=== Base vs TinyVibe ===")
    for p, b, t in zip(DEFAULT_PROMPTS, base_replies, tuned_replies):
        print(f"\nUser: {p}\n  Base    : {b}\n  TinyVibe: {t}")


if __name__ == "__main__":
    main()
