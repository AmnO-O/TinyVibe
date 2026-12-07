"""Unified inference engine for fine-tuned TinyVibe LoRA adapters."""

from __future__ import annotations

import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def clean_reply(text: str) -> str:
    """Strip any leaked turn markers or special tokens from a generated reply."""
    for marker in ("<|im_end|>", "<|im_start|>", "\nuser\n", "\nuser"):
        if marker in text:
            text = text.split(marker, 1)[0]
    text = text.strip()
    if text == "user":
        return ""
    return text


def build_messages(
    user_text: str,
    history: list[dict[str, str]] | None = None,
    partner: str | None = None,
    partner_memory: str | None = None,
    system_prompt: str | None = None,
) -> list[dict[str, str]]:
    """Build ChatML message list with optional partner context and multi-turn history."""
    messages: list[dict[str, str]] = []
    sys_parts = [system_prompt] if system_prompt else []
    if partner and partner.strip():
        sys_parts.append(f"Đang nhắn với: {partner.strip()}")
    if partner_memory and partner_memory.strip():
        sys_parts.append(f"Thông tin: {partner_memory.strip()}")
    if sys_parts:
        messages.append({"role": "system", "content": "\n".join(sys_parts)})
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": user_text})
    return messages


class TinyVibeEngine:
    """Loads Base Qwen3.5-0.8B + LoRA adapter and runs stopped multi-turn generation."""

    def __init__(
        self,
        adapter_dir: Path,
        base_model: str = "Qwen/Qwen3.5-0.8B",
        enable_thinking: bool = False,
    ) -> None:
        self.enable_thinking = enable_thinking
        self.tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        has_cuda = torch.cuda.is_available()
        dtype = torch.float16 if has_cuda else torch.float32
        load_kwargs: dict = {"torch_dtype": dtype, "trust_remote_code": True}
        if has_cuda:
            load_kwargs["device_map"] = "auto"

        base = AutoModelForCausalLM.from_pretrained(base_model, **load_kwargs)
        self.model = PeftModel.from_pretrained(base, str(adapter_dir))
        self.model.eval()

    def reply(
        self,
        user_text: str,
        history: list[dict[str, str]] | None = None,
        partner: str | None = None,
        partner_memory: str | None = None,
        max_new_tokens: int = 80,
        temperature: float = 0.7,
    ) -> tuple[str, float]:
        """Generate a single reply and return (text, tokens_per_second)."""
        messages = build_messages(
            user_text, history=history, partner=partner, partner_memory=partner_memory
        )
        try:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        except TypeError:
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
                top_p=0.9,
                repetition_penalty=1.15,
                pad_token_id=self.tokenizer.eos_token_id,
                stop_strings=["<|im_end|>", "<|im_start|>", "\nuser"],
                tokenizer=self.tokenizer,
            )
        elapsed = max(1e-4, time.perf_counter() - t0)
        new_tokens = out[0][inputs["input_ids"].shape[1] :]
        tok_s = len(new_tokens) / elapsed
        raw_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return clean_reply(raw_text), round(tok_s, 2)
