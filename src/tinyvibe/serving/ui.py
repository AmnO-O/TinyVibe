"""CLI and optional Gradio chat UI for testing TinyVibe locally."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tinyvibe.serving.engine import TinyVibeEngine


def run_cli(
    engine: TinyVibeEngine,
    partner: str | None,
    partner_memory: str | None,
    temperature: float,
) -> None:
    """Interactive terminal chat loop."""
    history: list[dict[str, str]] = []
    print("TinyVibe CLI Chat (gõ 'exit' để thoát, '/reset' để xóa lịch sử)")
    while True:
        try:
            user_text = input("\nBạn: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nTạm biệt!")
            break
        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}:
            break
        if user_text == "/reset":
            history.clear()
            print("[Đã xóa lịch sử hội thoại]")
            continue

        reply, tok_s = engine.reply(
            user_text,
            history=history,
            partner=partner,
            partner_memory=partner_memory,
            temperature=temperature,
        )
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": reply})
        # Keep last 12 turns so CPU/GPU context stays snappy
        history = history[-12:]
        print(f"TinyVibe ({tok_s} tok/s): {reply}")


def run_gradio(engine: TinyVibeEngine, default_partner: str, default_temp: float) -> None:
    """Launch a lightweight Gradio chat interface."""
    import gradio as gr

    def respond(message: str, chat_history: list[tuple[str, str]], partner: str, temp: float):
        msgs: list[dict[str, str]] = []
        for u, a in chat_history[-6:]:
            msgs.append({"role": "user", "content": u})
            msgs.append({"role": "assistant", "content": a})
        reply, tok_s = engine.reply(
            message, history=msgs, partner=partner or None, temperature=temp
        )
        return f"{reply}\n\n_({tok_s} tok/s)_"

    demo = gr.ChatInterface(
        fn=respond,
        title="TinyVibe Chat",
        additional_inputs=[
            gr.Textbox(value=default_partner, label="Đang nhắn với (tùy chọn)"),
            gr.Slider(0.1, 1.2, value=default_temp, step=0.1, label="Temperature"),
        ],
    )
    demo.launch()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with your fine-tuned TinyVibe clone.")
    parser.add_argument(
        "--adapter-dir",
        type=Path,
        default=Path("outputs/kaggle_v8/tinyvibe-qwen3.5-0.8b-lora"),
        help="Path to downloaded LoRA adapter directory.",
    )
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--partner", type=str, default=None, help="Optional partner name.")
    parser.add_argument("--memory-file", type=Path, default=None, help="Optional JSON mapping partner -> info.")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--gradio", action="store_true", help="Launch Gradio web UI instead of CLI.")
    args = parser.parse_args()

    memories = json.loads(args.memory_file.read_text(encoding="utf-8")) if args.memory_file else {}
    partner_memory = memories.get(args.partner) if args.partner else None

    print(f"Loading {args.base_model} + {args.adapter_dir}...")
    engine = TinyVibeEngine(adapter_dir=args.adapter_dir, base_model=args.base_model)
    if args.gradio:
        run_gradio(engine, default_partner=args.partner or "", default_temp=args.temperature)
    else:
        run_cli(engine, partner=args.partner, partner_memory=partner_memory, temperature=args.temperature)


if __name__ == "__main__":
    main()
