#!/usr/bin/env python3
"""Gradio chat UI for the Socratic SAT teacher (HF model or Gemini backend)."""

from __future__ import annotations

import argparse
import os
from typing import Callable

import gradio as gr
from dotenv import load_dotenv

from pipeline.utils.data_loader import load_sat_examples_from_json
from training.inference import (
    DEFAULT_BASE_MODEL,
    build_sat_context,
    generate_teacher_reply,
    load_model_and_tokenizer,
)

DEFAULT_QUESTIONS_FILE = os.path.join("data", "filtered_questions_with_reasoning.json")

ReplyFn = Callable[[str, list[list[str]], str], str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gradio UI for Socratic teacher inference")
    parser.add_argument("--backend", type=str, default="hf", choices=["hf", "gemini"],
                        help="hf = local Qwen+LoRA; gemini = Gemini API (no GPU, great for laptop iteration)")

    # HF backend args
    parser.add_argument("--model_name_or_path", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=220)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--do_sample", action="store_true")

    # Gemini backend args
    parser.add_argument("--gemini_model", type=str, default="gemini-2.5-flash")

    # Server args
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Generate a public gradio.live link")
    parser.add_argument("--questions_file", type=str, default=DEFAULT_QUESTIONS_FILE,
                        help="Path to filtered_questions_with_reasoning.json for the preloaded dropdown")
    parser.add_argument("--num_preloaded", type=int, default=50,
                        help="How many questions to load into the dropdown")
    return parser.parse_args()


def load_preloaded_questions(path: str, n: int) -> list[dict]:
    if not path or not os.path.exists(path):
        return []
    try:
        examples = load_sat_examples_from_json(path, num_questions=n)
    except Exception as e:
        print(f"[warn] failed to load preloaded questions from {path}: {e}")
        return []

    preloaded = []
    for i, ex in enumerate(examples):
        stem = (ex.get("question_stem") or "").strip().replace("\n", " ")
        label = f"Q{i + 1}: {stem[:80]}" + ("…" if len(stem) > 80 else "")
        opts = ex.get("answer_options") or []
        opt_texts = [((o or {}).get("content") or "") for o in opts[:4]]
        while len(opt_texts) < 4:
            opt_texts.append("")
        correct_label = ""
        for idx, o in enumerate(opts[:4]):
            if (o or {}).get("is_correct"):
                correct_label = "ABCD"[idx]
                break
        preloaded.append({
            "label": label,
            "passage": ex.get("passage") or "",
            "question": ex.get("question_stem") or "",
            "options": opt_texts,
            "correct": correct_label,
            "reasoning": ex.get("reasoning_step") or "",
        })
    return preloaded


def make_hf_reply_fn(args: argparse.Namespace) -> ReplyFn:
    print(f"Loading base={args.model_name_or_path} adapter={args.adapter_path}…")
    model, tokenizer = load_model_and_tokenizer(args)
    print("HF model ready.")

    def reply_fn(context: str, history: list[list[str]], student_input: str) -> str:
        return generate_teacher_reply(
            model=model,
            tokenizer=tokenizer,
            context=context,
            history=history,
            student_input=student_input,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            do_sample=args.do_sample,
        )

    return reply_fn


def make_gemini_reply_fn(args: argparse.Namespace) -> ReplyFn:
    from langchain_google_genai import ChatGoogleGenerativeAI

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set (check your .env).")

    llm = ChatGoogleGenerativeAI(
        model=args.gemini_model,
        google_api_key=api_key,
        temperature=args.temperature,
    )
    print(f"Gemini backend ready: {args.gemini_model}")

    def reply_fn(context: str, history: list[list[str]], student_input: str) -> str:
        messages: list[tuple[str, str]] = []
        if context.strip():
            messages.append(("system", context.strip()))
        for pair in history:
            if not isinstance(pair, list) or len(pair) != 2:
                continue
            user_turn = (pair[0] or "").strip()
            teacher_turn = (pair[1] or "").strip()
            if user_turn:
                messages.append(("user", user_turn))
            if teacher_turn:
                messages.append(("assistant", teacher_turn))
        messages.append(("user", student_input.strip()))

        resp = llm.invoke(messages)
        return (getattr(resp, "content", None) or str(resp)).strip()

    return reply_fn


def build_ui(reply_fn: ReplyFn, backend_label: str, preloaded: list[dict]) -> gr.Blocks:
    preloaded_labels = [p["label"] for p in preloaded]

    with gr.Blocks(title="Socratic SAT Teacher") as demo:
        gr.Markdown(
            f"## Socratic SAT Teacher\n**Backend:** {backend_label}. "
            "Pick a preloaded question or paste your own, then chat as the student."
        )

        with gr.Row():
            with gr.Column(scale=1):
                if preloaded_labels:
                    preset_dd = gr.Dropdown(
                        label=f"Preloaded questions ({len(preloaded_labels)})",
                        choices=preloaded_labels,
                        value=None,
                    )
                else:
                    preset_dd = gr.Dropdown(
                        label="Preloaded questions (none found — check --questions_file)",
                        choices=[],
                        value=None,
                    )
                passage = gr.Textbox(label="Passage", lines=8, placeholder="Paste the SAT reading passage…")
                question = gr.Textbox(label="Question", lines=2)
                opt_a = gr.Textbox(label="Option A")
                opt_b = gr.Textbox(label="Option B")
                opt_c = gr.Textbox(label="Option C")
                opt_d = gr.Textbox(label="Option D")
                correct = gr.Textbox(label="Correct answer (tutor reference)", placeholder="e.g. B")
                reasoning = gr.Textbox(label="Reasoning steps (optional)", lines=3)

            with gr.Column(scale=1):
                chatbot = gr.Chatbot(label="Dialogue", height=500, type="messages")
                student_input = gr.Textbox(label="Student turn", placeholder="Type your student message…")
                with gr.Row():
                    send_btn = gr.Button("Send", variant="primary")
                    reset_btn = gr.Button("Reset chat")

        def on_send(msg, history, passage, question, a, b, c, d, correct, reasoning):
            msg = (msg or "").strip()
            if not msg:
                return history, ""

            options = [o for o in [a, b, c, d] if (o or "").strip()]
            context = build_sat_context(
                passage=passage or "",
                question=question or "",
                options=options,
                correct_answer=correct or "",
                reasoning_steps=reasoning or "",
            )

            # Messages-format history -> [[user, assistant], ...] for the reply_fn contract
            tuple_history: list[list[str]] = []
            pending_user: str | None = None
            for m in (history or []):
                role = (m or {}).get("role")
                content = (m or {}).get("content", "")
                if role == "user":
                    pending_user = content
                elif role == "assistant" and pending_user is not None:
                    tuple_history.append([pending_user, content])
                    pending_user = None

            reply = reply_fn(context, tuple_history, msg)

            new_history = (history or []) + [
                {"role": "user", "content": msg},
                {"role": "assistant", "content": reply},
            ]
            return new_history, ""

        send_btn.click(
            on_send,
            inputs=[student_input, chatbot, passage, question, opt_a, opt_b, opt_c, opt_d, correct, reasoning],
            outputs=[chatbot, student_input],
        )
        student_input.submit(
            on_send,
            inputs=[student_input, chatbot, passage, question, opt_a, opt_b, opt_c, opt_d, correct, reasoning],
            outputs=[chatbot, student_input],
        )
        reset_btn.click(lambda: ([], ""), inputs=None, outputs=[chatbot, student_input])

        def on_select_preset(label):
            if not label:
                return [gr.update()] * 8
            for p in preloaded:
                if p["label"] == label:
                    return (
                        p["passage"], p["question"],
                        p["options"][0], p["options"][1], p["options"][2], p["options"][3],
                        p["correct"], p["reasoning"],
                    )
            return [gr.update()] * 8

        preset_dd.change(
            on_select_preset,
            inputs=[preset_dd],
            outputs=[passage, question, opt_a, opt_b, opt_c, opt_d, correct, reasoning],
        )

    return demo


def main() -> None:
    load_dotenv()
    args = parse_args()
    if args.bf16 and args.fp16:
        raise ValueError("Only one of --bf16 or --fp16 can be enabled.")

    if args.backend == "hf":
        reply_fn = make_hf_reply_fn(args)
        backend_label = f"HF `{args.model_name_or_path}`" + (f" + LoRA `{args.adapter_path}`" if args.adapter_path else "")
    else:
        reply_fn = make_gemini_reply_fn(args)
        backend_label = f"Gemini `{args.gemini_model}`"

    preloaded = load_preloaded_questions(args.questions_file, args.num_preloaded)
    print(f"Preloaded {len(preloaded)} questions from {args.questions_file}")

    demo = build_ui(reply_fn, backend_label, preloaded)
    demo.queue().launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
