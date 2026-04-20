#!/usr/bin/env python3
"""Inference utilities for Socratic SAT teacher generation."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with finetuned Socratic teacher model")

    parser.add_argument("--mode", type=str, default="single", choices=["single", "interactive"])
    parser.add_argument("--model_name_or_path", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--trust_remote_code", action="store_true")

    parser.add_argument("--max_new_tokens", type=int, default=220)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--do_sample", action="store_true")

    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")

    # Single-turn mode inputs
    parser.add_argument("--passage", type=str, default="")
    parser.add_argument("--question", type=str, default="")
    parser.add_argument(
        "--options",
        type=str,
        default="",
        help="Either JSON list string or 'optA|||optB|||optC|||optD'",
    )
    parser.add_argument("--correct_answer", type=str, default="")
    parser.add_argument("--reasoning_steps", type=str, default="")
    parser.add_argument("--history", type=str, default="[]", help="JSON list or path to JSON file")
    parser.add_argument("--student_input", type=str, default="")

    return parser.parse_args()


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def parse_options(options_raw: str) -> list[str]:
    text = (options_raw or "").strip()
    if not text:
        return []

    if text.startswith("["):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                return [_stringify(x).strip() for x in parsed if _stringify(x).strip()]
        except Exception:
            pass

    if "|||" in text:
        return [chunk.strip() for chunk in text.split("|||") if chunk.strip()]

    return [text]


def parse_history(history_raw: str) -> list[list[str]]:
    text = (history_raw or "").strip()
    if not text:
        return []

    if os.path.exists(text):
        with open(text, "r", encoding="utf-8") as f:
            obj = json.load(f)
    else:
        obj = json.loads(text)

    history: list[list[str]] = []
    if isinstance(obj, list):
        for pair in obj:
            if isinstance(pair, list) and len(pair) == 2:
                history.append([_stringify(pair[0]), _stringify(pair[1])])
    return history


def build_sat_context(
    passage: str,
    question: str,
    options: list[str],
    correct_answer: str,
    reasoning_steps: str,
) -> str:
    lines = [
        "You are a Socratic SAT Verbal Reasoning tutor.",
        "Guide the student with concise probing questions and hints.",
        "Do not reveal the final answer directly unless the student has already reached a correct conclusion.",
    ]

    if passage.strip():
        lines.append("\n[Passage]")
        lines.append(passage.strip())

    if question.strip():
        lines.append("\n[Question]")
        lines.append(question.strip())

    if options:
        lines.append("\n[Options]")
        labels = ["A", "B", "C", "D"]
        for idx, opt in enumerate(options):
            label = labels[idx] if idx < len(labels) else f"Option{idx + 1}"
            lines.append(f"({label}) {opt}")

    if correct_answer.strip():
        lines.append("\n[Correct Answer (for tutor reference)]")
        lines.append(correct_answer.strip())

    if reasoning_steps.strip():
        lines.append("\n[Reasoning Steps]")
        lines.append(reasoning_steps.strip())

    return "\n".join(lines)


def choose_torch_dtype(args: argparse.Namespace) -> torch.dtype:
    if args.bf16:
        return torch.bfloat16
    if args.fp16:
        return torch.float16
    if torch.cuda.is_available():
        return torch.bfloat16
    return torch.float32


def load_model_and_tokenizer(args: argparse.Namespace):
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=args.trust_remote_code,
        torch_dtype=choose_torch_dtype(args),
        device_map="auto",
    )

    if args.adapter_path:
        model = PeftModel.from_pretrained(model, args.adapter_path)

    model.eval()
    return model, tokenizer


def generate_teacher_reply(
    model,
    tokenizer,
    context: str,
    history: list[list[str]],
    student_input: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
) -> str:
    messages: list[dict[str, str]] = []
    if context.strip():
        messages.append({"role": "system", "content": context.strip()})

    for pair in history:
        if not isinstance(pair, list) or len(pair) != 2:
            continue
        user_turn = _stringify(pair[0]).strip()
        teacher_turn = _stringify(pair[1]).strip()
        if user_turn:
            messages.append({"role": "user", "content": user_turn})
        if teacher_turn:
            messages.append({"role": "assistant", "content": teacher_turn})

    messages.append({"role": "user", "content": student_input.strip()})

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    model_inputs = tokenizer(prompt_text, return_tensors="pt")
    model_inputs = {k: v.to(model.device) for k, v in model_inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated_ids = output_ids[0][model_inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def run_single_mode(args: argparse.Namespace, model, tokenizer) -> None:
    if not args.student_input.strip():
        raise ValueError("--student_input is required in single mode")

    context = build_sat_context(
        passage=args.passage,
        question=args.question,
        options=parse_options(args.options),
        correct_answer=args.correct_answer,
        reasoning_steps=args.reasoning_steps,
    )
    history = parse_history(args.history)

    reply = generate_teacher_reply(
        model=model,
        tokenizer=tokenizer,
        context=context,
        history=history,
        student_input=args.student_input,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        do_sample=args.do_sample,
    )

    print("\n=== Teacher Reply ===")
    print(reply)


def run_interactive_mode(args: argparse.Namespace, model, tokenizer) -> None:
    print("Interactive Socratic teacher mode. Type 'exit' to stop.\n")

    context = build_sat_context(
        passage=args.passage,
        question=args.question,
        options=parse_options(args.options),
        correct_answer=args.correct_answer,
        reasoning_steps=args.reasoning_steps,
    )
    history = parse_history(args.history)

    while True:
        student_input = input("Student: ").strip()
        if not student_input:
            continue
        if student_input.lower() in {"exit", "quit"}:
            break

        reply = generate_teacher_reply(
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

        print(f"Teacher: {reply}\n")
        history.append([student_input, reply])


def main() -> None:
    args = parse_args()
    if args.bf16 and args.fp16:
        raise ValueError("Only one of --bf16 or --fp16 can be enabled.")

    model, tokenizer = load_model_and_tokenizer(args)

    if args.mode == "single":
        run_single_mode(args, model, tokenizer)
    else:
        run_interactive_mode(args, model, tokenizer)


if __name__ == "__main__":
    main()
