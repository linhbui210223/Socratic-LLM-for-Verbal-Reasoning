#!/usr/bin/env python3
"""LoRA finetuning script for Socratic SAT teacher style with TRL SFTTrainer."""

from __future__ import annotations

import argparse
import inspect
import json
import os
from typing import Any

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Socratic SAT teacher model with LoRA + TRL SFTTrainer")

    parser.add_argument("--model_name_or_path", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--validation_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="training/checkpoints")

    parser.add_argument("--num_train_epochs", type=float, default=3.0)
    parser.add_argument("--per_device_train_batch_size", type=int, default=4)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=4)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")
    parser.add_argument("--max_seq_length", type=int, default=2048)

    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--save_total_limit", type=int, default=5)

    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=128)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated LoRA target modules",
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)

    parser.add_argument("--bf16", action="store_true", help="Enable bfloat16")
    parser.add_argument("--fp16", action="store_true", help="Enable float16")
    parser.add_argument("--no_gradient_checkpointing", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true")

    parser.add_argument("--report_to", type=str, default="none", help="none,tensorboard,wandb")
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)

    return parser.parse_args()


def _stringify_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


_SYSTEM_PREFIX = "You are a Socratic SAT Verbal Reasoning tutor"


def _is_system_context(text: str) -> bool:
    """Check if text is the SAT question context (should be a system message)."""
    return text.startswith(_SYSTEM_PREFIX)


def format_sample_to_messages(sample: dict[str, Any]) -> dict[str, Any]:
    """Convert {prompt, response, history} into chat messages.

    Expected sample schema:
      {
        "prompt": "current student utterance",
        "response": "current teacher response",
        "history": [[previous_prompt, previous_response], ...]
      }

    The first entry (either history[0][0] for turn 1+ or prompt for turn 0)
    contains the SAT question context and is emitted as role ``system`` so
    that training matches the inference format in inference.py.
    """
    messages: list[dict[str, str]] = []

    history = sample.get("history") or []
    for i, pair in enumerate(history):
        if not isinstance(pair, list) or len(pair) != 2:
            continue

        prompt_text = _stringify_text(pair[0]).strip()
        response_text = _stringify_text(pair[1]).strip()

        if i == 0 and _is_system_context(prompt_text):
            messages.append({"role": "system", "content": prompt_text})
        elif prompt_text:
            messages.append({"role": "user", "content": prompt_text})

        if response_text:
            messages.append({"role": "assistant", "content": response_text})

    prompt_text = _stringify_text(sample.get("prompt")).strip()
    response_text = _stringify_text(sample.get("response")).strip()

    if not history and _is_system_context(prompt_text):
        messages.append({"role": "system", "content": prompt_text})
    elif prompt_text:
        messages.append({"role": "user", "content": prompt_text})

    if response_text:
        messages.append({"role": "assistant", "content": response_text})

    return {"messages": messages}


def load_and_format_dataset(path: str, max_samples: int | None = None):
    dataset = load_dataset("json", data_files=path, split="train")
    if max_samples is not None:
        dataset = dataset.select(range(min(max_samples, len(dataset))))

    columns_to_remove = list(dataset.column_names)
    dataset = dataset.map(
        format_sample_to_messages,
        remove_columns=columns_to_remove,
        desc=f"Formatting {os.path.basename(path)} to messages",
    )

    return dataset


def create_trainer(
    model,
    tokenizer,
    train_dataset,
    eval_dataset,
    peft_config,
    training_args,
):
    """Create SFTTrainer with compatibility across TRL versions."""
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "peft_config": peft_config,
    }

    signature = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in signature:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in signature:
        trainer_kwargs["tokenizer"] = tokenizer

    return SFTTrainer(**trainer_kwargs)


def build_sft_config(args: argparse.Namespace) -> SFTConfig:
    """Build SFTConfig with TRL-version-compatible argument names."""
    signature = inspect.signature(SFTConfig.__init__).parameters

    kwargs: dict[str, Any] = {
        "output_dir": args.output_dir,
        "num_train_epochs": args.num_train_epochs,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "lr_scheduler_type": args.lr_scheduler_type,
        "bf16": args.bf16,
        "fp16": args.fp16,
        "gradient_checkpointing": not args.no_gradient_checkpointing,
        "logging_steps": args.logging_steps,
        "eval_steps": args.eval_steps,
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "report_to": [],
        "run_name": args.run_name,
        "packing": False,
    }

    if args.report_to.strip().lower() != "none":
        kwargs["report_to"] = [x.strip() for x in args.report_to.split(",") if x.strip()]

    # TRL changed this field name across versions.
    if "max_seq_length" in signature:
        kwargs["max_seq_length"] = args.max_seq_length
    elif "max_length" in signature:
        kwargs["max_length"] = args.max_seq_length

    # Transformers/TRL strategy field naming can vary.
    if "evaluation_strategy" in signature:
        kwargs["evaluation_strategy"] = "steps"
    elif "eval_strategy" in signature:
        kwargs["eval_strategy"] = "steps"

    if "save_strategy" in signature:
        kwargs["save_strategy"] = "steps"

    filtered_kwargs = {k: v for k, v in kwargs.items() if k in signature}
    return SFTConfig(**filtered_kwargs)


def main() -> None:
    args = parse_args()

    if args.bf16 and args.fp16:
        raise ValueError("Only one of --bf16 or --fp16 can be enabled.")

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    print("Loading datasets...")
    train_dataset = load_and_format_dataset(args.train_file, args.max_train_samples)
    eval_dataset = load_and_format_dataset(args.validation_file, args.max_eval_samples)
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Valid samples: {len(eval_dataset)}")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    torch_dtype = None
    if args.bf16:
        torch_dtype = torch.bfloat16
    elif args.fp16:
        torch_dtype = torch.float16

    print("Loading base model...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=args.trust_remote_code,
        torch_dtype=torch_dtype,
    )

    gradient_checkpointing = not args.no_gradient_checkpointing
    if gradient_checkpointing:
        model.config.use_cache = False

    lora_target_modules = [x.strip() for x in args.lora_target_modules.split(",") if x.strip()]
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=lora_target_modules,
        task_type=TaskType.CAUSAL_LM,
    )

    training_args = build_sft_config(args)

    print("Initializing trainer...")
    trainer = create_trainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
        training_args=training_args,
    )

    print("Starting training...")
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    print("Saving final artifacts...")
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    args_path = os.path.join(args.output_dir, "train_args.json")
    with open(args_path, "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    print("Training complete.")
    print(f"Model/adapters saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
