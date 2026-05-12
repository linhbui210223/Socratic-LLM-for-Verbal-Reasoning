#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

# Standard run (finetuned vs base only)
python training/evaluate.py \
  --model_name_or_path Qwen/Qwen2.5-7B-Instruct \
  --adapter_path training/checkpoints \
  --test_file training/data/test_dialogue.jsonl \
  --judge_model gemini-2.5-flash \
  --output_dir training/eval_results \
  --max_overall_samples 250 \
  --ser_runs 3 \
  --bf16

# Frontier comparison run — adds gpt-4.1 pairwise + per-axis metrics.
# Requires OPENAI_API_KEY in .env. Use --skip_generation to reuse base/finetuned predictions.
#
# python training/evaluate.py \
#   --model_name_or_path Qwen/Qwen2.5-7B-Instruct \
#   --adapter_path training/checkpoints \
#   --test_file training/data/test_dialogue.jsonl \
#   --judge_model gemini-2.5-flash \
#   --output_dir training/eval_results \
#   --max_overall_samples 250 \
#   --ser_runs 3 \
#   --bf16 \
#   --frontier_models gpt-4.1 \
#   --frontier_sleep 0.5
