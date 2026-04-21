#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

python training/evaluate.py \
  --model_name_or_path Qwen/Qwen2.5-7B-Instruct \
  --adapter_path training/checkpoints \
  --test_file training/data/test_dialogue.jsonl \
  --judge_model gemini-2.5-flash \
  --output_dir training/eval_results \
  --max_overall_samples 250 \
  --ser_runs 3 \
  --bf16
