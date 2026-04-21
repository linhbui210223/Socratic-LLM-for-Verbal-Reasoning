#!/usr/bin/env bash
set -euo pipefail

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

python training/train.py \
  --model_name_or_path Qwen/Qwen2.5-7B-Instruct \
  --train_file training/data/train_dialogue.jsonl \
  --validation_file training/data/valid_dialogue.jsonl \
  --output_dir training/checkpoints \
  --num_train_epochs 3 \
  --per_device_train_batch_size 4 \
  --per_device_eval_batch_size 4 \
  --gradient_accumulation_steps 4 \
  --learning_rate 2e-4 \
  --lora_r 64 \
  --lora_alpha 128 \
  --max_seq_length 2048 \
  --bf16 \
  --logging_steps 10 \
  --eval_steps 100 \
  --save_steps 200
