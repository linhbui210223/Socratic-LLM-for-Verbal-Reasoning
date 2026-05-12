#!/bin/bash
set -e

echo "=== Ablation Study Pipeline ==="
echo "Start time: $(date)"

# Step 1: Create filtered training sets
echo ""
echo "=== Step 1: Creating filtered training sets ==="
python training/create_ablation_data.py

# Step 2: Train 5 ablations (sequential)
echo ""
echo "=== Step 2: Training 5 ablation adapters ==="

RUNS=("no_dia_s" "no_incorrect" "no_correct" "no_irrelevant" "no_question")
FAILED_RUNS=()

for RUN in "${RUNS[@]}"; do
    echo ""
    echo "--- Training: $RUN ---"
    echo "Start: $(date)"

    if python training/train.py \
        --train_file training/data/ablations/$RUN/train_dialogue.jsonl \
        --validation_file training/data/ablations/$RUN/valid_dialogue.jsonl \
        --output_dir training/checkpoints/ablations/$RUN \
        --lora_r 64 \
        --lora_alpha 128 \
        --lora_dropout 0.05 \
        --learning_rate 2e-4 \
        --num_train_epochs 3 \
        --max_seq_length 2048 \
        --per_device_train_batch_size 4 \
        --gradient_accumulation_steps 4 \
        --bf16; then
        echo "✓ Training succeeded"
        echo "End: $(date)"
    else
        echo "✗ Training failed for $RUN"
        FAILED_RUNS+=("$RUN")
        echo "End: $(date)"
    fi
done

# Step 3: Evaluate 5 ablations (sequential)
echo ""
echo "=== Step 3: Evaluating 5 ablation adapters ==="

for RUN in "${RUNS[@]}"; do
    # Skip if training failed
    if [[ " ${FAILED_RUNS[@]} " =~ " ${RUN} " ]]; then
        echo ""
        echo "--- Skipping eval for $RUN (training failed) ---"
        continue
    fi

    echo ""
    echo "--- Evaluating: $RUN ---"
    echo "Start: $(date)"

    # Create output dir and copy base generations
    mkdir -p training/eval_results/ablations/$RUN
    cp training/eval_results/generations.jsonl \
        training/eval_results/ablations/$RUN/base_generations.jsonl

    if python training/evaluate.py \
        --adapter_path training/checkpoints/ablations/$RUN \
        --output_dir training/eval_results/ablations/$RUN \
        --test_file training/data/test_dialogue.jsonl \
        --skip_base \
        --max_overall_samples 0 \
        --judge_model gemini-2.5-flash \
        --ser_runs 3 \
        --seed 42 \
        --bf16; then
        echo "✓ Evaluation succeeded"
        echo "End: $(date)"
    else
        echo "✗ Evaluation failed for $RUN"
        FAILED_RUNS+=("$RUN-eval")
        echo "End: $(date)"
    fi
done

# Step 4: Compile results
echo ""
echo "=== Step 4: Compiling ablation summary ==="
python training/compile_ablation_summary.py

# Summary
echo ""
echo "=== Pipeline Complete ==="
echo "End time: $(date)"

if [ ${#FAILED_RUNS[@]} -eq 0 ]; then
    echo "✓ All runs succeeded!"
else
    echo "✗ Failed runs: ${FAILED_RUNS[@]}"
    exit 1
fi
