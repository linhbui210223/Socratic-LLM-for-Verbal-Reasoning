#!/usr/bin/env python3
"""Create filtered training sets for ablation studies."""

import json
import os
import shutil

TRAIN_IN = "training/data/train_dialogue.jsonl"
VALID_IN = "training/data/valid_dialogue.jsonl"
BASE_OUT = "training/data/ablations"


def get_type(record):
    """Extract augmentation type from record id."""
    id_ = record["id"]
    if id_.startswith("single_"):
        # single_incorrect#... -> incorrect
        return id_.split("#")[0].split("_", 1)[1]
    return "multi_turn"


ABLATIONS = {
    "no_dia_s": lambda t: t == "multi_turn",
    "no_incorrect": lambda t: t != "incorrect",
    "no_correct": lambda t: t != "correct",
    "no_irrelevant": lambda t: t != "irrelevant",
    "no_question": lambda t: t != "question",
}

# Load all records
records = [json.loads(l) for l in open(TRAIN_IN)]
print(f"Total train records: {len(records)}")

# Create ablation sets
for run_name, keep_fn in ABLATIONS.items():
    out_dir = f"{BASE_OUT}/{run_name}"
    os.makedirs(out_dir, exist_ok=True)

    filtered = [r for r in records if keep_fn(get_type(r))]

    # Write filtered training data
    out_path = f"{out_dir}/train_dialogue.jsonl"
    with open(out_path, "w") as f:
        for r in filtered:
            f.write(json.dumps(r) + "\n")

    # Copy validation data
    shutil.copy(VALID_IN, f"{out_dir}/valid_dialogue.jsonl")

    print(f"{run_name:15}: {len(records):>5} → {len(filtered):>5} records")
