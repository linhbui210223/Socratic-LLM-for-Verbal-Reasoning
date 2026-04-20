#!/usr/bin/env python3
"""
Data preprocessing for SAT Socratic dialogue finetuning.

Adapted from SocraticLM/codes/data_preprocess.py — replaces math-domain
flattening with SAT Verbal MCQ context and adds question-level splitting
to prevent data leakage.

Usage:
    python training/prepare_data.py \
        --multi_turn_path data/training_data/000_synthesized_dialogues.fixed.pass2.1_938.v2.json \
        --single_turn_path data/training_data/SocraTeach_single.json \
        --split_fold training/data
"""

import json
import os
import random
import re
from argparse import ArgumentParser
from collections import defaultdict

import tqdm


# ---------------------------------------------------------------------------
# System prompt template — replaces SocraticLM's math-oriented prompt0
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a Socratic SAT Verbal Reasoning tutor. "
    "Guide the student to the correct answer through probing questions. "
    "Never reveal the answer directly.\n"
)


def get_args():
    parser = ArgumentParser(description="Preprocess SAT Socratic dialogues for finetuning")
    parser.add_argument(
        "--multi_turn_path",
        type=str,
        default="data/training_data/000_synthesized_dialogues.fixed.pass2.1_938.v2.json",
        help="Path to multi-turn dialogue JSON",
    )
    parser.add_argument(
        "--single_turn_path",
        type=str,
        default="data/training_data/SocraTeach_single.json",
        help="Path to single-turn augmented JSON",
    )
    parser.add_argument(
        "--split_fold",
        type=str,
        default="training/data",
        help="Folder path to save train/valid/test JSONL",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--train_ratio", type=float, default=0.8, help="Train split ratio"
    )
    parser.add_argument(
        "--val_ratio", type=float, default=0.1, help="Validation split ratio"
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Build per-question context (replaces SocraticLM's prompt0 + ques + ans + ana)
# ---------------------------------------------------------------------------


def build_question_context(question_entry: dict) -> str:
    """Build the system-level context string for an SAT question.

    Corresponds to SocraticLM's:
        promptd = prompt0 + ques + " [Answer] " + ans + " [Analysis] " + ana
    but adapted for SAT Verbal with passage, question, options, answer.
    """
    passage = str(question_entry.get("passage", "")).strip()
    question = str(question_entry.get("question", "")).strip()
    correct_answer = str(question_entry.get("correct_answer", "")).strip()

    options = question_entry.get("answer_options") or []
    options_lines = []
    for idx, opt in enumerate(options):
        if not isinstance(opt, dict) or idx >= 4:
            continue
        label = "ABCD"[idx]
        text = str(opt.get("content", "")).strip()
        options_lines.append(f"({label}) {text}")
    options_text = "\n".join(options_lines) if options_lines else "(options unavailable)"

    return (
        f"{SYSTEM_PROMPT}\n"
        f"[Passage]\n{passage}\n\n"
        f"[Question]\n{question}\n\n"
        f"[Options]\n{options_text}\n\n"
        f"[Correct Answer]\n{correct_answer}"
    )


# ---------------------------------------------------------------------------
# Flatten multi-turn dialogues — same logic as SocraticLM data_preprocess.py
# ---------------------------------------------------------------------------


def flatten_multi_turn(dialog_data: dict) -> dict:
    """Flatten multi-turn dialogues into per-turn {prompt, response, history} samples.

    This mirrors SocraticLM/codes/data_preprocess.py lines 19-41:
        dia_data = [[promptd]]
        for each turn:
            dia_data[-1].append(con['system'])
            sample = {prompt: dia_data[-1][0], response: dia_data[-1][1], history: dia_data[:-1]}
            if 'user' in con:
                dia_data = dia_data + [[con['user']]]
    """
    all_data = {}

    for qid, question_entry in (dialog_data.get("dialogues") or {}).items():
        question_context = build_question_context(question_entry)

        for dia_id, dialogue in (question_entry.get("dialogues") or {}).items():
            if not isinstance(dialogue, list) or not dialogue:
                continue
            # Skip dialogues without proper END marker (same as original)
            if "END" not in dialogue[-1]:
                continue

            # dia_data tracks [[prompt, response], ...] pairs built up turn-by-turn
            dia_data = [[question_context]]

            for con_id, con in enumerate(dialogue):
                # Append teacher response to current entry
                dia_data[-1].append(con["system"])

                # Create the per-turn training sample
                sample_id = f"{dia_id}_{con_id}"
                all_data[sample_id] = {
                    "prompt": dia_data[-1][0],
                    "response": dia_data[-1][1],
                    "history": list(dia_data[:-1]),  # copy
                }

                # If there's a student response, start a new entry
                if "user" in con:
                    dia_data = dia_data + [[con["user"]]]

    return all_data


# ---------------------------------------------------------------------------
# Load & merge single-turn augmented data
# ---------------------------------------------------------------------------


def load_single_turn(path: str, dialog_data: dict) -> dict:
    """Load single-turn augmented data and format to match per-turn schema.

    The single-turn data already has {prompt, response, history} format.
    We just need to prepend the question context to the first history entry
    so the model has the SAT question context.
    """
    with open(path, "r", encoding="utf-8") as f:
        single_data = json.load(f)

    all_data = {}
    dialogues = dialog_data.get("dialogues") or {}

    for key, item in single_data.items():
        # Extract question ID from key like "incorrect#SAT_train_462_3@0"
        # variant_id is "SAT_train_462_3", question_id is "SAT_train_462"
        match = re.search(r"#(.+)@", key)
        if not match:
            continue
        variant_id = match.group(1)
        # Extract question ID: "SAT_train_462_3" -> "SAT_train_462"
        parts = variant_id.rsplit("_", 1)
        qid = parts[0] if len(parts) > 1 else variant_id

        # Look up question context
        question_entry = dialogues.get(qid)
        if question_entry is None:
            continue

        question_context = build_question_context(question_entry)

        # Convert history from [[teacher_i, student_i], ...] into
        # [[prompt_i, teacher_i], ...] where prompt_i is either:
        #   - question context for the first teacher turn, or
        #   - student_{i-1} for subsequent teacher turns.
        history = item.get("history") or []
        final_history = []

        if history and isinstance(history[0], list) and history[0]:
            first_teacher = str(history[0][0])
            final_history.append([question_context, first_teacher])

        for i in range(len(history) - 1):
            current_pair = history[i] if isinstance(history[i], list) else []
            next_pair = history[i + 1] if isinstance(history[i + 1], list) else []

            student_turn = str(current_pair[1]).strip() if len(current_pair) > 1 else ""
            next_teacher = str(next_pair[0]).strip() if len(next_pair) > 0 else ""

            if student_turn and next_teacher:
                final_history.append([student_turn, next_teacher])

        all_data[f"single_{key}"] = {
            "prompt": item["prompt"],
            "response": item["response"],
            "history": final_history,
        }

    return all_data


# ---------------------------------------------------------------------------
# Question-level splitting (fixes original's random turn-level split)
# ---------------------------------------------------------------------------


def extract_question_id(sample_id: str) -> str:
    """Extract the question-level ID from a sample ID.

    Multi-turn: "SAT_train_0_0_2" -> "SAT_train_0"
    Single-turn: "single_incorrect#SAT_train_462_3@0" -> "SAT_train_462"
    """
    if sample_id.startswith("single_"):
        match = re.search(r"#(.+)@", sample_id)
        if match:
            variant_id = match.group(1)
            parts = variant_id.rsplit("_", 1)
            return parts[0] if len(parts) > 1 else variant_id
        return sample_id

    # Multi-turn: "SAT_train_0_0_2" -> parts are [SAT, train, 0, 0, 2]
    # Question ID = first 3 parts: "SAT_train_0"
    parts = sample_id.split("_")
    if len(parts) >= 3:
        return "_".join(parts[:3])
    return sample_id


def split_by_question(
    all_data: dict,
    question_to_skill: dict[str, str],
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> tuple:
    """Split data at the question level to prevent data leakage.

    The original SocraticLM does random turn-level splitting (data_preprocess.py:43-57),
    which allows turns from the same dialogue to appear in both train and test.
    We fix this by ensuring all samples from the same question are in the same split.
    """
    # Group sample IDs by question
    question_to_samples = defaultdict(list)
    for sample_id in all_data:
        qid = extract_question_id(sample_id)
        question_to_samples[qid].append(sample_id)

    # Stratify by skill_desc where available; fallback bucket is "unknown".
    skill_buckets = defaultdict(list)
    for qid in question_to_samples:
        skill = str(question_to_skill.get(qid, "unknown") or "unknown")
        skill_buckets[skill].append(qid)

    rng = random.Random(seed)
    train_qids, val_qids, test_qids = set(), set(), set()

    for qids in skill_buckets.values():
        qids = list(qids)
        rng.shuffle(qids)

        n = len(qids)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)

        train_qids.update(qids[:n_train])
        val_qids.update(qids[n_train : n_train + n_val])
        test_qids.update(qids[n_train + n_val :])

    train_data = {}
    val_data = {}
    test_data = {}

    for qid, sample_ids in question_to_samples.items():
        for sid in sample_ids:
            sample = all_data[sid]
            if qid in train_qids:
                train_data[sid] = sample
            elif qid in val_qids:
                val_data[sid] = sample
            else:
                test_data[sid] = sample

    return train_data, val_data, test_data, train_qids, val_qids, test_qids


# ---------------------------------------------------------------------------
# Write JSONL — same pattern as original (data_preprocess.py:63-72)
# ---------------------------------------------------------------------------


def write_jsonl(data: dict, path: str):
    items = [{"id": key, **val} for key, val in data.items()]
    with open(path, "w", encoding="utf-8") as f:
        for item in tqdm.tqdm(items, desc=f"Writing {os.path.basename(path)}", ncols=100):
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def print_stats(name: str, data: dict, qids: set):
    """Print split statistics for verification."""
    n_multi = sum(1 for k in data if not k.startswith("single_"))
    n_single = sum(1 for k in data if k.startswith("single_"))
    print(f"  {name}: {len(data)} samples ({n_multi} multi-turn, {n_single} single-turn) from {len(qids)} questions")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    args = get_args()
    os.makedirs(args.split_fold, exist_ok=True)

    # 1. Load and flatten multi-turn dialogues
    print(f"Loading multi-turn dialogues from {args.multi_turn_path}...")
    with open(args.multi_turn_path, "r", encoding="utf-8") as f:
        dialog_data = json.load(f)

    all_data = flatten_multi_turn(dialog_data)
    print(f"  Flattened to {len(all_data)} per-turn samples")

    # 2. Load and merge single-turn augmented data
    if args.single_turn_path and os.path.exists(args.single_turn_path):
        print(f"Loading single-turn data from {args.single_turn_path}...")
        single_data = load_single_turn(args.single_turn_path, dialog_data)
        print(f"  Loaded {len(single_data)} single-turn samples")
        all_data.update(single_data)
    else:
        print("No single-turn data provided, using multi-turn only.")

    print(f"Total samples: {len(all_data)}")

    # 3. Build question -> skill mapping for stratified splitting
    question_to_skill = {}
    for qid, qentry in (dialog_data.get("dialogues") or {}).items():
        question_to_skill[qid] = str(qentry.get("skill_desc", "unknown") or "unknown")

    # 4. Question-level split
    print(f"\nSplitting at question level ({args.train_ratio}/{args.val_ratio}/{1 - args.train_ratio - args.val_ratio})...")
    train_data, val_data, test_data, train_q, val_q, test_q = split_by_question(
        all_data, question_to_skill, args.train_ratio, args.val_ratio, args.seed
    )

    print_stats("Train", train_data, train_q)
    print_stats("Valid", val_data, val_q)
    print_stats("Test", test_data, test_q)

    # Verify no question leakage
    assert not (train_q & val_q), "Question leak between train and val!"
    assert not (train_q & test_q), "Question leak between train and test!"
    assert not (val_q & test_q), "Question leak between val and test!"
    print("\n  No question leakage detected.")

    # 5. Write JSONL files
    print()
    train_path = os.path.join(args.split_fold, "train_dialogue.jsonl")
    val_path = os.path.join(args.split_fold, "valid_dialogue.jsonl")
    test_path = os.path.join(args.split_fold, "test_dialogue.jsonl")

    write_jsonl(train_data, train_path)
    write_jsonl(val_data, val_path)
    write_jsonl(test_data, test_path)

    # 6. Print sample for verification
    print("\n--- Sample (first train entry) ---")
    first_key = next(iter(train_data))
    sample = train_data[first_key]
    print(f"ID: {first_key}")
    print(f"Prompt: {sample['prompt'][:150]}...")
    print(f"Response: {sample['response'][:150]}...")
    print(f"History length: {len(sample['history'])} turns")
    print("---")


if __name__ == "__main__":
    main()
