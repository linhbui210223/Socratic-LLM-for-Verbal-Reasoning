"""
Main execution script for the Dean-Teacher-Student (DTS) Socratic pipeline.
Demonstrates end-to-end synthesis of pedagogical dialogue for SAT Reading Comprehension.

Module structure:
  pipeline/utils/        - Text processing, file ops, data loading
  pipeline/dialogue/     - Pipeline execution, dialogue export, variant processing
  src/                   - Core agents (student, teacher, dean) and graph
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from dotenv import load_dotenv

# Import from modular pipeline
from pipeline.utils import load_sat_examples_from_json, extract_steps_from_reasoning
from pipeline.dialogue import generate_variant_with_retries


# Load environment variables
load_dotenv()

# Configuration
DATA_FILE = Path(__file__).parent / "data" / "filtered_questions_with_reasoning.json"
SAT_EXAMPLES = load_sat_examples_from_json(str(DATA_FILE), num_questions=1000)
CHECKPOINT_FILE = Path(__file__).parent / "synthesized_dialogues.json"
DIALOGUES_PER_QUESTION = 5
MAX_VARIANT_RETRIES = 3
MAX_PARALLEL_VARIANTS = 2
DEAN_MODE = os.getenv("DTS_DEAN_MODE", "review_only").strip().lower()




def main():
    """Main entry point."""
    print("\n" + "🌟 "*40)
    print("DEAN-TEACHER-STUDENT (DTS) SOCRATIC PIPELINE")
    print("SAT Verbal Reasoning Synthetic Data Generation")
    print("🌟 "*40 + "\n")
    print(f"Config: DTS_DEAN_MODE={DEAN_MODE}\n")

    # Check API key
    if not os.getenv("GOOGLE_API_KEY"):
        print("❌ ERROR: GOOGLE_API_KEY not set in .env file")
        print("Please add your Google API key to the .env file and try again.\n")
        return

    # Resume from checkpoint if available, otherwise start fresh.
    payload = {"dialogues": {}}
    if CHECKPOINT_FILE.exists():
        try:
            with open(CHECKPOINT_FILE, "r") as f:
                loaded_payload = json.load(f)
            if isinstance(loaded_payload, dict) and isinstance(loaded_payload.get("dialogues"), dict):
                payload = loaded_payload
            else:
                print(
                    f"⚠️ Checkpoint file {CHECKPOINT_FILE} has unexpected structure. Starting fresh."
                )
        except json.JSONDecodeError:
            print(f"⚠️ Checkpoint file {CHECKPOINT_FILE} is invalid JSON. Resetting and continuing.")

    for q_idx, example in enumerate(SAT_EXAMPLES):
        problem_id = f"SAT_train_{q_idx}"
        if problem_id in payload["dialogues"]:
            print(f"Skipping {problem_id} - already processed")
            continue

        steps = extract_steps_from_reasoning(example["reasoning_step"])

        dialogue_variants = {}
        failed_variants = {}
        print(
            f"\nLaunching {DIALOGUES_PER_QUESTION} variants with up to {MAX_PARALLEL_VARIANTS} parallel workers..."
        )

        with ThreadPoolExecutor(max_workers=min(MAX_PARALLEL_VARIANTS, DIALOGUES_PER_QUESTION)) as executor:
            futures = [
                executor.submit(
                    generate_variant_with_retries,
                    example,
                    run_idx,
                    MAX_VARIANT_RETRIES,
                    DEAN_MODE,
                )
                for run_idx in range(DIALOGUES_PER_QUESTION)
            ]

            for future in as_completed(futures):
                run_idx, status, exported_turns, failure_info = future.result()
                dialogue_id = f"{problem_id}_{run_idx}"

                if status == "ok":
                    dialogue_variants[dialogue_id] = exported_turns
                else:
                    failed_variants[dialogue_id] = failure_info or {}

        # Preserve deterministic ordering in the JSON output
        dialogue_variants = dict(sorted(dialogue_variants.items(), key=lambda item: item[0]))
        failed_variants = dict(sorted(failed_variants.items(), key=lambda item: item[0]))

        # Keep a single canonical field per concept in exported payload
        payload["dialogues"][problem_id] = {
            "question": example["question_stem"],
            "answer_options": example["answer_options"],
            "passage": example["passage"],
            "correct_answer": example["correct_answer"],
            "steps": steps,
            "dialogues": dialogue_variants,
            "failed_variants": failed_variants,
        }

        with open(CHECKPOINT_FILE, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"💾 Checkpoint saved for {problem_id}")

    print(f"\n{'✨'*40}")
    total_dialogues = len(SAT_EXAMPLES) * DIALOGUES_PER_QUESTION
    print(f"💾 Checkpoint file: {CHECKPOINT_FILE}")
    print(f"Generated: {len(SAT_EXAMPLES)} SAT items × {DIALOGUES_PER_QUESTION} variants = {total_dialogues} total dialogues")
    print(f"{'✨'*40}\n")


if __name__ == "__main__":
    main()
