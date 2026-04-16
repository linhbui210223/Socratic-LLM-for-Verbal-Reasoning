"""Dialogue variant generation with retry logic."""
from .pipeline import run_dts_pipeline
from .export import build_dialogue_turns_for_export
from pipeline.utils.data_loader import extract_first_question_from_reasoning


def generate_variant_with_retries(
    example: dict,
    run_idx: int,
    max_variant_retries: int,
    dean_mode: str = "per_turn",
) -> tuple[int, str, list[dict], dict | None]:
    """Generate one dialogue variant with retries and return export-ready turns plus failure info."""
    initial_question = extract_first_question_from_reasoning(example["reasoning_step"])
    final_state = None
    exported_turns: list[dict] = []
    final_reason = "unknown"
    accepted = False

    for attempt in range(1, max_variant_retries + 1):
        if attempt > 1:
            print(
                f"🔁 Retrying variant {run_idx + 1} (attempt {attempt}/{max_variant_retries}) "
                f"after {final_reason}."
            )

        max_rounds = 12 + (attempt - 1) * 4
        final_state, final_reason = run_dts_pipeline(
            question_stem=example["question_stem"],
            passage=example["passage"],
            answer_options=example["answer_options"],
            correct_answer=example["correct_answer"],
            correct_answer_labels=example.get("correct_answer_labels", []),
            skill_desc=example.get("skill_desc", ""),
            reasoning_step=example["reasoning_step"],
            initial_question=initial_question,
            max_rounds=max_rounds,
            dean_mode=dean_mode,
        )

        exported_turns = build_dialogue_turns_for_export(final_state)
        paired_turns = [turn for turn in exported_turns if "user" in turn]

        # Quality gate:
        # - at least one teacher/student pair
        # - natural END OR recursion limit stop accepted by policy
        if paired_turns and (final_state.get("is_terminated", False) or final_reason == "recursion_limit"):
            accepted = True
            break

    if accepted:
        return run_idx, "ok", exported_turns, None

    failure_info = {
        "reason": final_reason,
        "attempts": max_variant_retries,
        "is_terminated": bool(final_state and final_state.get("is_terminated", False)),
        "paired_turn_count": len([turn for turn in exported_turns if "user" in turn]),
    }
    return run_idx, "failed", [], failure_info
