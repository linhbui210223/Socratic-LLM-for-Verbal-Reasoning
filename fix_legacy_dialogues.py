#!/usr/bin/env python3
"""
Pipeline to repair legacy dialogue endings with pass2-safe behavior.

Rules for closing mode:
- Validate the answer
- Briefly explain why the logic is correct  
- Give a short wrap-up
- Append [END]
- NO question marks
- NO new steps or reopening discussion
"""

import json
import re
import time
import argparse
from pathlib import Path
from dotenv import load_dotenv
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

load_dotenv(Path('.env'))

from src.agents import invoke_with_retry, get_llm_for_node


CHOICE_LETTERS = ["A", "B", "C", "D"]
CHOICE_LABEL_PATTERNS = [
    re.compile(r"\bchoice\s*([ABCD])\b", re.IGNORECASE),
    re.compile(r"\banswer\s*(?:is|=|:|must\s+be)?\s*(?:choice\s*|option\s*)?([ABCD])\b", re.IGNORECASE),
    re.compile(r"\b([ABCD])\s*(?:is|=|:)?\s*(?:the\s+)?(?:correct\s+|final\s+)?answer\b", re.IGNORECASE),
    re.compile(r"\b([ABCD])\s*(?:is|=|:)?\s*(?:the\s+)?(?:correct\s+|final\s+)?choice\b", re.IGNORECASE),
    re.compile(
        r"\b(?:pick|picked|choose|chose|select|selected|final\s+answer\s+is)\s*(?:choice\s*)?([ABCD])\b",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:option)\s*([ABCD])\b", re.IGNORECASE),
]


def _save_json(path: Path, data: dict) -> None:
    """Write JSON payload to disk with stable formatting."""
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _parse_args() -> argparse.Namespace:
    """CLI arguments for safe input/output control."""
    parser = argparse.ArgumentParser(
        description=(
            "Pass2 legacy closing repair: fixes structural final-turn issues and "
            "enforces immediate close after first correct trigger."
        )
    )
    parser.add_argument(
        "--input",
        default="synthesized_dialogues.fixed.json",
        help="Input dialogues JSON file (default: synthesized_dialogues.fixed.json)",
    )
    parser.add_argument(
        "--output",
        default="synthesized_dialogues.fixed.pass2.json",
        help=(
            "Output JSON file when not using --inplace "
            "(default: synthesized_dialogues.fixed.pass2.json)"
        ),
    )
    parser.add_argument(
        "--inplace",
        action="store_true",
        help="Overwrite the input file directly.",
    )
    parser.add_argument(
        "--start-id",
        type=int,
        default=268,
        help="Start SAT_train index, inclusive (default: 268)",
    )
    parser.add_argument(
        "--end-id",
        type=int,
        default=788,
        help="End SAT_train index, inclusive (default: 788)",
    )
    parser.add_argument(
        "--report",
        default="legacy_end_audit_report_pass2_268_788.txt",
        help="Path for pass2 audit + skip report.",
    )
    parser.add_argument(
        "--variant-allowlist-file",
        default="",
        help="Optional file with variant ids (one per line) to process/audit only that subset.",
    )
    return parser.parse_args()


def _coerce_model_content_to_text(content):
    """Coerce model response content to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for block in content:
            if isinstance(block, dict) and "text" in block:
                texts.append(block["text"])
            elif isinstance(block, str):
                texts.append(block)
        return "".join(texts)
    return str(content)


def extract_choice_label(text: str) -> Optional[str]:
    """Extract the first answer choice (A, B, C, D) from text."""
    labels = extract_choice_labels(text)
    return labels[0] if labels else None


def extract_choice_labels(text: str) -> List[str]:
    """Extract all answer-choice mentions in textual order."""
    source = text or ""
    matches: List[Tuple[int, str]] = []

    for pattern in CHOICE_LABEL_PATTERNS:
        for match in pattern.finditer(source):
            matches.append((match.start(1), match.group(1).upper()))

    matches.sort(key=lambda x: x[0])
    return [label for _, label in matches]


def _turn_commits_to_correct_choice(user_text: str, correct_label: str, labels: List[str]) -> bool:
    """Heuristic to ensure a turn commits to the correct answer, not just mentions options."""
    if correct_label not in labels:
        return False

    explicit_patterns = [
        rf"\b(?:correct\s+answer|final\s+answer|answer)\s*(?:is|=|:|must\s+be)?\s*(?:choice\s*|option\s*)?{correct_label}\b",
        rf"\b(?:must\s+be|therefore|so)\s*(?:the\s+)?(?:correct\s+answer\s+is\s+)?(?:choice\s*|option\s*)?{correct_label}\b",
        rf"\b(?:choose|chose|pick|picked|select|selected|go\s+with)\s*(?:choice\s*|option\s*)?{correct_label}\b",
    ]
    for pattern in explicit_patterns:
        if re.search(pattern, user_text, re.IGNORECASE):
            return True

    # Pragmatic fallback: if the final mentioned label is correct, treat it as commitment.
    return bool(labels) and labels[-1] == correct_label


def extract_correct_label(question_data: dict) -> Optional[str]:
    """Extract correct answer choice label from question payload."""
    correct_answer = question_data.get("correct_answer", "")

    patterns = [
        re.compile(r"\bchoice\s*([ABCD])\b", re.IGNORECASE),
        re.compile(r"\banswer\s*(?:is|=|:)?\s*([ABCD])\b", re.IGNORECASE),
    ]
    for pat in patterns:
        m = pat.search(correct_answer)
        if m:
            return m.group(1).upper()

    answer_options = question_data.get("answer_options") or []
    for idx, option in enumerate(answer_options):
        if isinstance(option, dict) and option.get("is_correct") is True and idx < len(CHOICE_LETTERS):
            return CHOICE_LETTERS[idx]

    m_text = re.search(r"correct answer is\s*:\s*([^\n\r]+)", correct_answer, re.IGNORECASE)
    if not m_text:
        return None

    target = _normalize_text(m_text.group(1))
    if not target:
        return None

    for idx, option in enumerate(answer_options):
        if not isinstance(option, dict) or idx >= len(CHOICE_LETTERS):
            continue
        content = _normalize_text(str(option.get("content", "")))
        if content and (target == content or target in content or content in target):
            return CHOICE_LETTERS[idx]
    return None


def _is_teacher_only_turn(turn: dict) -> bool:
    return "user" not in turn and "user_type" not in turn


def _is_end_true(turn: dict) -> bool:
    return str(turn.get("END", "")).lower() == "true"


def _find_first_close_trigger_index(dialogue: list, correct_label: str) -> Optional[int]:
    """
    Preferred trigger: user_type (6) with explicit correct choice.
    Fallback trigger: explicit correct choice with noisy/missing user_type.
    """
    fallback_indices: List[int] = []

    for idx, turn in enumerate(dialogue):
        user_text = turn.get("user", "")
        if not user_text:
            continue

        labels = extract_choice_labels(user_text)
        if correct_label not in labels:
            continue

        if not _turn_commits_to_correct_choice(user_text, correct_label, labels):
            continue

        if str(turn.get("user_type", "")) == "(6)":
            return idx
        fallback_indices.append(idx)

    return fallback_indices[0] if fallback_indices else None


def _analyze_final_turn(dialogue: list) -> Dict[str, bool]:
    if not dialogue:
        return {
            "empty_dialogue": True,
            "missing_end_true": True,
            "last_turn_not_teacher_only": True,
            "missing_system_text": True,
            "question_mark_in_final_system": False,
            "missing_end_token_in_system_text": True,
        }

    last = dialogue[-1]
    system_text = last.get("system", "") if isinstance(last.get("system", ""), str) else ""
    return {
        "empty_dialogue": False,
        "missing_end_true": not _is_end_true(last),
        "last_turn_not_teacher_only": not _is_teacher_only_turn(last),
        "missing_system_text": not bool(system_text.strip()),
        "question_mark_in_final_system": "?" in system_text,
        "missing_end_token_in_system_text": "[END]" not in system_text,
    }


def analyze_dialogue(dialogue: list, question_data: dict) -> Dict[str, Any]:
    """Analyze whether this variant should be fixed in pass2."""
    final_issues = _analyze_final_turn(dialogue)
    structural_issue = any(
        final_issues[k]
        for k in [
            "missing_end_true",
            "last_turn_not_teacher_only",
            "missing_system_text",
            "question_mark_in_final_system",
        ]
    )

    correct_label = extract_correct_label(question_data)
    if not correct_label:
        return {
            "correct_label": None,
            "trigger_idx": None,
            "has_close_trigger": False,
            "drag_on_after_correct": False,
            "structural_issue": structural_issue,
            "targeted_issue": structural_issue,
            "should_fix": False,
            "skip_reason": "no_correct_label",
            "final_issues": final_issues,
        }

    trigger_idx = _find_first_close_trigger_index(dialogue, correct_label)
    has_close_trigger = trigger_idx is not None

    # Additional pass2 rule: once correct trigger appears, close immediately next turn.
    drag_on_after_correct = False
    if has_close_trigger:
        drag_on_after_correct = trigger_idx < (len(dialogue) - 2)

    targeted_issue = structural_issue or drag_on_after_correct
    should_fix = targeted_issue and has_close_trigger
    skip_reason = None
    if targeted_issue and not has_close_trigger:
        skip_reason = "no_close_trigger_evidence"

    return {
        "correct_label": correct_label,
        "trigger_idx": trigger_idx,
        "has_close_trigger": has_close_trigger,
        "drag_on_after_correct": drag_on_after_correct,
        "structural_issue": structural_issue,
        "targeted_issue": targeted_issue,
        "should_fix": should_fix,
        "skip_reason": skip_reason,
        "final_issues": final_issues,
    }


def dialogue_needs_closing_fix(dialogue: list, question_data: dict) -> bool:
    """
    Check if dialogue violates closing-mode rules.
    
    Returns True if:
    - Last student turn is (6) with explicit choice
    - Last teacher turn violates closing rules (has ?, asks new question, etc.)
    """
    if not dialogue or len(dialogue) < 2:
        return False
    
    # Find last student and teacher turns
    student_turns = [t for t in dialogue if t.get("user_type")]
    teacher_turns = [t for t in dialogue if not t.get("user_type")]
    
    if not student_turns or not teacher_turns:
        return False
    
    last_student = student_turns[-1]
    last_teacher = teacher_turns[-1]
    
    # Check if last student is (6) with explicit choice
    if last_student.get("user_type") != "(6)":
        return False
    
    student_text = last_student.get("user", "")
    choice_label = extract_choice_label(student_text)
    
    if not choice_label:
        return False
    
    # Check if it's the correct choice
    correct_label = extract_correct_label(question_data.get("correct_answer", ""))
    if choice_label != correct_label:
        return False
    
    # Check if last teacher violates closing rules
    teacher_text = last_teacher.get("system", "")
    
    # Violation: contains question mark
    if "?" in teacher_text:
        return True
    
    # Violation: contains phrases like "Now, to put it all together", "let's solidify", "apply that same reasoning"
    # that suggest it's still in teaching mode
    teaching_phrases = [
        "let's put it all together",
        "finalize our answer",
        "solidify",
        "apply that same reasoning",
        "eliminate the other",
        "carefully",
        "do you see why",
    ]
    
    for phrase in teaching_phrases:
        if phrase.lower() in teacher_text.lower():
            return True
    
    return False


def generate_closing_response(
    llm,
    question_stem: str,
    passage: str,
    correct_answer: str,
    correct_label: str,
    last_student_text: str,
) -> str:
    """Generate proper closing-mode response via LLM."""

    closing_prompt = f"""
You are an expert SAT Verbal tutor.
The student has already explicitly stated the correct final answer.
The correct answer choice is {correct_label}.

Write the FINAL teacher turn now.

Hard requirements:
- Validate the student's answer.
- Briefly explain why the answer is correct based on passage logic.
- Give a short wrap-up sentence.
- Do not ask any question.
- Keep it concise (2-4 short sentences).
- Append exactly [END] at the very end.

Question:
{question_stem}

Passage:
{passage}

Correct answer (reference only):
{correct_answer}

Latest student turn:
{last_student_text}
"""

    response = invoke_with_retry(llm, closing_prompt, call_label="fix_teacher")
    teacher_response = _coerce_model_content_to_text(response.content)
    return _finalize_close_text(teacher_response, correct_label)


def _finalize_close_text(raw_text: str, correct_label: str) -> str:
    """Normalize model output into a candidate close text."""
    cleaned = " ".join((raw_text or "").split())
    cleaned = cleaned.replace("?", ".")
    cleaned = re.sub(r"\s*\[END\]\s*", "", cleaned).strip()
    if not cleaned:
        return ""
    return cleaned + " [END]"


def _is_valid_final_close(text: str, correct_label: str) -> bool:
    """Hard validity checks for final teacher close before insertion."""
    if not isinstance(text, str) or not text.strip():
        return False

    if "?" in text:
        return False
    if "[END]" not in text:
        return False

    base = text.replace("[END]", "").strip()
    if not base:
        return False

    # Keep close concise and sentence-like.
    sentence_like = len(re.findall(r"[.!]", base)) >= 2
    if not sentence_like:
        return False

    # Ensure explicit validation of the student's answer.
    ack_markers = ["that's correct", "correct", "exactly right", "well done", "nice work"]
    lowered = base.lower()
    has_ack = any(marker in lowered for marker in ack_markers)
    has_choice = f"choice {correct_label.lower()}" in lowered or f"{correct_label.lower()}." in lowered
    if not (has_ack or has_choice):
        return False

    return True


def _build_fallback_close(correct_label: str) -> str:
    return (
        f"That's correct. Choice {correct_label} best fits the passage logic and avoids "
        "the weaker options. Nice work completing the reasoning clearly. [END]"
    )


def fix_dialogue(
    dialogue: list,
    question_data: dict,
    llm,
    analysis: Dict[str, Any],
) -> list:
    """Fix one variant by closing immediately after first valid correct trigger."""
    trigger_idx = analysis["trigger_idx"]
    correct_label = analysis["correct_label"]

    if trigger_idx is None or correct_label is None:
        return dialogue

    last_student_turn = dialogue[trigger_idx]
    last_student_text = last_student_turn.get("user", "")

    new_closing = ""
    for _ in range(2):
        try:
            candidate = generate_closing_response(
                llm,
                question_stem=question_data.get("question", ""),
                passage=question_data.get("passage", ""),
                correct_answer=question_data.get("correct_answer", ""),
                correct_label=correct_label,
                last_student_text=last_student_text,
            )
            if _is_valid_final_close(candidate, correct_label):
                new_closing = candidate
                break
        except Exception:
            pass

    if not new_closing:
        fallback = _build_fallback_close(correct_label)
        if _is_valid_final_close(fallback, correct_label):
            new_closing = fallback
        else:
            # Absolute safety net for insertion validity.
            new_closing = f"That's correct. Choice {correct_label} is right. Good work wrapping this up. [END]"

    # Enforce final-turn shape: only teacher system + END True metadata.
    repaired = list(dialogue[: trigger_idx + 1])
    repaired.append({"END": "True", "system": new_closing})
    return repaired


def _collect_scope_audit(
    dialogues_obj: dict,
    start_id: int,
    end_id: int,
    variant_allowlist: Optional[set] = None,
) -> Dict[str, Any]:
    stats = defaultdict(int)
    by_issue = defaultdict(list)

    for q_num in range(start_id, end_id + 1):
        qid = f"SAT_train_{q_num}"
        question_entry = dialogues_obj.get(qid)
        if question_entry is None:
            stats["missing_question_ids"] += 1
            by_issue["missing_question_ids"].append(qid)
            continue

        for variant_id, dialogue in (question_entry.get("dialogues") or {}).items():
            if variant_allowlist is not None and variant_id not in variant_allowlist:
                continue

            stats["variants_checked"] += 1
            analysis = analyze_dialogue(dialogue, question_entry)
            final_issues = analysis["final_issues"]

            for key, val in final_issues.items():
                if val:
                    stats[key] += 1
                    by_issue[key].append(variant_id)

            if analysis["drag_on_after_correct"]:
                stats["drag_on_after_correct"] += 1
                by_issue["drag_on_after_correct"].append(variant_id)

    return {"stats": dict(stats), "by_issue": dict(by_issue)}


def _write_report(
    report_path: Path,
    args: argparse.Namespace,
    before_audit: Dict[str, Any],
    after_audit: Dict[str, Any],
    fixed_variants: List[str],
    skipped: Dict[str, List[str]],
) -> None:
    with open(report_path, "w") as f:
        f.write(f"RANGE=SAT_train_{args.start_id}..SAT_train_{args.end_id}\n")
        f.write(f"INPUT={args.input}\n")
        f.write(f"OUTPUT={(args.input if args.inplace else args.output)}\n")
        if args.variant_allowlist_file:
            f.write(f"VARIANT_ALLOWLIST={args.variant_allowlist_file}\n")

        f.write("\n[before]\n")
        for key in sorted(before_audit["stats"].keys()):
            f.write(f"{key}={before_audit['stats'][key]}\n")

        f.write("\n[after]\n")
        for key in sorted(after_audit["stats"].keys()):
            f.write(f"{key}={after_audit['stats'][key]}\n")

        f.write(f"\n[fixed_variants] count={len(fixed_variants)}\n")
        for vid in fixed_variants:
            f.write(f"{vid}\n")

        for reason, vids in sorted(skipped.items()):
            f.write(f"\n[skipped:{reason}] count={len(vids)}\n")
            for vid in vids:
                f.write(f"{vid}\n")


def main():
    """Main pipeline to execute pass2 repair and report."""
    args = _parse_args()

    llm = get_llm_for_node("teacher")
    input_path = Path(args.input)
    output_path = input_path if args.inplace else Path(args.output)
    checkpoint_path = Path(
        ".fix_checkpoint.json"
        if args.inplace
        else f".fix_checkpoint.{output_path.stem}.json"
    )

    if not input_path.exists():
        print(f"Input file not found: {input_path}")
        return

    variant_allowlist: Optional[set] = None
    if args.variant_allowlist_file:
        allowlist_path = Path(args.variant_allowlist_file)
        if not allowlist_path.exists():
            print(f"Variant allowlist file not found: {allowlist_path}")
            return
        with open(allowlist_path, "r") as f:
            variant_allowlist = {
                line.strip()
                for line in f
                if line.strip() and not line.strip().startswith("#")
            }
        print(f"Loaded variant allowlist with {len(variant_allowlist)} variants")

    # Load checkpoint if exists
    checkpoint = {}
    load_path = input_path
    if checkpoint_path.exists():
        try:
            with open(checkpoint_path, "r") as f:
                checkpoint = json.load(f)
            print(f"Resuming from checkpoint: {checkpoint.get('last_fixed')} fixed so far")
            # Resume from partial output when available.
            if output_path.exists():
                load_path = output_path
        except Exception:
            checkpoint = {}

    # Load JSON
    print(f"Loading dialogues from: {load_path}")
    with open(load_path, "r") as f:
        data = json.load(f)

    dialogues_obj = data.get("dialogues", {})
    print(f"Loaded {len(dialogues_obj)} question entries")

    before_audit = _collect_scope_audit(
        dialogues_obj,
        args.start_id,
        args.end_id,
        variant_allowlist=variant_allowlist,
    )

    # Track progress
    total_dialogues_checked = checkpoint.get("total_checked", 0)
    total_dialogues_fixed = checkpoint.get("total_fixed", 0)
    questions_fixed = set(checkpoint.get("questions_fixed", []))
    fixed_variants: List[str] = checkpoint.get("fixed_variants", [])
    skipped: Dict[str, List[str]] = {
        k: list(v)
        for k, v in (checkpoint.get("skipped", {}) or {}).items()
    }

    # Process configured question id range (inclusive)
    for q_id_num in range(args.start_id, args.end_id + 1):
        q_id = f"SAT_train_{q_id_num}"

        if q_id not in dialogues_obj:
            continue

        question_entry = dialogues_obj[q_id]
        dialogues_variants = question_entry.get("dialogues", {})

        # Check each variant
        for variant_id, dialogue in dialogues_variants.items():
            if variant_allowlist is not None and variant_id not in variant_allowlist:
                continue

            total_dialogues_checked += 1

            analysis = analyze_dialogue(dialogue, question_entry)

            if not analysis["targeted_issue"]:
                continue

            if not analysis["should_fix"]:
                reason = analysis.get("skip_reason") or "unknown"
                skipped.setdefault(reason, []).append(variant_id)
                continue

            # Progress indicator
            if total_dialogues_fixed % 10 == 0:
                print(
                    f"[Progress] Checked: {total_dialogues_checked} | Fixed: {total_dialogues_fixed}"
                )

            try:
                fixed_dialogue = fix_dialogue(dialogue, question_entry, llm, analysis)
                dialogues_variants[variant_id] = fixed_dialogue

                total_dialogues_fixed += 1
                questions_fixed.add(q_id)
                fixed_variants.append(variant_id)

                # Checkpoint every 20 fixes
                if total_dialogues_fixed % 20 == 0:
                    checkpoint = {
                        "total_checked": total_dialogues_checked,
                        "total_fixed": total_dialogues_fixed,
                        "questions_fixed": list(questions_fixed),
                        "fixed_variants": fixed_variants,
                        "skipped": skipped,
                        "last_fixed": f"{q_id}/{variant_id}",
                    }
                    with open(checkpoint_path, "w") as f:
                        json.dump(checkpoint, f)
                    _save_json(output_path, data)
                    print(f"Checkpoint saved at {total_dialogues_fixed} fixes")

                # Small delay to avoid rate limiting
                time.sleep(0.3)

            except Exception as e:
                print(f"{q_id}/{variant_id} failed: {e}")

    # Save updated JSON
    print(f"Saving fixed dialogues to: {output_path}")
    _save_json(output_path, data)

    after_audit = _collect_scope_audit(
        dialogues_obj,
        args.start_id,
        args.end_id,
        variant_allowlist=variant_allowlist,
    )
    _write_report(
        Path(args.report),
        args,
        before_audit,
        after_audit,
        fixed_variants,
        skipped,
    )

    # Clean up checkpoint
    if checkpoint_path.exists():
        checkpoint_path.unlink()

    # Summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Total dialogues checked: {total_dialogues_checked}")
    print(f"Total dialogues fixed: {total_dialogues_fixed}")
    print(f"Unique questions fixed: {len(questions_fixed)}")
    print(f"Fixed variant count: {len(fixed_variants)}")
    print(f"Skipped count: {sum(len(v) for v in skipped.values())}")
    print(f"Output file: {output_path}")
    print(f"Report file: {args.report}")
    print("Pass2 pipeline complete")


if __name__ == "__main__":
    main()
