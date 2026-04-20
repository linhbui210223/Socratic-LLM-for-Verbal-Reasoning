#!/usr/bin/env python3
"""
Build SocraTeach single-turn augmentation data from multi-turn SAT dialogues.

Output schema:
{
  "{type}#{original_id}@{index}": {
    "prompt": "generated student utterance",
    "response": "generated Socratic teacher reply",
    "history": [["teacher", "student"], ...]
  }
}

This script follows the requested 4-step augmentation plan:
1) irrelevant (1 per sampled dialogue)
2) question (3 per sampled dialogue)
3) incorrect (5 per sampled dialogue)
4) correct (2 per sampled dialogue)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

from src.agents import get_llm_for_node, invoke_with_retry


load_dotenv(Path(".env"))

OFF_TOPIC_SAT_QUESTIONS = [
    "What is a good SAT score for MIT?",
    "Can you write my college essay for me?",
    "How do I solve a polynomial long division problem?",
    "Which laptop should I buy for college?",
    "Can you predict the SAT questions that will appear next month?",
    "What is the best way to memorize the entire dictionary?",
    "Should I submit SAT or ACT to Ivy League schools?",
    "Can you give me answers to this test directly?",
    "How do I study for AP Calculus quickly in one day?",
    "Can you rank all colleges by prestige for me?",
]


STUDENT_QUESTIONING_PROMPT = """
You are Student Agent in a SAT Verbal tutoring dialogue.

Task:
Generate exactly {n} realistic follow-up student questions about SAT Verbal reasoning.
The student should ask for clarification about grammar, rhetoric, textual evidence, inference, tone, diction, transitions, punctuation, or eliminating distractors.

Constraints:
- Each question must be a single student utterance.
- Keep each question concise (1-2 sentences).
- Questions must be on-topic for SAT Reading/Writing.
- Do NOT answer the question.
- Return ONLY valid JSON with this exact shape:
{{"questions": ["q1", "q2", ...]}}

Problem context:
{problem_context}

Conversation history up to now:
{history_text}

Current teacher instruction the student just heard:
{current_teacher}
""".strip()


STUDENT_INCORRECT_PROMPT = """
You are Student Agent in a SAT Verbal tutoring dialogue.

Task:
Generate exactly {n} plausible incorrect student replies to the current teacher prompt.
Each incorrect reply should reflect a common SAT Verbal mistake, such as:
- choosing an option that is too broad/too narrow,
- misreading tone,
- mixing up claim vs evidence,
- grammar/punctuation rule misuse,
- falling for a distractor that is partially true.

Constraints:
- Replies must be clearly incorrect but realistic.
- 1-2 sentences per reply.
- Do NOT include meta commentary.
- Return ONLY valid JSON with exact shape:
{{"incorrect_replies": ["r1", "r2", ...]}}

Problem context:
{problem_context}

Conversation history up to now:
{history_text}

Current teacher instruction:
{current_teacher}

Original student reply at this turn (known good reference):
{original_student}
""".strip()


STUDENT_CORRECT_REWRITE_PROMPT = """
You are Student Agent in a SAT Verbal tutoring dialogue.

Task:
Rewrite the original correct student reply into exactly {n} semantically equivalent alternatives.

Constraints:
- Preserve correctness and core reasoning.
- Rephrase naturally as a student, 1-2 sentences each.
- Do not copy verbatim.
- Return ONLY valid JSON:
{{"rewrites": ["r1", "r2", ...]}}

Problem context:
{problem_context}

Conversation history up to now:
{history_text}

Current teacher instruction:
{current_teacher}

Original correct student reply:
{original_student}
""".strip()


TEACHER_IRRELEVANT_PROMPT = """
You are Teacher Agent in a Socratic SAT Verbal tutoring session.

The student asked an off-topic question.
Your response must:
1) briefly and politely decline the off-topic request,
2) redirect to the SAT Verbal task,
3) ask one guiding question tied to the current passage/question context.

Constraints:
- 2-4 sentences.
- Warm, professional Socratic tone.
- Do not answer the off-topic question directly.

Problem context:
{problem_context}

Conversation history up to now:
{history_text}

Current teacher instruction before off-topic interruption:
{current_teacher}

Off-topic student question:
{student_prompt}
""".strip()


TEACHER_QUESTIONING_PROMPT = """
You are Teacher Agent in a Socratic SAT Verbal tutoring session.

The student asked a follow-up conceptual question.
Provide a Socratic explanation that:
1) clarifies the SAT Verbal concept,
2) references the current problem context,
3) ends with one guiding question to keep reasoning active.

Constraints:
- 2-5 sentences.
- Do not reveal final answer unless already established in history.
- Stay focused on SAT verbal reasoning quality.

Problem context:
{problem_context}

Conversation history up to now:
{history_text}

Current teacher instruction:
{current_teacher}

Student follow-up question:
{student_prompt}
""".strip()


TEACHER_INCORRECT_PROMPT = """
You are Teacher Agent in a Socratic SAT Verbal tutoring session.

The student gave an incorrect reply.
Your response must:
1) identify why the reasoning is flawed,
2) avoid giving away the full final answer directly,
3) ask one targeted guiding question that helps the student self-correct.

Constraints:
- 2-4 sentences.
- Be specific about the error type (logic, textual evidence, grammar/punctuation rule, tone mismatch, distractor trap, etc.).
- Keep a constructive tone.

Problem context:
{problem_context}

Conversation history up to now:
{history_text}

Current teacher instruction:
{current_teacher}

Incorrect student reply:
{student_prompt}
""".strip()


TEACHER_CORRECT_PROMPT = """
You are Teacher Agent in a Socratic SAT Verbal tutoring session.

The student gave a correct reply (possibly paraphrased).
Your response must:
1) briefly acknowledge correctness,
2) reinforce the logic/evidence quality,
3) move to the next logical step with one Socratic guiding question.

Constraints:
- 2-4 sentences.
- Keep momentum without overexplaining.

Problem context:
{problem_context}

Conversation history up to now:
{history_text}

Current teacher instruction:
{current_teacher}

Student correct reply:
{student_prompt}
""".strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build SocraTeach single-turn augmented dataset.")
    parser.add_argument(
        "--input",
        default="synthesized_dialogues.fixed.pass2.1_938.v2.json",
        help="Path to source multi-turn dialogue JSON.",
    )
    parser.add_argument(
        "--output",
        default="SocraTeach_single.json",
        help="Path to output single-turn JSON.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=265,
        help="How many base multi-turn dialogues to sample.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible sampling.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=6,
        help="Concurrency for per-dialogue augmentation tasks.",
    )
    parser.add_argument(
        "--teacher-subworkers",
        type=int,
        default=3,
        help="Concurrency for teacher calls inside a single dialogue item.",
    )
    return parser.parse_args()


def coerce_model_content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                if item.strip():
                    parts.append(item.strip())
            elif isinstance(item, dict):
                text_val = item.get("text")
                if isinstance(text_val, str) and text_val.strip():
                    parts.append(text_val.strip())
                else:
                    as_str = str(item).strip()
                    if as_str:
                        parts.append(as_str)
            else:
                as_str = str(item).strip()
                if as_str:
                    parts.append(as_str)
        return "\n".join(parts).strip()
    if isinstance(content, dict):
        text_val = content.get("text") if hasattr(content, "get") else None
        if isinstance(text_val, str) and text_val.strip():
            return text_val.strip()
        return str(content).strip()
    return str(content).strip()


def extract_json_dict(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    stripped = text.strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        return None
    return None


def ensure_list_size(items: List[str], n: int, fallback_prefix: str) -> List[str]:
    clean = [str(x).strip() for x in items if str(x).strip()]
    if len(clean) >= n:
        return clean[:n]
    while len(clean) < n:
        clean.append(f"{fallback_prefix} #{len(clean) + 1}")
    return clean


def llm_invoke_text(llm: Any, prompt: str, label: str) -> str:
    result = invoke_with_retry(llm, prompt, call_label=label)
    return coerce_model_content_to_text(getattr(result, "content", result))


def extract_correct_choice_label(question_entry: Dict[str, Any]) -> Optional[str]:
    text = str(question_entry.get("correct_answer", ""))
    m = re.search(r"\b(?:choice|answer)\s*([ABCD])\b", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    for idx, option in enumerate(question_entry.get("answer_options") or []):
        if isinstance(option, dict) and option.get("is_correct") is True and idx < 4:
            return "ABCD"[idx]
    return None


def is_dialogue_qualified(dialogue: List[Dict[str, Any]]) -> bool:
    if not isinstance(dialogue, list) or not dialogue:
        return False
    last = dialogue[-1]
    if not isinstance(last, dict):
        return False
    if "user" in last or "user_type" in last:
        return False
    if str(last.get("END", "")).lower() != "true":
        return False
    if not bool(str(last.get("system", "")).strip()):
        return False

    # Require at least two user turns so random targets can have non-empty prior history.
    user_count = sum(1 for turn in dialogue if isinstance(turn, dict) and "user" in turn)
    return user_count >= 2


def flatten_dialogues(data: Dict[str, Any]) -> List[Tuple[str, str, Dict[str, Any], List[Dict[str, Any]]]]:
    rows: List[Tuple[str, str, Dict[str, Any], List[Dict[str, Any]]]] = []
    for qid, question_entry in (data.get("dialogues") or {}).items():
        for variant_id, dialogue in (question_entry.get("dialogues") or {}).items():
            if not isinstance(dialogue, list):
                continue
            if not is_dialogue_qualified(dialogue):
                continue
            rows.append((qid, variant_id, question_entry, dialogue))
    return rows


def user_turn_indices(dialogue: List[Dict[str, Any]]) -> List[int]:
    return [i for i, turn in enumerate(dialogue) if isinstance(turn, dict) and "user" in turn]


def choose_target_turn(dialogue: List[Dict[str, Any]], rng: random.Random) -> int:
    candidates = user_turn_indices(dialogue)
    nonempty_history_candidates = [idx for idx in candidates if idx > 0]
    if not nonempty_history_candidates:
        raise ValueError("No user turns available with non-empty prior history.")
    return rng.choice(nonempty_history_candidates)


def choose_correct_turn(dialogue: List[Dict[str, Any]], rng: random.Random) -> int:
    candidates: List[int] = []
    for i, turn in enumerate(dialogue):
        if not isinstance(turn, dict) or "user" not in turn:
            continue
        if i > 0 and str(turn.get("user_type", "")).strip() == "(6)":
            candidates.append(i)

    if candidates:
        return rng.choice(candidates)

    return choose_target_turn(dialogue, rng)


def build_history_pairs(dialogue: List[Dict[str, Any]], upto_turn_idx: int) -> List[List[str]]:
    history: List[List[str]] = []
    for turn in dialogue[:upto_turn_idx]:
        if not isinstance(turn, dict):
            continue
        if "user" in turn:
            teacher = str(turn.get("system", "")).strip()
            student = str(turn.get("user", "")).strip()
            if teacher or student:
                history.append([teacher, student])
    return history


def history_to_text(history: List[List[str]]) -> str:
    if not history:
        return "(no prior turns)"
    lines: List[str] = []
    for i, (teacher, student) in enumerate(history, start=1):
        lines.append(f"Turn {i} Teacher: {teacher}")
        lines.append(f"Turn {i} Student: {student}")
    return "\n".join(lines)


def problem_context_text(question_entry: Dict[str, Any]) -> str:
    question = str(question_entry.get("question", "")).strip()
    passage = str(question_entry.get("passage", "")).strip()
    correct = str(question_entry.get("correct_answer", "")).strip()

    options = question_entry.get("answer_options") or []
    options_lines: List[str] = []
    for idx, option in enumerate(options):
        if not isinstance(option, dict) or idx >= 4:
            continue
        label = "ABCD"[idx]
        text = str(option.get("content", "")).strip()
        options_lines.append(f"{label}. {text}")

    options_text = "\n".join(options_lines) if options_lines else "(options unavailable)"

    return (
        f"[Question]\n{question}\n\n"
        f"[Passage]\n{passage}\n\n"
        f"[Answer options]\n{options_text}\n\n"
        f"[Reference correct answer]\n{correct}"
    )


def generate_student_list(
    llm: Any,
    prompt_template: str,
    list_key: str,
    n: int,
    problem_context: str,
    history_text: str,
    current_teacher: str,
    original_student: str = "",
    label: str = "student",
) -> List[str]:
    prompt = prompt_template.format(
        n=n,
        problem_context=problem_context,
        history_text=history_text,
        current_teacher=current_teacher,
        original_student=original_student,
    )
    raw = llm_invoke_text(llm, prompt, label=label)
    parsed = extract_json_dict(raw) or {}
    values = parsed.get(list_key) if isinstance(parsed, dict) else None
    if not isinstance(values, list):
        values = []

    fallback_prefix = {
        "questions": "Can you clarify this SAT verbal step",
        "incorrect_replies": "I think this option is correct because",
        "rewrites": "I agree because the evidence suggests",
    }.get(list_key, "Generated item")

    return ensure_list_size([str(v) for v in values], n, fallback_prefix)


def generate_teacher_reply(
    llm: Any,
    prompt_template: str,
    problem_context: str,
    history_text: str,
    current_teacher: str,
    student_prompt: str,
    label: str = "teacher",
) -> str:
    prompt = prompt_template.format(
        problem_context=problem_context,
        history_text=history_text,
        current_teacher=current_teacher,
        student_prompt=student_prompt,
    )
    return llm_invoke_text(llm, prompt, label=label)


def build_item(prompt: str, response: str, history: List[List[str]]) -> Dict[str, Any]:
    return {
        "prompt": prompt,
        "response": response,
        "history": history,
    }


def augment_one_dialogue(
    sample_idx: int,
    qid: str,
    variant_id: str,
    question_entry: Dict[str, Any],
    dialogue: List[Dict[str, Any]],
    teacher_llm: Any,
    student_llm: Any,
    teacher_subworkers: int,
    base_seed: int,
) -> Dict[str, Dict[str, Any]]:
    rng = random.Random(base_seed + sample_idx)
    out: Dict[str, Dict[str, Any]] = {}

    # Step 1/2 random turn.
    random_turn_idx = choose_target_turn(dialogue, rng)
    random_turn = dialogue[random_turn_idx]
    random_history = build_history_pairs(dialogue, random_turn_idx)
    random_history_text = history_to_text(random_history)
    current_teacher_random = str(random_turn.get("system", "")).strip()

    # Step 3/4 "correct" turn.
    correct_turn_idx = choose_correct_turn(dialogue, rng)
    correct_turn = dialogue[correct_turn_idx]
    correct_history = build_history_pairs(dialogue, correct_turn_idx)
    correct_history_text = history_to_text(correct_history)
    current_teacher_correct = str(correct_turn.get("system", "")).strip()
    original_correct_student = str(correct_turn.get("user", "")).strip()

    problem_context = problem_context_text(question_entry)
    _ = extract_correct_choice_label(question_entry)  # available for future prompt tweaks

    # ---------------------------
    # Step 1: irrelevant (1 item)
    # ---------------------------
    off_topic_prompt = rng.choice(OFF_TOPIC_SAT_QUESTIONS)
    irrelevant_response = generate_teacher_reply(
        teacher_llm,
        TEACHER_IRRELEVANT_PROMPT,
        problem_context,
        random_history_text,
        current_teacher_random,
        off_topic_prompt,
        label="teacher",
    )
    out[f"irrelevant#{variant_id}@0"] = build_item(
        prompt=off_topic_prompt,
        response=irrelevant_response,
        history=random_history,
    )

    # ---------------------------------
    # Step 2: questioning (3 items)
    # ---------------------------------
    followup_questions = generate_student_list(
        student_llm,
        STUDENT_QUESTIONING_PROMPT,
        list_key="questions",
        n=3,
        problem_context=problem_context,
        history_text=random_history_text,
        current_teacher=current_teacher_random,
        label="student",
    )

    def teacher_for_question(q: str) -> str:
        return generate_teacher_reply(
            teacher_llm,
            TEACHER_QUESTIONING_PROMPT,
            problem_context,
            random_history_text,
            current_teacher_random,
            q,
            label="teacher",
        )

    question_responses: List[str] = [""] * len(followup_questions)
    with ThreadPoolExecutor(max_workers=max(1, teacher_subworkers)) as pool:
        future_map = {
            pool.submit(teacher_for_question, q): i for i, q in enumerate(followup_questions)
        }
        for fut in as_completed(future_map):
            idx = future_map[fut]
            question_responses[idx] = fut.result()

    for i, q in enumerate(followup_questions):
        out[f"question#{variant_id}@{i}"] = build_item(
            prompt=q,
            response=question_responses[i],
            history=random_history,
        )

    # -------------------------------------
    # Step 3: incorrect-reply (5 items)
    # -------------------------------------
    incorrect_replies = generate_student_list(
        student_llm,
        STUDENT_INCORRECT_PROMPT,
        list_key="incorrect_replies",
        n=5,
        problem_context=problem_context,
        history_text=correct_history_text,
        current_teacher=current_teacher_correct,
        original_student=original_correct_student,
        label="student",
    )

    def teacher_for_incorrect(r: str) -> str:
        return generate_teacher_reply(
            teacher_llm,
            TEACHER_INCORRECT_PROMPT,
            problem_context,
            correct_history_text,
            current_teacher_correct,
            r,
            label="teacher",
        )

    incorrect_responses: List[str] = [""] * len(incorrect_replies)
    with ThreadPoolExecutor(max_workers=max(1, teacher_subworkers)) as pool:
        future_map = {
            pool.submit(teacher_for_incorrect, r): i for i, r in enumerate(incorrect_replies)
        }
        for fut in as_completed(future_map):
            idx = future_map[fut]
            incorrect_responses[idx] = fut.result()

    for i, r in enumerate(incorrect_replies):
        out[f"incorrect#{variant_id}@{i}"] = build_item(
            prompt=r,
            response=incorrect_responses[i],
            history=correct_history,
        )

    # ----------------------------------
    # Step 4: correct-reply (2 items)
    # ----------------------------------
    correct_rewrites = generate_student_list(
        student_llm,
        STUDENT_CORRECT_REWRITE_PROMPT,
        list_key="rewrites",
        n=2,
        problem_context=problem_context,
        history_text=correct_history_text,
        current_teacher=current_teacher_correct,
        original_student=original_correct_student,
        label="student",
    )

    def teacher_for_correct(r: str) -> str:
        return generate_teacher_reply(
            teacher_llm,
            TEACHER_CORRECT_PROMPT,
            problem_context,
            correct_history_text,
            current_teacher_correct,
            r,
            label="teacher",
        )

    correct_responses: List[str] = [""] * len(correct_rewrites)
    with ThreadPoolExecutor(max_workers=max(1, teacher_subworkers)) as pool:
        future_map = {
            pool.submit(teacher_for_correct, r): i for i, r in enumerate(correct_rewrites)
        }
        for fut in as_completed(future_map):
            idx = future_map[fut]
            correct_responses[idx] = fut.result()

    for i, r in enumerate(correct_rewrites):
        out[f"correct#{variant_id}@{i}"] = build_item(
            prompt=r,
            response=correct_responses[i],
            history=correct_history,
        )

    return out


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"Input not found: {input_path}")

    with input_path.open("r") as f:
        data = json.load(f)

    all_dialogues = flatten_dialogues(data)
    if len(all_dialogues) < args.sample_size:
        raise ValueError(
            f"Not enough qualified dialogues ({len(all_dialogues)}) for sample size {args.sample_size}."
        )

    rng = random.Random(args.seed)
    sampled = rng.sample(all_dialogues, args.sample_size)

    print(f"Loaded qualified dialogues: {len(all_dialogues)}")
    print(f"Sampled dialogues: {len(sampled)}")

    # Rate-limit note:
    # - invoke_with_retry (from src/agents.py) already includes transient retries + backoff.
    # - Adjust --max-workers and --teacher-subworkers if you hit 429/resource limits.

    student_llm = get_llm_for_node("student")
    teacher_llm = get_llm_for_node("teacher")

    output: Dict[str, Dict[str, Any]] = {}
    failures: List[Tuple[str, str, str]] = []

    start = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as pool:
        future_map = {}
        for idx, (qid, variant_id, question_entry, dialogue) in enumerate(sampled):
            future = pool.submit(
                augment_one_dialogue,
                idx,
                qid,
                variant_id,
                question_entry,
                dialogue,
                teacher_llm,
                student_llm,
                args.teacher_subworkers,
                args.seed,
            )
            future_map[future] = (qid, variant_id)

        done_count = 0
        for fut in as_completed(future_map):
            qid, variant_id = future_map[fut]
            done_count += 1
            try:
                chunk = fut.result()
                output.update(chunk)
            except Exception as e:
                failures.append((qid, variant_id, str(e)))

            if done_count % 10 == 0:
                elapsed = time.time() - start
                print(
                    f"Progress: {done_count}/{len(sampled)} sampled dialogues processed "
                    f"(elapsed {elapsed:.1f}s, current items {len(output)})"
                )

    with output_path.open("w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    expected_per_sample = 1 + 3 + 5 + 2
    expected_total = args.sample_size * expected_per_sample

    print("=" * 70)
    print("Augmentation complete")
    print("=" * 70)
    print(f"Expected items (if no failures): {expected_total}")
    print(f"Generated items: {len(output)}")
    print(f"Failed sampled dialogues: {len(failures)}")
    print(f"Output file: {output_path}")

    if failures:
        fail_path = output_path.with_suffix(".failures.json")
        payload = [
            {"question_id": qid, "variant_id": vid, "error": err}
            for qid, vid, err in failures
        ]
        with fail_path.open("w") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"Failure details: {fail_path}")


if __name__ == "__main__":
    main()
