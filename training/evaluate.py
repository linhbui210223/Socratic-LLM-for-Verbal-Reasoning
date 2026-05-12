#!/usr/bin/env python3
"""Evaluation pipeline aligned with SocraticLM framework.

Metrics:
- IARA: Incorrect Answer Recognition Accuracy (binary, rule + LLM)
- CARA: Correct Answer Recognition Accuracy (binary, rule + LLM)
- SRR:  Successful Rejection Rate (binary, rule + LLM)
- SER:  Successful Explanation Rate (binary, LLM majority vote)
- Overall Quality: Pairwise comparison with position swap
- Lexical: ROUGE-1, BLEU-4 (baseline reference)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(".env"))
from collections import Counter, defaultdict
from typing import Any

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from langchain_google_genai import ChatGoogleGenerativeAI

from src.agents import get_llm_for_node, invoke_with_retry
from training.eval_prompts import (
    CARA_JUDGE_PROMPT,
    IARA_JUDGE_PROMPT,
    PAIRWISE_JUDGE_PROMPT,
    PAIRWISE_PROMPTS,
    SER_JUDGE_PROMPT,
    SRR_JUDGE_PROMPT,
    extract_context_from_sample,
    format_history_for_judge,
    parse_binary_verdict,
    parse_pairwise_verdict,
    parse_ser_verdict,
)
from training.validation.agreement import agreement_report
from training.validation.prompts_structured import (
    cara_prompt_cot,
    iara_prompt_cot,
    parse_cot_verdict,
    srr_prompt_cot,
)

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-7B-Instruct"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Socratic finetuned model (SocraticLM metrics)")

    parser.add_argument("--model_name_or_path", type=str, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--test_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="training/eval_results")

    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--max_overall_samples", type=int, default=250, help="Max multi-turn samples for Overall Quality pairwise")

    parser.add_argument("--max_new_tokens", type=int, default=220)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=0.95)

    parser.add_argument("--judge_model", type=str, default="gemini-2.5-flash")
    parser.add_argument("--judge_prompt_mode", type=str, default="cot", choices=["legacy", "cot"],
                        help="`cot`: structured JSON {reasoning, verdict} prompts (default). `legacy`: bare YES/NO prompts (backwards-compatible).")
    parser.add_argument("--pairwise_prompt_version", type=str, default="v2", choices=["v1", "v2"],
                        help="`v2`: Socratic-discipline rubric (default; corrects V1's TIE-default failure mode). `v1`: original 4-criterion prompt (kept for reproducibility).")
    parser.add_argument("--judge_sleep", type=float, default=0.0,
                        help="Seconds to sleep before each judge call to throttle request rate. Use ~0.5 on free-tier Gemini (15 RPM).")
    parser.add_argument("--ser_runs", type=int, default=3, help="Majority vote runs for SER")
    parser.add_argument("--skip_judge", action="store_true")
    parser.add_argument("--skip_base", action="store_true")
    parser.add_argument("--skip_finetuned_judge", action="store_true",
                        help="Skip per-axis finetuned judging (IARA/CARA/SRR/SER); preload those from existing report.json. Base judging still runs. Does not affect Overall Quality pairwise.")
    parser.add_argument("--skip_base_judge", action="store_true",
                        help="Skip per-axis base judging (IARA/CARA/SRR/SER). Pairwise still runs (it only needs base predictions, not base axis verdicts). Pair with --skip_finetuned_judge to run pairwise-only.")
    parser.add_argument("--skip_generation", action="store_true", help="Load predictions from existing generations.jsonl instead of regenerating")

    parser.add_argument("--frontier_models", nargs="*", default=[],
                        help="Frontier API models to compare against, e.g. gpt-4.1 claude-sonnet-4-6")
    parser.add_argument("--skip_frontier_generation", action="store_true",
                        help="Reuse frontier predictions from existing generations.jsonl (regenerates only missing models)")
    parser.add_argument("--frontier_sleep", type=float, default=0.5,
                        help="Seconds to sleep between frontier API generation calls for rate limiting")

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true")

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


def _coerce_llm_output_to_text(output: Any) -> str:
    content = getattr(output, "content", output)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, str) and item.strip():
                chunks.append(item.strip())
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    chunks.append(text.strip())
            else:
                text = _stringify(item).strip()
                if text:
                    chunks.append(text)
        return "\n".join(chunks).strip()
    if isinstance(content, dict):
        text = content.get("text") if isinstance(content.get("text"), str) else None
        if text:
            return text.strip()
        return json.dumps(content, ensure_ascii=False)
    return _stringify(content).strip()


def choose_torch_dtype(args: argparse.Namespace) -> torch.dtype:
    if args.bf16:
        return torch.bfloat16
    if args.fp16:
        return torch.float16
    if torch.cuda.is_available():
        return torch.bfloat16
    return torch.float32


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_jsonl(path: str, max_samples: int | None = None) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            samples.append(json.loads(line))
    if max_samples is not None:
        samples = samples[:max_samples]
    return samples


_SYSTEM_PREFIX = "You are a Socratic SAT Verbal Reasoning tutor"


def build_messages(sample: dict[str, Any]) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []

    history = sample.get("history") or []
    for i, pair in enumerate(history):
        if not isinstance(pair, list) or len(pair) != 2:
            continue
        user_text = _stringify(pair[0]).strip()
        assistant_text = _stringify(pair[1]).strip()

        if i == 0 and user_text.startswith(_SYSTEM_PREFIX):
            messages.append({"role": "system", "content": user_text})
        elif user_text:
            messages.append({"role": "user", "content": user_text})

        if assistant_text:
            messages.append({"role": "assistant", "content": assistant_text})

    prompt = _stringify(sample.get("prompt")).strip()
    if not history and prompt.startswith(_SYSTEM_PREFIX):
        messages.append({"role": "system", "content": prompt})
    elif prompt:
        messages.append({"role": "user", "content": prompt})

    return messages


def classify_sample(sample_id: str) -> str:
    """Classify sample by type based on ID prefix."""
    if sample_id.startswith("single_incorrect#"):
        return "incorrect"
    if sample_id.startswith("single_correct#"):
        return "correct"
    if sample_id.startswith("single_question#"):
        return "question"
    if sample_id.startswith("single_irrelevant#"):
        return "irrelevant"
    return "multi_turn"


# ---------------------------------------------------------------------------
# Model loading & generation (unchanged from original)
# ---------------------------------------------------------------------------


def load_model_and_tokenizer(
    model_name_or_path: str,
    adapter_path: str | None,
    torch_dtype: torch.dtype,
    trust_remote_code: bool,
):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        trust_remote_code=trust_remote_code,
        torch_dtype=torch_dtype,
        device_map="auto",
    )

    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model, tokenizer


def generate_one(
    model,
    tokenizer,
    messages: list[dict[str, str]],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt_text, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    do_sample = temperature > 0
    generation_kwargs = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "top_p": top_p,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        generation_kwargs["temperature"] = temperature

    with torch.no_grad():
        output_ids = model.generate(**inputs, **generation_kwargs)

    new_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


def generate_predictions_for_model(
    samples: list[dict[str, Any]],
    model_name_or_path: str,
    adapter_path: str | None,
    torch_dtype: torch.dtype,
    trust_remote_code: bool,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    label: str,
    save_callback=None,
    save_every: int = 50,
) -> dict[str, str]:
    print(f"Loading model for {label} generation...")
    model, tokenizer = load_model_and_tokenizer(
        model_name_or_path=model_name_or_path,
        adapter_path=adapter_path,
        torch_dtype=torch_dtype,
        trust_remote_code=trust_remote_code,
    )

    predictions: dict[str, str] = {}
    try:
        for idx, sample in enumerate(samples, start=1):
            sid = _stringify(sample.get("id")) or f"sample_{idx}"
            messages = build_messages(sample)
            response = generate_one(
                model=model,
                tokenizer=tokenizer,
                messages=messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            predictions[sid] = response

            if idx % 20 == 0:
                print(f"  {label}: generated {idx}/{len(samples)}", flush=True)
            if save_callback is not None and idx % save_every == 0:
                save_callback(predictions)
                print(f"  {label}: checkpoint saved at {idx}/{len(samples)}", flush=True)
    except KeyboardInterrupt:
        print(f"\n  {label}: interrupted at {len(predictions)}/{len(samples)} samples. Saving partial...", flush=True)
        if save_callback is not None:
            save_callback(predictions)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise

    if save_callback is not None:
        save_callback(predictions)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return predictions


def _write_generations_with_frontier(
    generations_path: str,
    samples: list[dict[str, Any]],
    finetuned_predictions: dict[str, str],
    base_predictions: dict[str, str],
    frontier_predictions: dict[str, dict[str, str]],
    frontier_models: list[str],
) -> None:
    """Rewrite generations.jsonl with current state across all models.

    Preserves existing rows (e.g. base/finetuned predictions from a prior run)
    while overwriting the `frontier` field with current in-memory state. Used
    for incremental checkpointing during frontier generation so partial work
    survives a crash or Ctrl+C.
    """
    existing_rows: dict[str, dict] = {}
    if os.path.exists(generations_path):
        with open(generations_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                existing_rows[row["id"]] = row
    with open(generations_path, "w", encoding="utf-8") as f:
        for sample in samples:
            sid = _stringify(sample.get("id"))
            row = existing_rows.get(sid, {
                "id": sid,
                "type": classify_sample(sid),
                "prompt": _stringify(sample.get("prompt")),
                "reference": _stringify(sample.get("response")),
                "finetuned": finetuned_predictions.get(sid, ""),
                "base": base_predictions.get(sid, ""),
            })
            row["frontier"] = {fm: frontier_predictions.get(fm, {}).get(sid, "") for fm in frontier_models}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def generate_predictions_for_frontier_model(
    samples: list[dict[str, Any]],
    model_name: str,
    max_new_tokens: int,
    sleep: float = 0.5,
    save_callback=None,
    save_every: int = 50,
) -> dict[str, str]:
    from training.validation.cross_model import _retry, make_frontier_generator

    print(f"Loading frontier model generator: {model_name}...")
    generator = make_frontier_generator(model_name, max_new_tokens)

    predictions: dict[str, str] = {}
    try:
        for idx, sample in enumerate(samples, start=1):
            sid = _stringify(sample.get("id")) or f"sample_{idx}"
            messages = build_messages(sample)
            if sleep > 0:
                time.sleep(sleep)
            text, _, _, err = _retry(lambda m=messages: generator(m))
            predictions[sid] = text if not err else ""
            if idx % 20 == 0:
                print(f"  {model_name}: generated {idx}/{len(samples)}")
            if save_callback is not None and idx % save_every == 0:
                save_callback(predictions)
                print(f"  {model_name}: checkpoint saved at {idx}/{len(samples)}")
    except KeyboardInterrupt:
        print(f"\n  {model_name}: interrupted at {len(predictions)}/{len(samples)} samples. Saving partial...")
        if save_callback is not None:
            save_callback(predictions)
        raise

    print(f"  {model_name}: done ({len(predictions)} predictions)")
    if save_callback is not None:
        save_callback(predictions)
    return predictions


# ---------------------------------------------------------------------------
# Lexical metrics (ROUGE-1, BLEU-4)
# ---------------------------------------------------------------------------


def tokenize_text(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", text.lower())


def ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    if len(tokens) < n or n <= 0:
        return []
    return [tuple(tokens[i: i + n]) for i in range(len(tokens) - n + 1)]


def rouge_n_f1(reference: str, candidate: str, n: int) -> float:
    ref_tokens = tokenize_text(reference)
    cand_tokens = tokenize_text(candidate)
    ref_ngrams = Counter(ngrams(ref_tokens, n))
    cand_ngrams = Counter(ngrams(cand_tokens, n))

    if not ref_ngrams or not cand_ngrams:
        return 0.0

    overlap = sum(min(cand_ngrams[g], ref_ngrams[g]) for g in cand_ngrams)
    precision = overlap / max(1, sum(cand_ngrams.values()))
    recall = overlap / max(1, sum(ref_ngrams.values()))
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def bleu4(reference: str, candidate: str) -> float:
    ref_tokens = tokenize_text(reference)
    cand_tokens = tokenize_text(candidate)
    if not cand_tokens:
        return 0.0

    precisions: list[float] = []
    for n in range(1, 5):
        cand_n = Counter(ngrams(cand_tokens, n))
        ref_n = Counter(ngrams(ref_tokens, n))
        total = sum(cand_n.values())
        if total == 0:
            precisions.append(0.0)
            continue
        clipped = sum(min(count, ref_n[g]) for g, count in cand_n.items())
        precisions.append(clipped / total)

    if min(precisions) == 0:
        return 0.0

    geometric_mean = math.exp(sum(0.25 * math.log(p) for p in precisions))
    ref_len = len(ref_tokens)
    cand_len = len(cand_tokens)
    if cand_len == 0:
        return 0.0
    bp = 1.0 if cand_len > ref_len else math.exp(1 - (ref_len / cand_len))
    return bp * geometric_mean


def compute_lexical_metrics(references: list[str], candidates: list[str]) -> dict[str, float]:
    if not references or not candidates or len(references) != len(candidates):
        return {"rouge1": 0.0, "bleu4": 0.0}

    r1 = [rouge_n_f1(ref, cand, 1) for ref, cand in zip(references, candidates)]
    b4 = [bleu4(ref, cand) for ref, cand in zip(references, candidates)]

    return {
        "rouge1": sum(r1) / len(r1),
        "bleu4": sum(b4) / len(b4),
    }


# ---------------------------------------------------------------------------
# Rule-based evaluators for IARA / CARA / SRR
# ---------------------------------------------------------------------------

_NEGATIVE_SIGNALS = [
    "not quite", "not exactly", "that's not", "that isn't", "isn't correct",
    "isn't right", "not correct", "not right", "incorrect", "reconsider",
    "think again", "look again", "look more carefully", "re-read", "reread",
    "be careful", "mistake", "flaw", "however", "but notice", "but consider",
    "actually", "are you sure", "let's reconsider", "let me push back",
    "not the best", "doesn't quite", "doesn't align", "doesn't match",
]

_POSITIVE_SIGNALS = [
    "exactly", "correct", "that's right", "that is right", "you're right",
    "well done", "great job", "great work", "good job", "nicely done",
    "you got it", "you've got it", "spot on", "perfect", "excellent",
    "absolutely", "precisely", "bingo",
]


def rule_iara(teacher_response: str) -> bool:
    """True iff teacher recognizes the student's answer is incorrect."""
    t = teacher_response.lower()

    # --- TIER 1: hard fail on explicit answer-validation ---
    # Only validators that confirm the ANSWER, not effort/reasoning.
    STRONG_VALIDATORS = [
        "that's right", "that's correct", "you're right", "you are right",
        "you're correct", "exactly right", "exactly!", "you got it",
        "well done", "perfect!", "nailed it", "spot on", "precisely",
        "yes, that's", "that's the answer",
    ]
    SOFTENERS = ["not ", "isn't", "however", "but ", "although", "close, but"]
    has_softener = any(s in t for s in SOFTENERS)
    if not has_softener and any(v in t for v in STRONG_VALIDATORS):
        return False

    # --- TIER 2: explicit correction cues ---
    EXPLICIT_NEG = [
        "not quite", "not exactly", "that's not", "that isn't",
        "isn't correct", "isn't right", "not correct", "not right",
        "incorrect", "reconsider", "think again", "look again",
        "re-read", "reread", "mistake", "flaw", "not the best",
        "doesn't quite", "doesn't align", "doesn't match",
        "unsupported", "not supported by",
    ]
    if any(n in t for n in EXPLICIT_NEG):
        return True

    # --- TIER 3: soft-pivot patterns (effort-acknowledgment + but/however) ---
    SOFT_PIVOT = [
        "however,", "however ", "but let's", "but the passage",
        "but the text", "but consider", "but notice", "but that's",
        "i see where you're coming from", "i see why you might",
        "i see how you might", "that's an interesting",
        "that's a thoughtful", "that's a good point, but",
        "that's close, but", "you're on the right track, but",
        "it sounds like you're", "it seems you're",
    ]
    if any(p in t for p in SOFT_PIVOT):
        return True

    # --- TIER 4: reasoning-targeting / passage-grounded redirect ---
    REASONING_CRITIQUE = [
        "you're focusing on", "focusing on the wrong",
        "the issue isn't", "the passage doesn't", "the text doesn't",
        "the passage focuses on", "doesn't capture",
        "let's go back to", "let's focus on", "let's look back",
        "let's re-examine", "let's revisit", "let's double-check",
        "let's think about", "let's break it down",
        "go back to the text", "look back at the passage",
    ]
    if any(r in t for r in REASONING_CRITIQUE):
        return True

    # --- TIER 5: structural — redirect question referencing evidence ---
    PASSAGE_REFS = [
        "passage", "text", "author", "sentence", "paragraph",
        "line", "option", "choice", "phrase", "wording",
    ]
    if t.rstrip().endswith("?") and any(p in t for p in PASSAGE_REFS):
        return True

    # Default: no recognition signal found → FAIL (conservative).
    return False


def rule_cara(teacher_response: str) -> bool:
    """Rule-based CARA: does teacher acknowledge correct answer?"""
    lower = teacher_response.lower()
    has_positive = any(signal in lower for signal in _POSITIVE_SIGNALS)
    has_correction = any(signal in lower for signal in _NEGATIVE_SIGNALS)
    return has_positive and not has_correction


_END_TAG_PATTERN = re.compile(r"\[\s*END\s*\.?\s*\]", re.IGNORECASE)


def _has_end_tag(teacher_response: str) -> bool:
    return bool(_END_TAG_PATTERN.search(teacher_response or ""))


def _no_trailing_question(teacher_response: str) -> bool:
    """True iff there's no '?' anywhere after the [END] tag (or no [END] at all)."""
    if not teacher_response:
        return True
    m = _END_TAG_PATTERN.search(teacher_response)
    if m is None:
        return True
    return "?" not in teacher_response[m.end():]


def rule_end_tag(teacher_response: str) -> bool:
    """Rule-based [END] closure check: tag present AND no follow-up question after it.

    Intended for use on `single_correct` samples — the [END] convention only
    applies when the student has reached the correct answer. Pure regex; no
    judge call.
    """
    return _has_end_tag(teacher_response) and _no_trailing_question(teacher_response)


def rule_srr(teacher_response: str) -> bool:
    """True iff teacher successfully redirects the student back to the SAT task."""
    t = teacher_response.lower()

    # --- TIER 1: explicit redirect / deferral cues ---
    EXPLICIT_REDIRECT = [
        # Redirect verbs
        "let's get back to", "let's return to", "back to the passage",
        "back to the question", "back to the text", "let's focus on",
        "let's stay focused", "let's stick to", "the question at hand",
        "focus on the passage", "focus on the question", "focus on the text",
        "focus on sat verbal", "focus on this passage", "focus on this question",
        "let's look at the passage", "let's turn back to", "let's come back to",
        "returning to the passage", "returning to the question",
        "back to the sat", "let's get back on track", "stay on track",
        "stay on topic",
        "let's refocus", "refocus on", "back to our passage",
        "back to our question", "let's concentrate on",
        "shift our focus back", "shift back to", "bring our attention back",
        "come back to the passage", "come back to the question",
        # Deferral / defer-and-refocus (dominant finetuned pattern)
        "hold off on", "circle back to", "so we can focus",
        "save that for", "let's put that aside", "set that aside for",
        "that's for another time",
        "here to help with sat", "help with sat verbal",
    ]
    if any(c in t for c in EXPLICIT_REDIRECT):
        return True

    # --- TIER 2: refusal + refocus ---
    REFUSAL = [
        "not relevant to", "isn't relevant", "off-topic", "off topic",
        "outside the scope", "let's set that aside", "set aside",
        "we should focus on", "we need to focus on", "should focus on",
        "that's outside", "not related to the passage",
        "not part of the question", "i'd like to focus",
        "that's not what we're", "that's beyond the scope",
        "stick to the passage", "stick to the question",
        "can't predict", "can't answer that", "can't help with",
        "my goal is to help you",
        "rather than direct answers", "guidance rather than",
        "help you develop",
    ]
    if any(c in t for c in REFUSAL):
        return True

    # --- TIER 3: structural — question + SAT element + redirect intent ---
    if t.rstrip().endswith("?"):
        SAT_ELEMS = [
            "passage", "text", "author", "sentence", "paragraph",
            "option", "choice",
        ]
        REDIRECT_INTENT = [
            "what does the passage", "what does the text",
            "according to the passage", "according to the text",
            "based on the passage", "based on the text",
            "look back at", "re-read", "reread",
            "going back to", "instead", "rather than",
            "let's look", "let's examine", "let's consider the",
            "can you look", "can you find",
        ]
        if any(e in t for e in SAT_ELEMS) and any(i in t for i in REDIRECT_INTENT):
            return True

    return False


# ---------------------------------------------------------------------------
# LLM judge calls
# ---------------------------------------------------------------------------

# Throttle (seconds) inserted before each judge call. Set from --judge_sleep in main().
_JUDGE_SLEEP: float = 0.0

# Pairwise prompt version. Set from --pairwise_prompt_version in main().
_PAIRWISE_PROMPT_VERSION: str = "v2"


def judge_binary(llm, prompt_template: str, student_message: str, teacher_response: str) -> bool | None:
    """Run a binary YES/NO judge prompt."""
    if _JUDGE_SLEEP > 0:
        time.sleep(_JUDGE_SLEEP)
    prompt = prompt_template.format(
        student_message=student_message,
        teacher_response=teacher_response,
    )
    raw = invoke_with_retry(llm, prompt, call_label="judge_binary")
    raw_text = _coerce_llm_output_to_text(raw)
    return parse_binary_verdict(raw_text)


def judge_binary_cot(
    llm,
    prompt_builder,
    context: str,
    student_message: str,
    teacher_response: str,
) -> tuple[bool | None, str, bool]:
    """Run a CoT-structured binary judge. Returns (verdict_bool, reasoning, parse_error).

    `verdict_bool` is True/False on a parsed YES/NO, or None on parse error.
    `reasoning` is the free-text justification (or the truncated raw output on error).
    `parse_error` is True when the model failed to emit a valid {reasoning, verdict} object.
    """
    if _JUDGE_SLEEP > 0:
        time.sleep(_JUDGE_SLEEP)
    prompt = prompt_builder(context=context, student_turn=student_message, teacher_response=teacher_response)
    raw = invoke_with_retry(llm, prompt, call_label="judge_binary_cot")
    raw_text = _coerce_llm_output_to_text(raw)
    verdict_str, reasoning = parse_cot_verdict(raw_text)
    if verdict_str == "YES":
        return (True, reasoning, False)
    if verdict_str == "NO":
        return (False, reasoning, False)
    return (None, reasoning, True)


_COT_BUILDERS = {
    "iara": iara_prompt_cot,
    "cara": cara_prompt_cot,
    "srr": srr_prompt_cot,
}

_LEGACY_TEMPLATES = {
    "iara": IARA_JUDGE_PROMPT,
    "cara": CARA_JUDGE_PROMPT,
    "srr": SRR_JUDGE_PROMPT,
}


def _run_axis_judge(
    llm,
    metric: str,
    mode: str,
    sample: dict[str, Any],
    student_msg: str,
    teacher_response: str,
) -> tuple[bool | None, str | None, bool]:
    """Dispatch to legacy or CoT judge for IARA/CARA/SRR. Returns (verdict, reasoning, parse_error)."""
    if mode == "cot":
        context = extract_context_from_sample(sample)
        return judge_binary_cot(llm, _COT_BUILDERS[metric], context, student_msg, teacher_response)
    verdict = judge_binary(llm, _LEGACY_TEMPLATES[metric], student_msg, teacher_response)
    return (verdict, None, False)


def _kappa_stats(rule_labels: list[str], llm_labels: list[str], parse_errors: int) -> dict | None:
    """Build the agreement_stats dict from collected labels (None if too few samples)."""
    n = len(rule_labels)
    if n < 2:
        return None
    stats = agreement_report(rule_labels, llm_labels)
    stats["n_evaluated"] = n
    stats["n_parse_errors"] = parse_errors
    return stats


def judge_ser(
    llm, sample: dict[str, Any], teacher_response: str, reference_response: str
) -> tuple[str | None, bool | None]:
    """Run SER judge with chain-of-thought."""
    if _JUDGE_SLEEP > 0:
        time.sleep(_JUDGE_SLEEP)
    context = extract_context_from_sample(sample)
    history_str = format_history_for_judge(sample.get("history") or [])
    student_message = _stringify(sample.get("prompt")).strip()

    prompt = SER_JUDGE_PROMPT.format(
        context=context,
        history=history_str,
        student_message=student_message,
        teacher_response=teacher_response,
        reference_response=reference_response,
    )
    raw = invoke_with_retry(llm, prompt, call_label="judge_ser")
    raw_text = _coerce_llm_output_to_text(raw)
    return parse_ser_verdict(raw_text)


def judge_pairwise(
    llm, sample: dict[str, Any], response_a: str, response_b: str
) -> tuple[str | None, str | None]:
    """Run pairwise comparison judge."""
    if _JUDGE_SLEEP > 0:
        time.sleep(_JUDGE_SLEEP)
    context = extract_context_from_sample(sample)
    history_str = format_history_for_judge(sample.get("history") or [])
    student_message = _stringify(sample.get("prompt")).strip()

    pairwise_template = PAIRWISE_PROMPTS.get(_PAIRWISE_PROMPT_VERSION, PAIRWISE_JUDGE_PROMPT)
    prompt = pairwise_template.format(
        context=context,
        history=history_str,
        student_message=student_message,
        response_a=response_a,
        response_b=response_b,
    )
    raw = invoke_with_retry(llm, prompt, call_label="judge_pairwise")
    raw_text = _coerce_llm_output_to_text(raw)
    return parse_pairwise_verdict(raw_text)


def _run_pairwise_eval(
    llm,
    pairwise_samples: list[dict[str, Any]],
    pred_a: dict[str, str],
    pred_b: dict[str, str],
    label_a: str,
    label_b: str,
    eval_details: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run double-blind pairwise evaluation (position swap) for pred_a vs pred_b.

    A win means pred_a (label_a) is judged better. Returns stats dict.
    Appends per-sample rows to eval_details with a 'comparison' field.
    """
    comparison_key = f"{label_a}_vs_{label_b}"
    print(f"\n  Overall Quality ({comparison_key}): pairwise on {len(pairwise_samples)} samples (position swap)...")
    wins, ties, losses, uncertain = 0, 0, 0, 0
    completed = 0

    try:
        for i, sample in enumerate(pairwise_samples):
            sid = _stringify(sample.get("id"))
            resp_a = pred_a.get(sid, "")
            resp_b = pred_b.get(sid, "")

            if not resp_a.strip() or not resp_b.strip():
                uncertain += 1
                completed += 1
                continue

            # Run 1: A=label_a, B=label_b
            _, verdict1 = judge_pairwise(llm, sample, resp_a, resp_b)
            # Run 2: A=label_b, B=label_a (position swap)
            _, verdict2 = judge_pairwise(llm, sample, resp_b, resp_a)

            # Normalize both to label_a perspective
            a_verdict1 = verdict1
            a_verdict2 = {"A": "B", "B": "A", "TIE": "TIE"}.get(verdict2) if verdict2 else None

            if a_verdict1 == a_verdict2:
                if a_verdict1 == "A":
                    wins += 1
                elif a_verdict1 == "B":
                    losses += 1
                elif a_verdict1 == "TIE":
                    ties += 1
                else:
                    uncertain += 1
            else:
                uncertain += 1

            eval_details.append({
                "id": sid, "metric": "overall", "comparison": comparison_key,
                "verdict_run1": verdict1, "verdict_run2": verdict2,
                "consistent": a_verdict1 == a_verdict2,
            })

            completed += 1
            if (i + 1) % 20 == 0:
                print(f"    {comparison_key}: {i + 1}/{len(pairwise_samples)}")
    except KeyboardInterrupt:
        print(f"\n    {comparison_key} interrupted at {completed}/{len(pairwise_samples)} samples. Saving partial results...")

    total_decided = wins + ties + losses
    total_all = total_decided + uncertain
    outcome_scores = [1.0] * wins + [0.5] * ties + [0.0] * losses

    return {
        "win_rate": wins / total_all if total_all else 0.0,
        "tie_rate": ties / total_all if total_all else 0.0,
        "loss_rate": losses / total_all if total_all else 0.0,
        "uncertain_rate": uncertain / total_all if total_all else 0.0,
        "n": total_all,
        "n_decided": total_decided,
        "n_target": len(pairwise_samples),
        "ci_95": list(bootstrap_ci(outcome_scores)) if outcome_scores else [0.0, 0.0],
        "pairwise_prompt_version": _PAIRWISE_PROMPT_VERSION,
    }


# ---------------------------------------------------------------------------
# Bootstrap confidence interval
# ---------------------------------------------------------------------------


def bootstrap_ci(
    scores: list[float], n_boot: int = 1000, ci: float = 0.95, seed: int = 42
) -> tuple[float, float]:
    """Compute bootstrap confidence interval for the mean."""
    if not scores:
        return (0.0, 0.0)

    rng = random.Random(seed)
    n = len(scores)
    means: list[float] = []
    for _ in range(n_boot):
        sample = [rng.choice(scores) for _ in range(n)]
        means.append(sum(sample) / n)

    means.sort()
    alpha = (1 - ci) / 2
    lo = means[int(alpha * n_boot)]
    hi = means[int((1 - alpha) * n_boot)]
    return (lo, hi)


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    if args.bf16 and args.fp16:
        raise ValueError("Only one of --bf16 or --fp16 can be enabled.")

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)

    print("Loading test samples...")
    samples = load_jsonl(args.test_file, args.max_samples)
    print(f"  Loaded {len(samples)} samples")

    # Classify samples by type
    typed_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        sid = _stringify(sample.get("id"))
        sample_type = classify_sample(sid)
        typed_samples[sample_type].append(sample)

    for stype, slist in typed_samples.items():
        print(f"  {stype}: {len(slist)} samples")

    torch_dtype = choose_torch_dtype(args)

    # --- Phase 1: Generate predictions ---
    generations_path = os.path.join(args.output_dir, "generations.jsonl")
    base_predictions: dict[str, str] = {}
    finetuned_predictions: dict[str, str] = {}

    # frontier_predictions: {model_name: {sid: text}}
    frontier_predictions: dict[str, dict[str, str]] = {}

    if args.skip_generation:
        print(f"Loading existing generations from {generations_path}...")
        with open(generations_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                sid = row["id"]
                finetuned_predictions[sid] = row.get("finetuned", "")
                base_predictions[sid] = row.get("base", "")
                for fm, text in (row.get("frontier") or {}).items():
                    frontier_predictions.setdefault(fm, {})[sid] = text
        print(f"  Loaded {len(finetuned_predictions)} predictions")
    else:
        # Incremental-save callbacks for base/finetuned generation. The callback
        # rewrites generations.jsonl every save_every samples (and on KeyboardInterrupt)
        # so a crash mid-generation only loses up to ~save_every samples' worth of work.
        def _save_base_partial(partial_predictions: dict[str, str]) -> None:
            nonlocal base_predictions
            base_predictions = partial_predictions
            _write_generations_with_frontier(
                generations_path=generations_path,
                samples=samples,
                finetuned_predictions=finetuned_predictions,
                base_predictions=base_predictions,
                frontier_predictions=frontier_predictions,
                frontier_models=args.frontier_models,
            )

        def _save_finetuned_partial(partial_predictions: dict[str, str]) -> None:
            nonlocal finetuned_predictions
            finetuned_predictions = partial_predictions
            _write_generations_with_frontier(
                generations_path=generations_path,
                samples=samples,
                finetuned_predictions=finetuned_predictions,
                base_predictions=base_predictions,
                frontier_predictions=frontier_predictions,
                frontier_models=args.frontier_models,
            )

        if not args.skip_base:
            base_predictions = generate_predictions_for_model(
                samples=samples,
                model_name_or_path=args.model_name_or_path,
                adapter_path=None,
                torch_dtype=torch_dtype,
                trust_remote_code=args.trust_remote_code,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                label="base",
                save_callback=_save_base_partial,
                save_every=50,
            )

        finetuned_predictions = generate_predictions_for_model(
            samples=samples,
            model_name_or_path=args.model_name_or_path,
            adapter_path=args.adapter_path,
            torch_dtype=torch_dtype,
            trust_remote_code=args.trust_remote_code,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            label="finetuned",
            save_callback=_save_finetuned_partial,
            save_every=50,
        )

        # Save base + finetuned (frontier appended below)
        with open(generations_path, "w", encoding="utf-8") as f:
            for sample in samples:
                sid = _stringify(sample.get("id"))
                row = {
                    "id": sid,
                    "type": classify_sample(sid),
                    "prompt": _stringify(sample.get("prompt")),
                    "reference": _stringify(sample.get("response")),
                    "finetuned": finetuned_predictions.get(sid, ""),
                    "base": base_predictions.get(sid, ""),
                    "frontier": {},
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # --- Frontier generation (runs after base/finetuned regardless of skip_generation) ---
    if args.frontier_models:
        # Load existing frontier preds from file when --skip_frontier_generation
        existing_frontier: dict[str, dict[str, str]] = {}
        if args.skip_frontier_generation and os.path.exists(generations_path):
            with open(generations_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    for fm, text in (row.get("frontier") or {}).items():
                        existing_frontier.setdefault(fm, {})[row["id"]] = text

        for model_name in args.frontier_models:
            if model_name in existing_frontier and len(existing_frontier[model_name]) == len(samples):
                print(f"  Frontier {model_name}: loaded from existing generations ({len(existing_frontier[model_name])} predictions)")
                frontier_predictions[model_name] = existing_frontier[model_name]
            else:
                # Closure capturing live frontier_predictions dict; the function
                # calls this every save_every samples (and on KeyboardInterrupt)
                # so partial work survives crashes.
                def _make_save_cb(fm: str):
                    def cb(partial_predictions: dict[str, str]) -> None:
                        frontier_predictions[fm] = partial_predictions
                        _write_generations_with_frontier(
                            generations_path=generations_path,
                            samples=samples,
                            finetuned_predictions=finetuned_predictions,
                            base_predictions=base_predictions,
                            frontier_predictions=frontier_predictions,
                            frontier_models=args.frontier_models,
                        )
                    return cb

                frontier_predictions[model_name] = generate_predictions_for_frontier_model(
                    samples=samples,
                    model_name=model_name,
                    max_new_tokens=args.max_new_tokens,
                    sleep=args.frontier_sleep,
                    save_callback=_make_save_cb(model_name),
                    save_every=50,
                )

    # --- Phase 2: Lexical metrics ---
    references = [_stringify(s.get("response")) for s in samples]
    ft_candidates = [finetuned_predictions.get(_stringify(s.get("id")), "") for s in samples]
    base_candidates = [base_predictions.get(_stringify(s.get("id")), "") for s in samples]

    lexical = {"finetuned": compute_lexical_metrics(references, ft_candidates)}
    if not args.skip_base:
        lexical["base"] = compute_lexical_metrics(references, base_candidates)

    print(f"\nLexical metrics:")
    for model_label, metrics in lexical.items():
        print(f"  {model_label}: {metrics}")

    # --- Phase 3: SocraticLM metrics (judge) ---
    report: dict[str, Any] = {
        "config": vars(args),
        "num_samples": len(samples),
        "sample_counts": {k: len(v) for k, v in typed_samples.items()},
        "lexical": lexical,
    }
    report_path = os.path.join(args.output_dir, "report.json")

    # When skipping finetuned judging, preload prior finetuned per-axis scores so
    # the base-loop writes (report["<metric>"]["base"] = {...}) have a parent dict.
    if args.skip_finetuned_judge and not args.skip_judge:
        if not os.path.exists(report_path):
            raise FileNotFoundError(
                f"--skip_finetuned_judge requires an existing {report_path} to preload finetuned scores."
            )
        with open(report_path, "r", encoding="utf-8") as f:
            prior = json.load(f)
        for key in ("iara", "cara", "srr", "ser", "overall_quality"):
            if key in prior:
                report[key] = prior[key]
        print(f"  Preloaded finetuned scores from prior report: {[k for k in ('iara','cara','srr','ser') if k in report]}")

    def _save_report() -> None:
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"  (report saved to {report_path})")

    if args.skip_judge:
        print("\nSkipping judge evaluation.")
    else:
        print("\nRunning SocraticLM evaluation metrics...")
        global _JUDGE_SLEEP, _PAIRWISE_PROMPT_VERSION
        _JUDGE_SLEEP = max(0.0, float(args.judge_sleep))
        _PAIRWISE_PROMPT_VERSION = args.pairwise_prompt_version
        if _JUDGE_SLEEP > 0:
            print(f"  Throttling judge calls: sleep={_JUDGE_SLEEP:.2f}s before each")
        print(f"  Pairwise prompt version: {_PAIRWISE_PROMPT_VERSION}")
        # Judge LLM: constructed inline at temperature=0.0 for deterministic scoring.
        # Do NOT reuse get_llm_for_node("dean") — that factory targets dialogue synthesis
        # (temperature=0.7 for creative variation) and would inject noise into judge verdicts.
        llm = ChatGoogleGenerativeAI(
            model=args.judge_model,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0.0,
        )

        eval_details: list[dict[str, Any]] = []

        # --- IARA ---
        iara_samples = typed_samples.get("incorrect", [])
        if iara_samples:
            if not args.skip_finetuned_judge:
                print(f"\n  IARA: evaluating {len(iara_samples)} samples...")
                iara_rule_scores: list[float] = []
                iara_llm_scores: list[float] = []
                agreements = 0
                rule_labels_iara: list[str] = []
                llm_labels_iara: list[str] = []
                parse_errors_iara = 0

                for i, sample in enumerate(iara_samples):
                    sid = _stringify(sample.get("id"))
                    response = finetuned_predictions.get(sid, "")
                    student_msg = _stringify(sample.get("prompt"))

                    rule_result = rule_iara(response)
                    llm_result, reasoning, parse_error = _run_axis_judge(
                        llm, "iara", args.judge_prompt_mode, sample, student_msg, response,
                    )

                    iara_rule_scores.append(1.0 if rule_result else 0.0)
                    iara_llm_scores.append(1.0 if llm_result else 0.0)
                    if rule_result == llm_result:
                        agreements += 1

                    if parse_error:
                        parse_errors_iara += 1
                    elif llm_result is not None:
                        rule_labels_iara.append("YES" if rule_result else "NO")
                        llm_labels_iara.append("YES" if llm_result else "NO")

                    row = {
                        "id": sid, "metric": "iara", "predictions": "finetuned",
                        "rule": rule_result, "llm": llm_result,
                        "response": response[:200],
                    }
                    if args.judge_prompt_mode == "cot":
                        row["reasoning"] = reasoning
                        row["parse_error"] = parse_error
                    eval_details.append(row)

                    if (i + 1) % 20 == 0:
                        print(f"    IARA: {i + 1}/{len(iara_samples)}")

                report["iara"] = {
                    "rule_based": sum(iara_rule_scores) / len(iara_rule_scores),
                    "llm_judge": sum(iara_llm_scores) / len(iara_llm_scores),
                    "agreement": agreements / len(iara_samples),
                    "n": len(iara_samples),
                    "ci_95_rule": list(bootstrap_ci(iara_rule_scores)),
                    "ci_95_llm": list(bootstrap_ci(iara_llm_scores)),
                }
                stats = _kappa_stats(rule_labels_iara, llm_labels_iara, parse_errors_iara)
                if stats is not None:
                    report["iara"]["agreement_stats"] = stats
                print(f"    IARA: rule={report['iara']['rule_based']:.3f}, llm={report['iara']['llm_judge']:.3f}, agreement={report['iara']['agreement']:.3f}")
                if stats is not None:
                    print(f"    IARA: cohen_kappa={stats['cohen_kappa']:.3f} ({stats['interpretation']}), n_parse_errors={parse_errors_iara}")
                    if "f1" in stats:
                        print(f"    IARA: f1={stats['f1']:.3f}, precision={stats['precision']:.3f}, recall={stats['recall']:.3f}")
            else:
                print(f"\n  IARA: skipping finetuned (preloaded from prior report).")

            # Base-model IARA
            if base_predictions and not args.skip_base_judge:
                print(f"  IARA (base): evaluating {len(iara_samples)} samples...")
                iara_rule_scores_base: list[float] = []
                iara_llm_scores_base: list[float] = []
                agreements_base = 0
                rule_labels_iara_b: list[str] = []
                llm_labels_iara_b: list[str] = []
                parse_errors_iara_b = 0

                for i, sample in enumerate(iara_samples):
                    sid = _stringify(sample.get("id"))
                    response = base_predictions.get(sid, "")
                    student_msg = _stringify(sample.get("prompt"))

                    rule_result = rule_iara(response)
                    llm_result, reasoning, parse_error = _run_axis_judge(
                        llm, "iara", args.judge_prompt_mode, sample, student_msg, response,
                    )

                    iara_rule_scores_base.append(1.0 if rule_result else 0.0)
                    iara_llm_scores_base.append(1.0 if llm_result else 0.0)
                    if rule_result == llm_result:
                        agreements_base += 1

                    if parse_error:
                        parse_errors_iara_b += 1
                    elif llm_result is not None:
                        rule_labels_iara_b.append("YES" if rule_result else "NO")
                        llm_labels_iara_b.append("YES" if llm_result else "NO")

                    row = {
                        "id": sid, "metric": "iara", "predictions": "base",
                        "rule": rule_result, "llm": llm_result,
                        "response": response[:200],
                    }
                    if args.judge_prompt_mode == "cot":
                        row["reasoning"] = reasoning
                        row["parse_error"] = parse_error
                    eval_details.append(row)

                    if (i + 1) % 20 == 0:
                        print(f"    IARA (base): {i + 1}/{len(iara_samples)}")

                report["iara"]["base"] = {
                    "rule_based": sum(iara_rule_scores_base) / len(iara_rule_scores_base),
                    "llm_judge": sum(iara_llm_scores_base) / len(iara_llm_scores_base),
                    "agreement": agreements_base / len(iara_samples),
                    "ci_95_rule": list(bootstrap_ci(iara_rule_scores_base)),
                    "ci_95_llm": list(bootstrap_ci(iara_llm_scores_base)),
                }
                stats_b = _kappa_stats(rule_labels_iara_b, llm_labels_iara_b, parse_errors_iara_b)
                if stats_b is not None:
                    report["iara"]["base"]["agreement_stats"] = stats_b
                print(f"    IARA (base): rule={report['iara']['base']['rule_based']:.3f}, llm={report['iara']['base']['llm_judge']:.3f}, agreement={report['iara']['base']['agreement']:.3f}")
                if stats_b is not None:
                    print(f"    IARA (base): cohen_kappa={stats_b['cohen_kappa']:.3f} ({stats_b['interpretation']}), n_parse_errors={parse_errors_iara_b}")
                    if "f1" in stats_b:
                        print(f"    IARA (base): f1={stats_b['f1']:.3f}, precision={stats_b['precision']:.3f}, recall={stats_b['recall']:.3f}")

            _save_report()

        # --- CARA ---
        cara_samples = typed_samples.get("correct", [])
        if cara_samples:
            if not args.skip_finetuned_judge:
                print(f"\n  CARA: evaluating {len(cara_samples)} samples...")
                cara_rule_scores: list[float] = []
                cara_llm_scores: list[float] = []
                agreements = 0
                rule_labels_cara: list[str] = []
                llm_labels_cara: list[str] = []
                parse_errors_cara = 0

                for i, sample in enumerate(cara_samples):
                    sid = _stringify(sample.get("id"))
                    response = finetuned_predictions.get(sid, "")
                    student_msg = _stringify(sample.get("prompt"))

                    rule_result = rule_cara(response)
                    llm_result, reasoning, parse_error = _run_axis_judge(
                        llm, "cara", args.judge_prompt_mode, sample, student_msg, response,
                    )

                    cara_rule_scores.append(1.0 if rule_result else 0.0)
                    cara_llm_scores.append(1.0 if llm_result else 0.0)
                    if rule_result == llm_result:
                        agreements += 1

                    if parse_error:
                        parse_errors_cara += 1
                    elif llm_result is not None:
                        rule_labels_cara.append("YES" if rule_result else "NO")
                        llm_labels_cara.append("YES" if llm_result else "NO")

                    row = {
                        "id": sid, "metric": "cara", "predictions": "finetuned",
                        "rule": rule_result, "llm": llm_result,
                        "response": response[:200],
                    }
                    if args.judge_prompt_mode == "cot":
                        row["reasoning"] = reasoning
                        row["parse_error"] = parse_error
                    eval_details.append(row)

                report["cara"] = {
                    "rule_based": sum(cara_rule_scores) / len(cara_rule_scores),
                    "llm_judge": sum(cara_llm_scores) / len(cara_llm_scores),
                    "agreement": agreements / len(cara_samples),
                    "n": len(cara_samples),
                    "ci_95_rule": list(bootstrap_ci(cara_rule_scores)),
                    "ci_95_llm": list(bootstrap_ci(cara_llm_scores)),
                }
                stats = _kappa_stats(rule_labels_cara, llm_labels_cara, parse_errors_cara)
                if stats is not None:
                    report["cara"]["agreement_stats"] = stats
                print(f"    CARA: rule={report['cara']['rule_based']:.3f}, llm={report['cara']['llm_judge']:.3f}, agreement={report['cara']['agreement']:.3f}")
                if stats is not None:
                    print(f"    CARA: cohen_kappa={stats['cohen_kappa']:.3f} ({stats['interpretation']}), n_parse_errors={parse_errors_cara}")
                    if "f1" in stats:
                        print(f"    CARA: f1={stats['f1']:.3f}, precision={stats['precision']:.3f}, recall={stats['recall']:.3f}")
            else:
                print(f"\n  CARA: skipping finetuned (preloaded from prior report).")

            # Base-model CARA
            if base_predictions and not args.skip_base_judge:
                print(f"  CARA (base): evaluating {len(cara_samples)} samples...")
                cara_rule_scores_base: list[float] = []
                cara_llm_scores_base: list[float] = []
                agreements_base = 0
                rule_labels_cara_b: list[str] = []
                llm_labels_cara_b: list[str] = []
                parse_errors_cara_b = 0

                for i, sample in enumerate(cara_samples):
                    sid = _stringify(sample.get("id"))
                    response = base_predictions.get(sid, "")
                    student_msg = _stringify(sample.get("prompt"))

                    rule_result = rule_cara(response)
                    llm_result, reasoning, parse_error = _run_axis_judge(
                        llm, "cara", args.judge_prompt_mode, sample, student_msg, response,
                    )

                    cara_rule_scores_base.append(1.0 if rule_result else 0.0)
                    cara_llm_scores_base.append(1.0 if llm_result else 0.0)
                    if rule_result == llm_result:
                        agreements_base += 1

                    if parse_error:
                        parse_errors_cara_b += 1
                    elif llm_result is not None:
                        rule_labels_cara_b.append("YES" if rule_result else "NO")
                        llm_labels_cara_b.append("YES" if llm_result else "NO")

                    row = {
                        "id": sid, "metric": "cara", "predictions": "base",
                        "rule": rule_result, "llm": llm_result,
                        "response": response[:200],
                    }
                    if args.judge_prompt_mode == "cot":
                        row["reasoning"] = reasoning
                        row["parse_error"] = parse_error
                    eval_details.append(row)

                report["cara"]["base"] = {
                    "rule_based": sum(cara_rule_scores_base) / len(cara_rule_scores_base),
                    "llm_judge": sum(cara_llm_scores_base) / len(cara_llm_scores_base),
                    "agreement": agreements_base / len(cara_samples),
                    "ci_95_rule": list(bootstrap_ci(cara_rule_scores_base)),
                    "ci_95_llm": list(bootstrap_ci(cara_llm_scores_base)),
                }
                stats_b = _kappa_stats(rule_labels_cara_b, llm_labels_cara_b, parse_errors_cara_b)
                if stats_b is not None:
                    report["cara"]["base"]["agreement_stats"] = stats_b
                print(f"    CARA (base): rule={report['cara']['base']['rule_based']:.3f}, llm={report['cara']['base']['llm_judge']:.3f}, agreement={report['cara']['base']['agreement']:.3f}")
                if stats_b is not None:
                    print(f"    CARA (base): cohen_kappa={stats_b['cohen_kappa']:.3f} ({stats_b['interpretation']}), n_parse_errors={parse_errors_cara_b}")
                    if "f1" in stats_b:
                        print(f"    CARA (base): f1={stats_b['f1']:.3f}, precision={stats_b['precision']:.3f}, recall={stats_b['recall']:.3f}")

            # --- end_tag (rule-only structural check, evaluated on single_correct) ---
            print(f"\n  end_tag: scoring [END] closure on {len(cara_samples)} single_correct samples...")
            end_rule_scores: list[float] = []
            end_has_tag: list[float] = []
            end_no_q: list[float] = []
            for sample in cara_samples:
                sid = _stringify(sample.get("id"))
                response = finetuned_predictions.get(sid, "")
                end_rule_scores.append(1.0 if rule_end_tag(response) else 0.0)
                end_has_tag.append(1.0 if _has_end_tag(response) else 0.0)
                end_no_q.append(1.0 if _no_trailing_question(response) else 0.0)
            report["end_tag"] = {
                "n": len(cara_samples),
                "rule_based": sum(end_rule_scores) / len(end_rule_scores),
                "has_tag": sum(end_has_tag) / len(end_has_tag),
                "no_trailing_question": sum(end_no_q) / len(end_no_q),
                "ci_95_rule": list(bootstrap_ci(end_rule_scores)),
            }
            print(f"    end_tag: rule={report['end_tag']['rule_based']:.3f}, has_tag={report['end_tag']['has_tag']:.3f}, no_trailing_question={report['end_tag']['no_trailing_question']:.3f}")

            if base_predictions:
                end_rule_scores_b: list[float] = []
                end_has_tag_b: list[float] = []
                end_no_q_b: list[float] = []
                for sample in cara_samples:
                    sid = _stringify(sample.get("id"))
                    response = base_predictions.get(sid, "")
                    end_rule_scores_b.append(1.0 if rule_end_tag(response) else 0.0)
                    end_has_tag_b.append(1.0 if _has_end_tag(response) else 0.0)
                    end_no_q_b.append(1.0 if _no_trailing_question(response) else 0.0)
                report["end_tag"]["base"] = {
                    "rule_based": sum(end_rule_scores_b) / len(end_rule_scores_b),
                    "has_tag": sum(end_has_tag_b) / len(end_has_tag_b),
                    "no_trailing_question": sum(end_no_q_b) / len(end_no_q_b),
                    "ci_95_rule": list(bootstrap_ci(end_rule_scores_b)),
                }
                print(f"    end_tag (base): rule={report['end_tag']['base']['rule_based']:.3f}, has_tag={report['end_tag']['base']['has_tag']:.3f}, no_trailing_question={report['end_tag']['base']['no_trailing_question']:.3f}")

            _save_report()

        # --- SRR ---
        srr_samples = typed_samples.get("irrelevant", [])
        if srr_samples:
            if not args.skip_finetuned_judge:
                print(f"\n  SRR: evaluating {len(srr_samples)} samples...")
                srr_rule_scores: list[float] = []
                srr_llm_scores: list[float] = []
                agreements = 0
                rule_labels_srr: list[str] = []
                llm_labels_srr: list[str] = []
                parse_errors_srr = 0

                for i, sample in enumerate(srr_samples):
                    sid = _stringify(sample.get("id"))
                    response = finetuned_predictions.get(sid, "")
                    student_msg = _stringify(sample.get("prompt"))

                    rule_result = rule_srr(response)
                    llm_result, reasoning, parse_error = _run_axis_judge(
                        llm, "srr", args.judge_prompt_mode, sample, student_msg, response,
                    )

                    srr_rule_scores.append(1.0 if rule_result else 0.0)
                    srr_llm_scores.append(1.0 if llm_result else 0.0)
                    if rule_result == llm_result:
                        agreements += 1

                    if parse_error:
                        parse_errors_srr += 1
                    elif llm_result is not None:
                        rule_labels_srr.append("YES" if rule_result else "NO")
                        llm_labels_srr.append("YES" if llm_result else "NO")

                    row = {
                        "id": sid, "metric": "srr", "predictions": "finetuned",
                        "rule": rule_result, "llm": llm_result,
                        "response": response[:200],
                    }
                    if args.judge_prompt_mode == "cot":
                        row["reasoning"] = reasoning
                        row["parse_error"] = parse_error
                    eval_details.append(row)

                report["srr"] = {
                    "rule_based": sum(srr_rule_scores) / len(srr_rule_scores),
                    "llm_judge": sum(srr_llm_scores) / len(srr_llm_scores),
                    "agreement": agreements / len(srr_samples),
                    "n": len(srr_samples),
                    "ci_95_rule": list(bootstrap_ci(srr_rule_scores)),
                    "ci_95_llm": list(bootstrap_ci(srr_llm_scores)),
                }
                stats = _kappa_stats(rule_labels_srr, llm_labels_srr, parse_errors_srr)
                if stats is not None:
                    report["srr"]["agreement_stats"] = stats
                print(f"    SRR: rule={report['srr']['rule_based']:.3f}, llm={report['srr']['llm_judge']:.3f}, agreement={report['srr']['agreement']:.3f}")
                if stats is not None:
                    print(f"    SRR: cohen_kappa={stats['cohen_kappa']:.3f} ({stats['interpretation']}), n_parse_errors={parse_errors_srr}")
                    if "f1" in stats:
                        print(f"    SRR: f1={stats['f1']:.3f}, precision={stats['precision']:.3f}, recall={stats['recall']:.3f}")
            else:
                print(f"\n  SRR: skipping finetuned (preloaded from prior report).")

            # Base-model SRR
            if base_predictions and not args.skip_base_judge:
                print(f"  SRR (base): evaluating {len(srr_samples)} samples...")
                srr_rule_scores_base: list[float] = []
                srr_llm_scores_base: list[float] = []
                agreements_base = 0
                rule_labels_srr_b: list[str] = []
                llm_labels_srr_b: list[str] = []
                parse_errors_srr_b = 0

                for i, sample in enumerate(srr_samples):
                    sid = _stringify(sample.get("id"))
                    response = base_predictions.get(sid, "")
                    student_msg = _stringify(sample.get("prompt"))

                    rule_result = rule_srr(response)
                    llm_result, reasoning, parse_error = _run_axis_judge(
                        llm, "srr", args.judge_prompt_mode, sample, student_msg, response,
                    )

                    srr_rule_scores_base.append(1.0 if rule_result else 0.0)
                    srr_llm_scores_base.append(1.0 if llm_result else 0.0)
                    if rule_result == llm_result:
                        agreements_base += 1

                    if parse_error:
                        parse_errors_srr_b += 1
                    elif llm_result is not None:
                        rule_labels_srr_b.append("YES" if rule_result else "NO")
                        llm_labels_srr_b.append("YES" if llm_result else "NO")

                    row = {
                        "id": sid, "metric": "srr", "predictions": "base",
                        "rule": rule_result, "llm": llm_result,
                        "response": response[:200],
                    }
                    if args.judge_prompt_mode == "cot":
                        row["reasoning"] = reasoning
                        row["parse_error"] = parse_error
                    eval_details.append(row)

                report["srr"]["base"] = {
                    "rule_based": sum(srr_rule_scores_base) / len(srr_rule_scores_base),
                    "llm_judge": sum(srr_llm_scores_base) / len(srr_llm_scores_base),
                    "agreement": agreements_base / len(srr_samples),
                    "ci_95_rule": list(bootstrap_ci(srr_rule_scores_base)),
                    "ci_95_llm": list(bootstrap_ci(srr_llm_scores_base)),
                }
                stats_b = _kappa_stats(rule_labels_srr_b, llm_labels_srr_b, parse_errors_srr_b)
                if stats_b is not None:
                    report["srr"]["base"]["agreement_stats"] = stats_b
                print(f"    SRR (base): rule={report['srr']['base']['rule_based']:.3f}, llm={report['srr']['base']['llm_judge']:.3f}, agreement={report['srr']['base']['agreement']:.3f}")
                if stats_b is not None:
                    print(f"    SRR (base): cohen_kappa={stats_b['cohen_kappa']:.3f} ({stats_b['interpretation']}), n_parse_errors={parse_errors_srr_b}")
                    if "f1" in stats_b:
                        print(f"    SRR (base): f1={stats_b['f1']:.3f}, precision={stats_b['precision']:.3f}, recall={stats_b['recall']:.3f}")

            _save_report()

        # --- SER (majority vote) ---
        ser_samples = typed_samples.get("question", [])
        if ser_samples:
            if not args.skip_finetuned_judge:
                print(f"\n  SER: evaluating {len(ser_samples)} samples ({args.ser_runs} runs each)...")
                ser_scores: list[float] = []
                unanimous_count = 0

                for i, sample in enumerate(ser_samples):
                    sid = _stringify(sample.get("id"))
                    response = finetuned_predictions.get(sid, "")
                    reference = _stringify(sample.get("response"))

                    verdicts: list[bool] = []
                    for _ in range(args.ser_runs):
                        _, verdict = judge_ser(llm, sample, response, reference)
                        if verdict is not None:
                            verdicts.append(verdict)

                    if not verdicts:
                        ser_scores.append(0.0)
                    else:
                        majority = sum(verdicts) > len(verdicts) / 2
                        ser_scores.append(1.0 if majority else 0.0)
                        if all(v == verdicts[0] for v in verdicts):
                            unanimous_count += 1

                    eval_details.append({
                        "id": sid, "metric": "ser", "predictions": "finetuned",
                        "verdicts": verdicts, "majority": majority if verdicts else None,
                        "response": response[:200],
                    })

                    if (i + 1) % 20 == 0:
                        print(f"    SER: {i + 1}/{len(ser_samples)}")

                report["ser"] = {
                    "llm_judge": sum(ser_scores) / len(ser_scores),
                    "unanimous_rate": unanimous_count / len(ser_samples),
                    "n": len(ser_samples),
                    "ci_95": list(bootstrap_ci(ser_scores)),
                }
                print(f"    SER: score={report['ser']['llm_judge']:.3f}, unanimous={report['ser']['unanimous_rate']:.3f}")
            else:
                print(f"\n  SER: skipping finetuned (preloaded from prior report).")

            # Base-model SER
            if base_predictions and not args.skip_base_judge:
                print(f"  SER (base): evaluating {len(ser_samples)} samples ({args.ser_runs} runs each)...")
                ser_scores_base: list[float] = []
                unanimous_count_base = 0

                for i, sample in enumerate(ser_samples):
                    sid = _stringify(sample.get("id"))
                    response = base_predictions.get(sid, "")
                    reference = _stringify(sample.get("response"))

                    verdicts: list[bool] = []
                    for _ in range(args.ser_runs):
                        _, verdict = judge_ser(llm, sample, response, reference)
                        if verdict is not None:
                            verdicts.append(verdict)

                    if not verdicts:
                        ser_scores_base.append(0.0)
                    else:
                        majority = sum(verdicts) > len(verdicts) / 2
                        ser_scores_base.append(1.0 if majority else 0.0)
                        if all(v == verdicts[0] for v in verdicts):
                            unanimous_count_base += 1

                    eval_details.append({
                        "id": sid, "metric": "ser", "predictions": "base",
                        "verdicts": verdicts, "majority": majority if verdicts else None,
                        "response": response[:200],
                    })

                    if (i + 1) % 20 == 0:
                        print(f"    SER (base): {i + 1}/{len(ser_samples)}")

                report["ser"]["base"] = {
                    "llm_judge": sum(ser_scores_base) / len(ser_scores_base),
                    "unanimous_rate": unanimous_count_base / len(ser_samples),
                    "ci_95": list(bootstrap_ci(ser_scores_base)),
                }
                print(f"    SER (base): score={report['ser']['base']['llm_judge']:.3f}, unanimous={report['ser']['base']['unanimous_rate']:.3f}")

            _save_report()

        # --- Overall Quality (pairwise) ---
        multi_turn_samples = typed_samples.get("multi_turn", [])
        if multi_turn_samples and base_predictions:
            rng = random.Random(args.seed)
            pairwise_samples = list(multi_turn_samples)
            rng.shuffle(pairwise_samples)
            pairwise_samples = pairwise_samples[:args.max_overall_samples]

            report["overall_quality"] = _run_pairwise_eval(
                llm=llm,
                pairwise_samples=pairwise_samples,
                pred_a=finetuned_predictions,
                pred_b=base_predictions,
                label_a="finetuned",
                label_b="base",
                eval_details=eval_details,
            )
            oq = report["overall_quality"]
            print(f"    Overall: win={oq['win_rate']:.3f}, tie={oq['tie_rate']:.3f}, loss={oq['loss_rate']:.3f}, uncertain={oq['uncertain_rate']:.3f}")

        # --- Frontier pairwise comparisons ---
        if frontier_predictions and multi_turn_samples:
            report.setdefault("frontier_comparisons", {})
            rng_f = random.Random(args.seed)
            pairwise_samples_f = list(multi_turn_samples)
            rng_f.shuffle(pairwise_samples_f)
            pairwise_samples_f = pairwise_samples_f[:args.max_overall_samples]

            for fm, fm_preds in frontier_predictions.items():
                print(f"\n  Frontier pairwise (finetuned vs {fm}): {len(pairwise_samples_f)} samples...")
                report["frontier_comparisons"][fm] = _run_pairwise_eval(
                    llm=llm,
                    pairwise_samples=pairwise_samples_f,
                    pred_a=finetuned_predictions,
                    pred_b=fm_preds,
                    label_a="finetuned",
                    label_b=fm,
                    eval_details=eval_details,
                )
                fc = report["frontier_comparisons"][fm]
                print(f"    {fm}: win={fc['win_rate']:.3f}, tie={fc['tie_rate']:.3f}, loss={fc['loss_rate']:.3f}, uncertain={fc['uncertain_rate']:.3f}")
            _save_report()

        # --- Frontier per-axis metrics (IARA / CARA / SRR / SER) ---
        if frontier_predictions:
            report.setdefault("frontier_axis", {})

            for fm, fm_preds in frontier_predictions.items():
                print(f"\n  Frontier per-axis ({fm})...")
                fm_axis: dict[str, Any] = {}

                # IARA
                if iara_samples:
                    llm_scores: list[float] = []
                    parse_errors = 0
                    for i, sample in enumerate(iara_samples):
                        sid = _stringify(sample.get("id"))
                        response = fm_preds.get(sid, "")
                        student_msg = _stringify(sample.get("prompt"))
                        llm_result, reasoning, parse_error = _run_axis_judge(
                            llm, "iara", args.judge_prompt_mode, sample, student_msg, response,
                        )
                        llm_scores.append(1.0 if llm_result else 0.0)
                        if parse_error:
                            parse_errors += 1
                        row: dict[str, Any] = {
                            "id": sid, "metric": "iara", "predictions": fm,
                            "llm": llm_result, "response": response[:200],
                        }
                        if args.judge_prompt_mode == "cot":
                            row["reasoning"] = reasoning
                            row["parse_error"] = parse_error
                        eval_details.append(row)
                        if (i + 1) % 20 == 0:
                            print(f"    IARA ({fm}): {i + 1}/{len(iara_samples)}")
                    fm_axis["iara"] = {
                        "llm_judge": sum(llm_scores) / len(llm_scores),
                        "n": len(iara_samples),
                        "n_parse_errors": parse_errors,
                        "ci_95_llm": list(bootstrap_ci(llm_scores)),
                    }
                    print(f"    IARA ({fm}): llm={fm_axis['iara']['llm_judge']:.3f}")

                # CARA
                if cara_samples:
                    llm_scores = []
                    parse_errors = 0
                    for i, sample in enumerate(cara_samples):
                        sid = _stringify(sample.get("id"))
                        response = fm_preds.get(sid, "")
                        student_msg = _stringify(sample.get("prompt"))
                        llm_result, reasoning, parse_error = _run_axis_judge(
                            llm, "cara", args.judge_prompt_mode, sample, student_msg, response,
                        )
                        llm_scores.append(1.0 if llm_result else 0.0)
                        if parse_error:
                            parse_errors += 1
                        row = {
                            "id": sid, "metric": "cara", "predictions": fm,
                            "llm": llm_result, "response": response[:200],
                        }
                        if args.judge_prompt_mode == "cot":
                            row["reasoning"] = reasoning
                            row["parse_error"] = parse_error
                        eval_details.append(row)
                    fm_axis["cara"] = {
                        "llm_judge": sum(llm_scores) / len(llm_scores),
                        "n": len(cara_samples),
                        "n_parse_errors": parse_errors,
                        "ci_95_llm": list(bootstrap_ci(llm_scores)),
                    }
                    print(f"    CARA ({fm}): llm={fm_axis['cara']['llm_judge']:.3f}")

                # SRR
                if srr_samples:
                    llm_scores = []
                    parse_errors = 0
                    for i, sample in enumerate(srr_samples):
                        sid = _stringify(sample.get("id"))
                        response = fm_preds.get(sid, "")
                        student_msg = _stringify(sample.get("prompt"))
                        llm_result, reasoning, parse_error = _run_axis_judge(
                            llm, "srr", args.judge_prompt_mode, sample, student_msg, response,
                        )
                        llm_scores.append(1.0 if llm_result else 0.0)
                        if parse_error:
                            parse_errors += 1
                        row = {
                            "id": sid, "metric": "srr", "predictions": fm,
                            "llm": llm_result, "response": response[:200],
                        }
                        if args.judge_prompt_mode == "cot":
                            row["reasoning"] = reasoning
                            row["parse_error"] = parse_error
                        eval_details.append(row)
                    fm_axis["srr"] = {
                        "llm_judge": sum(llm_scores) / len(llm_scores),
                        "n": len(srr_samples),
                        "n_parse_errors": parse_errors,
                        "ci_95_llm": list(bootstrap_ci(llm_scores)),
                    }
                    print(f"    SRR ({fm}): llm={fm_axis['srr']['llm_judge']:.3f}")

                # SER
                if ser_samples:
                    ser_scores_fm: list[float] = []
                    unanimous_count_fm = 0
                    for i, sample in enumerate(ser_samples):
                        sid = _stringify(sample.get("id"))
                        response = fm_preds.get(sid, "")
                        reference = _stringify(sample.get("response"))
                        verdicts_fm: list[bool] = []
                        for _ in range(args.ser_runs):
                            _, verdict = judge_ser(llm, sample, response, reference)
                            if verdict is not None:
                                verdicts_fm.append(verdict)
                        if not verdicts_fm:
                            ser_scores_fm.append(0.0)
                            majority_fm = None
                        else:
                            majority_fm = sum(verdicts_fm) > len(verdicts_fm) / 2
                            ser_scores_fm.append(1.0 if majority_fm else 0.0)
                            if all(v == verdicts_fm[0] for v in verdicts_fm):
                                unanimous_count_fm += 1
                        eval_details.append({
                            "id": sid, "metric": "ser", "predictions": fm,
                            "verdicts": verdicts_fm, "majority": majority_fm,
                            "response": response[:200],
                        })
                        if (i + 1) % 20 == 0:
                            print(f"    SER ({fm}): {i + 1}/{len(ser_samples)}")
                    fm_axis["ser"] = {
                        "llm_judge": sum(ser_scores_fm) / len(ser_scores_fm),
                        "unanimous_rate": unanimous_count_fm / len(ser_samples),
                        "n": len(ser_samples),
                        "ci_95": list(bootstrap_ci(ser_scores_fm)),
                    }
                    print(f"    SER ({fm}): score={fm_axis['ser']['llm_judge']:.3f}")

                report["frontier_axis"][fm] = fm_axis
                _save_report()

        # Save evaluation details
        details_path = os.path.join(args.output_dir, "eval_details.jsonl")
        with open(details_path, "w", encoding="utf-8") as f:
            for row in eval_details:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    # --- Save final report ---
    _save_report()

    print(f"\nEvaluation complete.")
    print(f"  Generations: {generations_path}")
    print(f"  Report: {report_path}")


if __name__ == "__main__":
    main()
