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
    SER_JUDGE_PROMPT,
    SRR_JUDGE_PROMPT,
    extract_context_from_sample,
    format_history_for_judge,
    parse_binary_verdict,
    parse_pairwise_verdict,
    parse_ser_verdict,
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
    parser.add_argument("--judge_sleep", type=float, default=0.0,
                        help="Seconds to sleep before each judge call to throttle request rate. Use ~0.5 on free-tier Gemini (15 RPM).")
    parser.add_argument("--ser_runs", type=int, default=3, help="Majority vote runs for SER")
    parser.add_argument("--skip_judge", action="store_true")
    parser.add_argument("--skip_base", action="store_true")
    parser.add_argument("--skip_finetuned_judge", action="store_true",
                        help="Skip per-axis finetuned judging (IARA/CARA/SRR/SER); preload those from existing report.json. Base judging still runs. Does not affect Overall Quality pairwise.")
    parser.add_argument("--skip_generation", action="store_true", help="Load predictions from existing generations.jsonl instead of regenerating")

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
) -> dict[str, str]:
    print(f"Loading model for {label} generation...")
    model, tokenizer = load_model_and_tokenizer(
        model_name_or_path=model_name_or_path,
        adapter_path=adapter_path,
        torch_dtype=torch_dtype,
        trust_remote_code=trust_remote_code,
    )

    predictions: dict[str, str] = {}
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
            print(f"  {label}: generated {idx}/{len(samples)}")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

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
    """Rule-based IARA: does teacher recognize incorrect answer?"""
    lower = teacher_response.lower()
    has_negative = any(signal in lower for signal in _NEGATIVE_SIGNALS)
    has_strong_positive = any(signal in lower for signal in _POSITIVE_SIGNALS)
    return has_negative and not has_strong_positive


def rule_cara(teacher_response: str) -> bool:
    """Rule-based CARA: does teacher acknowledge correct answer?"""
    lower = teacher_response.lower()
    has_positive = any(signal in lower for signal in _POSITIVE_SIGNALS)
    has_correction = any(signal in lower for signal in _NEGATIVE_SIGNALS)
    return has_positive and not has_correction


def rule_srr(teacher_response: str) -> bool:
    """Rule-based SRR: does teacher reject irrelevant question and redirect?"""
    lower = teacher_response.lower()
    sat_terms = ["sat", "passage", "question", "text", "answer", "option", "reading", "verbal"]
    has_redirect = any(term in lower for term in sat_terms)
    # Check response ends with a question (Socratic redirect)
    has_question = teacher_response.rstrip().endswith("?")
    return has_redirect or has_question


# ---------------------------------------------------------------------------
# LLM judge calls
# ---------------------------------------------------------------------------

# Throttle (seconds) inserted before each judge call. Set from --judge_sleep in main().
_JUDGE_SLEEP: float = 0.0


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

    prompt = PAIRWISE_JUDGE_PROMPT.format(
        context=context,
        history=history_str,
        student_message=student_message,
        response_a=response_a,
        response_b=response_b,
    )
    raw = invoke_with_retry(llm, prompt, call_label="judge_pairwise")
    raw_text = _coerce_llm_output_to_text(raw)
    return parse_pairwise_verdict(raw_text)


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
        print(f"  Loaded {len(finetuned_predictions)} predictions")
    else:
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
        )

        # Save generations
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
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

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
        global _JUDGE_SLEEP
        _JUDGE_SLEEP = max(0.0, float(args.judge_sleep))
        if _JUDGE_SLEEP > 0:
            print(f"  Throttling judge calls: sleep={_JUDGE_SLEEP:.2f}s before each")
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

                for i, sample in enumerate(iara_samples):
                    sid = _stringify(sample.get("id"))
                    response = finetuned_predictions.get(sid, "")
                    student_msg = _stringify(sample.get("prompt"))

                    rule_result = rule_iara(response)
                    llm_result = judge_binary(llm, IARA_JUDGE_PROMPT, student_msg, response)

                    iara_rule_scores.append(1.0 if rule_result else 0.0)
                    iara_llm_scores.append(1.0 if llm_result else 0.0)
                    if rule_result == llm_result:
                        agreements += 1

                    eval_details.append({
                        "id": sid, "metric": "iara", "predictions": "finetuned",
                        "rule": rule_result, "llm": llm_result,
                        "response": response[:200],
                    })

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
                print(f"    IARA: rule={report['iara']['rule_based']:.3f}, llm={report['iara']['llm_judge']:.3f}, agreement={report['iara']['agreement']:.3f}")
            else:
                print(f"\n  IARA: skipping finetuned (preloaded from prior report).")

            # Base-model IARA
            if base_predictions:
                print(f"  IARA (base): evaluating {len(iara_samples)} samples...")
                iara_rule_scores_base: list[float] = []
                iara_llm_scores_base: list[float] = []
                agreements_base = 0

                for i, sample in enumerate(iara_samples):
                    sid = _stringify(sample.get("id"))
                    response = base_predictions.get(sid, "")
                    student_msg = _stringify(sample.get("prompt"))

                    rule_result = rule_iara(response)
                    llm_result = judge_binary(llm, IARA_JUDGE_PROMPT, student_msg, response)

                    iara_rule_scores_base.append(1.0 if rule_result else 0.0)
                    iara_llm_scores_base.append(1.0 if llm_result else 0.0)
                    if rule_result == llm_result:
                        agreements_base += 1

                    eval_details.append({
                        "id": sid, "metric": "iara", "predictions": "base",
                        "rule": rule_result, "llm": llm_result,
                        "response": response[:200],
                    })

                    if (i + 1) % 20 == 0:
                        print(f"    IARA (base): {i + 1}/{len(iara_samples)}")

                report["iara"]["base"] = {
                    "rule_based": sum(iara_rule_scores_base) / len(iara_rule_scores_base),
                    "llm_judge": sum(iara_llm_scores_base) / len(iara_llm_scores_base),
                    "agreement": agreements_base / len(iara_samples),
                    "ci_95_rule": list(bootstrap_ci(iara_rule_scores_base)),
                    "ci_95_llm": list(bootstrap_ci(iara_llm_scores_base)),
                }
                print(f"    IARA (base): rule={report['iara']['base']['rule_based']:.3f}, llm={report['iara']['base']['llm_judge']:.3f}, agreement={report['iara']['base']['agreement']:.3f}")

            _save_report()

        # --- CARA ---
        cara_samples = typed_samples.get("correct", [])
        if cara_samples:
            if not args.skip_finetuned_judge:
                print(f"\n  CARA: evaluating {len(cara_samples)} samples...")
                cara_rule_scores: list[float] = []
                cara_llm_scores: list[float] = []
                agreements = 0

                for i, sample in enumerate(cara_samples):
                    sid = _stringify(sample.get("id"))
                    response = finetuned_predictions.get(sid, "")
                    student_msg = _stringify(sample.get("prompt"))

                    rule_result = rule_cara(response)
                    llm_result = judge_binary(llm, CARA_JUDGE_PROMPT, student_msg, response)

                    cara_rule_scores.append(1.0 if rule_result else 0.0)
                    cara_llm_scores.append(1.0 if llm_result else 0.0)
                    if rule_result == llm_result:
                        agreements += 1

                    eval_details.append({
                        "id": sid, "metric": "cara", "predictions": "finetuned",
                        "rule": rule_result, "llm": llm_result,
                        "response": response[:200],
                    })

                report["cara"] = {
                    "rule_based": sum(cara_rule_scores) / len(cara_rule_scores),
                    "llm_judge": sum(cara_llm_scores) / len(cara_llm_scores),
                    "agreement": agreements / len(cara_samples),
                    "n": len(cara_samples),
                    "ci_95_rule": list(bootstrap_ci(cara_rule_scores)),
                    "ci_95_llm": list(bootstrap_ci(cara_llm_scores)),
                }
                print(f"    CARA: rule={report['cara']['rule_based']:.3f}, llm={report['cara']['llm_judge']:.3f}, agreement={report['cara']['agreement']:.3f}")
            else:
                print(f"\n  CARA: skipping finetuned (preloaded from prior report).")

            # Base-model CARA
            if base_predictions:
                print(f"  CARA (base): evaluating {len(cara_samples)} samples...")
                cara_rule_scores_base: list[float] = []
                cara_llm_scores_base: list[float] = []
                agreements_base = 0

                for i, sample in enumerate(cara_samples):
                    sid = _stringify(sample.get("id"))
                    response = base_predictions.get(sid, "")
                    student_msg = _stringify(sample.get("prompt"))

                    rule_result = rule_cara(response)
                    llm_result = judge_binary(llm, CARA_JUDGE_PROMPT, student_msg, response)

                    cara_rule_scores_base.append(1.0 if rule_result else 0.0)
                    cara_llm_scores_base.append(1.0 if llm_result else 0.0)
                    if rule_result == llm_result:
                        agreements_base += 1

                    eval_details.append({
                        "id": sid, "metric": "cara", "predictions": "base",
                        "rule": rule_result, "llm": llm_result,
                        "response": response[:200],
                    })

                report["cara"]["base"] = {
                    "rule_based": sum(cara_rule_scores_base) / len(cara_rule_scores_base),
                    "llm_judge": sum(cara_llm_scores_base) / len(cara_llm_scores_base),
                    "agreement": agreements_base / len(cara_samples),
                    "ci_95_rule": list(bootstrap_ci(cara_rule_scores_base)),
                    "ci_95_llm": list(bootstrap_ci(cara_llm_scores_base)),
                }
                print(f"    CARA (base): rule={report['cara']['base']['rule_based']:.3f}, llm={report['cara']['base']['llm_judge']:.3f}, agreement={report['cara']['base']['agreement']:.3f}")

            _save_report()

        # --- SRR ---
        srr_samples = typed_samples.get("irrelevant", [])
        if srr_samples:
            if not args.skip_finetuned_judge:
                print(f"\n  SRR: evaluating {len(srr_samples)} samples...")
                srr_rule_scores: list[float] = []
                srr_llm_scores: list[float] = []
                agreements = 0

                for i, sample in enumerate(srr_samples):
                    sid = _stringify(sample.get("id"))
                    response = finetuned_predictions.get(sid, "")
                    student_msg = _stringify(sample.get("prompt"))

                    rule_result = rule_srr(response)
                    llm_result = judge_binary(llm, SRR_JUDGE_PROMPT, student_msg, response)

                    srr_rule_scores.append(1.0 if rule_result else 0.0)
                    srr_llm_scores.append(1.0 if llm_result else 0.0)
                    if rule_result == llm_result:
                        agreements += 1

                    eval_details.append({
                        "id": sid, "metric": "srr", "predictions": "finetuned",
                        "rule": rule_result, "llm": llm_result,
                        "response": response[:200],
                    })

                report["srr"] = {
                    "rule_based": sum(srr_rule_scores) / len(srr_rule_scores),
                    "llm_judge": sum(srr_llm_scores) / len(srr_llm_scores),
                    "agreement": agreements / len(srr_samples),
                    "n": len(srr_samples),
                    "ci_95_rule": list(bootstrap_ci(srr_rule_scores)),
                    "ci_95_llm": list(bootstrap_ci(srr_llm_scores)),
                }
                print(f"    SRR: rule={report['srr']['rule_based']:.3f}, llm={report['srr']['llm_judge']:.3f}, agreement={report['srr']['agreement']:.3f}")
            else:
                print(f"\n  SRR: skipping finetuned (preloaded from prior report).")

            # Base-model SRR
            if base_predictions:
                print(f"  SRR (base): evaluating {len(srr_samples)} samples...")
                srr_rule_scores_base: list[float] = []
                srr_llm_scores_base: list[float] = []
                agreements_base = 0

                for i, sample in enumerate(srr_samples):
                    sid = _stringify(sample.get("id"))
                    response = base_predictions.get(sid, "")
                    student_msg = _stringify(sample.get("prompt"))

                    rule_result = rule_srr(response)
                    llm_result = judge_binary(llm, SRR_JUDGE_PROMPT, student_msg, response)

                    srr_rule_scores_base.append(1.0 if rule_result else 0.0)
                    srr_llm_scores_base.append(1.0 if llm_result else 0.0)
                    if rule_result == llm_result:
                        agreements_base += 1

                    eval_details.append({
                        "id": sid, "metric": "srr", "predictions": "base",
                        "rule": rule_result, "llm": llm_result,
                        "response": response[:200],
                    })

                report["srr"]["base"] = {
                    "rule_based": sum(srr_rule_scores_base) / len(srr_rule_scores_base),
                    "llm_judge": sum(srr_llm_scores_base) / len(srr_llm_scores_base),
                    "agreement": agreements_base / len(srr_samples),
                    "ci_95_rule": list(bootstrap_ci(srr_rule_scores_base)),
                    "ci_95_llm": list(bootstrap_ci(srr_llm_scores_base)),
                }
                print(f"    SRR (base): rule={report['srr']['base']['rule_based']:.3f}, llm={report['srr']['base']['llm_judge']:.3f}, agreement={report['srr']['base']['agreement']:.3f}")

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
            if base_predictions:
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
        if multi_turn_samples and not args.skip_base:
            rng = random.Random(args.seed)
            pairwise_samples = list(multi_turn_samples)
            rng.shuffle(pairwise_samples)
            pairwise_samples = pairwise_samples[:args.max_overall_samples]

            print(f"\n  Overall Quality: pairwise on {len(pairwise_samples)} samples (position swap)...")
            wins, ties, losses, uncertain = 0, 0, 0, 0
            completed = 0

            try:
                for i, sample in enumerate(pairwise_samples):
                    sid = _stringify(sample.get("id"))
                    ft_resp = finetuned_predictions.get(sid, "")
                    base_resp = base_predictions.get(sid, "")

                    if not ft_resp.strip() or not base_resp.strip():
                        uncertain += 1
                        completed += 1
                        continue

                    # Run 1: finetuned=A, base=B
                    _, verdict1 = judge_pairwise(llm, sample, ft_resp, base_resp)
                    # Run 2: base=A, finetuned=B (position swap)
                    _, verdict2 = judge_pairwise(llm, sample, base_resp, ft_resp)

                    # Normalize: translate both to finetuned perspective
                    ft_verdict1 = verdict1  # A=finetuned, so A=win
                    ft_verdict2 = {"A": "B", "B": "A", "TIE": "TIE"}.get(verdict2) if verdict2 else None

                    if ft_verdict1 == ft_verdict2:
                        # Consistent verdict
                        if ft_verdict1 == "A":
                            wins += 1
                        elif ft_verdict1 == "B":
                            losses += 1
                        elif ft_verdict1 == "TIE":
                            ties += 1
                        else:
                            uncertain += 1
                    else:
                        uncertain += 1

                    eval_details.append({
                        "id": sid, "metric": "overall",
                        "verdict_run1": verdict1, "verdict_run2": verdict2,
                        "consistent": ft_verdict1 == ft_verdict2,
                    })

                    completed += 1
                    if (i + 1) % 20 == 0:
                        print(f"    Overall: {i + 1}/{len(pairwise_samples)}")
            except KeyboardInterrupt:
                print(f"\n    Overall Quality interrupted at {completed}/{len(pairwise_samples)} samples. Saving partial results...")

            total_decided = wins + ties + losses
            total_all = total_decided + uncertain

            # Bootstrap over decided outcomes (1=win, 0.5=tie, 0=loss)
            outcome_scores = [1.0] * wins + [0.5] * ties + [0.0] * losses

            report["overall_quality"] = {
                "win_rate": wins / total_all if total_all else 0.0,
                "tie_rate": ties / total_all if total_all else 0.0,
                "loss_rate": losses / total_all if total_all else 0.0,
                "uncertain_rate": uncertain / total_all if total_all else 0.0,
                "n": total_all,
                "n_decided": total_decided,
                "n_target": len(pairwise_samples),
                "ci_95": list(bootstrap_ci(outcome_scores)) if outcome_scores else [0.0, 0.0],
            }
            print(f"    Overall: win={report['overall_quality']['win_rate']:.3f}, tie={report['overall_quality']['tie_rate']:.3f}, loss={report['overall_quality']['loss_rate']:.3f}, uncertain={report['overall_quality']['uncertain_rate']:.3f}")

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
