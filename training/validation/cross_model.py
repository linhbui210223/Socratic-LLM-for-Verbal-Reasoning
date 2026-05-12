"""Track C — cross-model convergent validation.

Re-judges a stratified random subsample of Flash judge calls with another
("frontier") model and reports Cohen's kappa vs. the Flash judge.

Supported frontier models: gemini-2.5-pro, gemini-2.5-flash, gemini-2.5-flash-lite,
claude-sonnet-4-6, claude-opus-4-7, gpt-4o, gpt-4o-mini.

Framing caveat (do NOT phrase as model equivalence in the thesis):
  ✗ "Flash performs as well as the frontier model."
  ✓ "A 10% stratified subsample re-judged by <frontier> shows pooled kappa = X
     against Flash, supporting the convergent validity of the Flash judge for
     this task."

When `--frontier_model gemini-*` is used, the validation is intra-family
(same vendor as the Flash judge). This still tests judge robustness across
capability tiers (Pro vs. Flash) but is a weaker convergent-validity claim
than a cross-vendor (e.g. Anthropic or OpenAI) frontier; document
accordingly in the thesis.

Input artifacts (produced by `training/evaluate.py`):
  - eval_details.jsonl   : Flash per-sample verdicts.
  - generations.jsonl    : full teacher responses + reference (for SER, pairwise).
  - <test_file>.jsonl    : full samples with `history` (needed to reconstruct
                           SAT context for multi-turn pairwise judging).

Outputs:
  - cross_model_verdicts.jsonl : one row per re-judged sample.
  - cross_model_summary.json   : per-metric + pooled kappa + cost estimate.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv

load_dotenv(Path(".env"))


def _env_float(name: str, default: float) -> float:
    try:
        v = os.getenv(name)
        return float(v) if v is not None else float(default)
    except Exception:
        return float(default)


_GEMINI_TIMEOUT_S = _env_float("DTS_GEMINI_TIMEOUT_S", 60.0)

from training.eval_prompts import (
    PAIRWISE_PROMPTS,
    SER_JUDGE_PROMPT,
    extract_context_from_sample,
    format_history_for_judge,
    parse_pairwise_verdict,
    parse_ser_verdict,
)

# Cross-model pairwise re-judging must use the same prompt version as the Flash
# headline run, otherwise disagreement reflects prompt differences rather than
# model differences. Headline runs are pinned to v2 (Socratic-discipline rubric).
PAIRWISE_JUDGE_PROMPT = PAIRWISE_PROMPTS["v2"]
from training.validation.agreement import agreement_report
from training.validation.prompts_structured import (
    cara_prompt_cot,
    iara_prompt_cot,
    parse_cot_verdict,
    srr_prompt_cot,
)

# --- Cost estimates (USD per 1M tokens). Approximate; for thesis-narrative use only. ---
_PRICING = {
    "gemini-2.5-pro":         {"input": 1.25, "output": 10.00},
    "gemini-2.5-flash":       {"input": 0.30, "output": 2.50},
    "gemini-2.5-flash-lite":  {"input": 0.10, "output": 0.40},
    "claude-sonnet-4-6":      {"input": 3.00, "output": 15.00},
    "claude-opus-4-7":        {"input": 15.00, "output": 75.00},
    "gpt-4o":                 {"input": 2.50, "output": 10.00},
    "gpt-4o-mini":            {"input": 0.15, "output": 0.60},
    "gpt-4.1":                {"input": 2.00, "output": 8.00},
    "gpt-4.1-mini":           {"input": 0.40, "output": 1.60},
    "gpt-4.1-nano":           {"input": 0.10, "output": 0.40},
}


# ---------------------------------------------------------------------------
# Vendor adapters
# ---------------------------------------------------------------------------

def make_frontier_caller(model_name: str) -> Callable[[str], tuple[str, int, int]]:
    """Returns prompt -> (raw_text, n_input_tokens, n_output_tokens).

    Token counts may be 0 if the SDK does not return usage; pricing then
    falls back to a char-based estimate.
    """
    if model_name.startswith("gemini-"):
        # Reuse the same SDK as evaluate.py (langchain-google-genai) for consistency.
        from langchain_google_genai import ChatGoogleGenerativeAI
        llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0.0,
            timeout=_GEMINI_TIMEOUT_S,
            max_retries=0,
        )

        def call(prompt: str) -> tuple[str, int, int]:
            resp = llm.invoke(prompt)
            content = getattr(resp, "content", resp)
            if isinstance(content, list):
                # Multi-part response (e.g. tool calls + text). Concatenate text parts.
                parts: list[str] = []
                for item in content:
                    if isinstance(item, str):
                        parts.append(item)
                    elif isinstance(item, dict):
                        t = item.get("text")
                        if isinstance(t, str):
                            parts.append(t)
                text = "\n".join(parts)
            else:
                text = str(content)
            # langchain-google-genai exposes usage via response_metadata or usage_metadata.
            usage = getattr(resp, "usage_metadata", None) or {}
            in_tok = usage.get("input_tokens", 0) if isinstance(usage, dict) else 0
            out_tok = usage.get("output_tokens", 0) if isinstance(usage, dict) else 0
            return (text, in_tok, out_tok)

        return call

    if model_name.startswith("claude-"):
        try:
            import anthropic
        except ImportError as e:
            raise RuntimeError("anthropic SDK not installed. Run: pip install anthropic") from e
        client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

        def call(prompt: str) -> tuple[str, int, int]:
            resp = client.messages.create(
                model=model_name,
                max_tokens=1024,
                temperature=0.0,
                messages=[{"role": "user", "content": prompt}],
            )
            text = "".join(getattr(b, "text", "") for b in resp.content)
            usage = getattr(resp, "usage", None)
            in_tok = getattr(usage, "input_tokens", 0) if usage else 0
            out_tok = getattr(usage, "output_tokens", 0) if usage else 0
            return (text, in_tok, out_tok)

        return call

    if model_name.startswith("gpt-"):
        try:
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError("openai SDK not installed. Run: pip install openai") from e
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        def call(prompt: str) -> tuple[str, int, int]:
            resp = client.chat.completions.create(
                model=model_name,
                temperature=0.0,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
            )
            text = resp.choices[0].message.content or ""
            usage = resp.usage
            return (text, usage.prompt_tokens if usage else 0, usage.completion_tokens if usage else 0)

        return call

    raise ValueError(
        f"unsupported frontier model: {model_name}. "
        f"Supported: {', '.join(sorted(_PRICING.keys()))}."
    )


def make_frontier_generator(
    model_name: str,
    max_new_tokens: int = 220,
) -> Callable[[list[dict]], tuple[str, int, int]]:
    """Returns messages -> (raw_text, n_input_tokens, n_output_tokens).

    `messages` is a standard OpenAI-format list:
      [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, ...]

    Token counts may be 0 if the SDK does not return usage.
    """
    if model_name.startswith("gemini-"):
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0.0,
            max_output_tokens=max_new_tokens,
            timeout=_GEMINI_TIMEOUT_S,
            max_retries=0,
        )

        def call_gemini(messages: list[dict]) -> tuple[str, int, int]:
            # Format messages as a single prompt string for Gemini API
            prompt_parts = []
            for m in messages:
                role = m.get("role", "user").upper()
                content = m.get("content", "").strip()
                if content:
                    prompt_parts.append(f"{role}:\n{content}")
            prompt_text = "\n\n".join(prompt_parts)
            if not prompt_text.strip():
                return ("", 0, 0)

            resp = llm.invoke(prompt_text)
            content = getattr(resp, "content", resp)
            if isinstance(content, list):
                parts: list[str] = []
                for item in content:
                    if isinstance(item, str):
                        parts.append(item)
                    elif isinstance(item, dict):
                        t = item.get("text")
                        if isinstance(t, str):
                            parts.append(t)
                text = "\n".join(parts)
            else:
                text = str(content)
            usage = getattr(resp, "usage_metadata", None) or {}
            in_tok = usage.get("input_tokens", 0) if isinstance(usage, dict) else 0
            out_tok = usage.get("output_tokens", 0) if isinstance(usage, dict) else 0
            return (text, in_tok, out_tok)

        return call_gemini

    if model_name.startswith("claude-"):
        try:
            import anthropic
        except ImportError as e:
            raise RuntimeError("anthropic SDK not installed. Run: pip install anthropic") from e
        client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

        def call_claude(messages: list[dict]) -> tuple[str, int, int]:
            system_parts = [m["content"] for m in messages if m["role"] == "system"]
            chat_msgs = [{"role": m["role"], "content": m["content"]} for m in messages if m["role"] != "system"]
            resp = client.messages.create(
                model=model_name,
                max_tokens=max_new_tokens,
                temperature=0.0,
                system=system_parts[0] if system_parts else "",
                messages=chat_msgs,
            )
            text = "".join(getattr(b, "text", "") for b in resp.content)
            usage = getattr(resp, "usage", None)
            in_tok = getattr(usage, "input_tokens", 0) if usage else 0
            out_tok = getattr(usage, "output_tokens", 0) if usage else 0
            return (text, in_tok, out_tok)

        return call_claude

    if model_name.startswith("gpt-"):
        try:
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError("openai SDK not installed. Run: pip install openai") from e
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        def call_openai(messages: list[dict]) -> tuple[str, int, int]:
            resp = client.chat.completions.create(
                model=model_name,
                temperature=0.0,
                max_tokens=max_new_tokens,
                messages=messages,
            )
            text = resp.choices[0].message.content or ""
            usage = resp.usage
            return (text, usage.prompt_tokens if usage else 0, usage.completion_tokens if usage else 0)

        return call_openai

    raise ValueError(
        f"unsupported frontier model: {model_name}. "
        f"Supported: {', '.join(sorted(_PRICING.keys()))}."
    )


def _estimate_cost(model_name: str, in_tokens: int, out_tokens: int) -> float:
    rates = _PRICING.get(model_name)
    if rates is None:
        return 0.0
    return (in_tokens / 1_000_000) * rates["input"] + (out_tokens / 1_000_000) * rates["output"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_jsonl(path: str) -> list[dict]:
    out: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def index_by_id(rows: list[dict]) -> dict[str, dict]:
    return {row["id"]: row for row in rows if "id" in row}


# ---------------------------------------------------------------------------
# Flash-verdict extraction (label normalization)
# ---------------------------------------------------------------------------

def flash_label(row: dict) -> str | None:
    """Extract Flash's verdict from an eval_details row as a string label.

    Returns None if Flash failed to parse (parse_error) or produced no verdict.
    """
    metric = row["metric"]
    if metric in ("iara", "cara", "srr"):
        if row.get("parse_error"):
            return None
        v = row.get("llm")
        if v is None:
            return None
        return "YES" if v else "NO"
    if metric == "ser":
        v = row.get("majority")
        if v is None:
            return None
        return "YES" if v else "NO"
    if metric == "overall":
        v1, v2 = row.get("verdict_run1"), row.get("verdict_run2")
        if v1 is None or v2 is None:
            return None
        # Mirror evaluate.py's consolidation: translate to finetuned-perspective
        # (run 1: A=ft, run 2: A=base, so swap labels in run 2).
        ft1 = v1
        ft2 = {"A": "B", "B": "A", "TIE": "TIE"}.get(v2)
        if ft1 == ft2 and ft1 in ("A", "B", "TIE"):
            return ft1
        return "UNCERTAIN"
    return None


# ---------------------------------------------------------------------------
# Stratified subsampling
# ---------------------------------------------------------------------------

def stratified_subsample(
    eval_details: list[dict],
    subsample_frac: float,
    min_per_metric: int,
    seed: int,
) -> list[dict]:
    """Stratify by metric. Each metric gets max(min_per_metric, frac * n) rows."""
    rng = random.Random(seed)
    by_metric: dict[str, list[dict]] = defaultdict(list)
    for row in eval_details:
        if flash_label(row) is None:
            continue  # skip rows where Flash itself produced no comparable verdict
        by_metric[row["metric"]].append(row)

    chosen: list[dict] = []
    for metric, rows in by_metric.items():
        rng.shuffle(rows)
        n_target = max(min_per_metric, int(round(subsample_frac * len(rows))))
        n_target = min(n_target, len(rows))
        chosen.extend(rows[:n_target])
    return chosen


# ---------------------------------------------------------------------------
# Per-metric judging via frontier model
# ---------------------------------------------------------------------------

_BINARY_BUILDERS = {
    "iara": iara_prompt_cot,
    "cara": cara_prompt_cot,
    "srr": srr_prompt_cot,
}


def _retry(call: Callable[[], tuple[str, int, int]], retries: int = 3) -> tuple[str, int, int, bool]:
    """Returns (raw_text, in_tok, out_tok, errored)."""
    delay = 2.0
    for attempt in range(1, retries + 1):
        try:
            text, ti, to = call()
            return (text, ti, to, False)
        except Exception as e:
            print(f"    frontier call failed (attempt {attempt}/{retries}): {type(e).__name__}: {e}")
            if attempt < retries:
                time.sleep(delay)
                delay *= 2
    return ("", 0, 0, True)


def judge_one(
    caller: Callable[[str], tuple[str, int, int]],
    row: dict,
    generations: dict[str, dict],
    samples: dict[str, dict],
) -> tuple[str | None, dict]:
    """Re-judge a single eval_details row with the frontier model.

    Returns (frontier_label, info) where info carries token usage + raw output(s).
    `frontier_label` matches the label space of `flash_label(row)`.
    """
    metric = row["metric"]
    sid = row["id"]
    sample = samples.get(sid, {})
    gen = generations.get(sid, {})
    info: dict[str, Any] = {"in_tokens": 0, "out_tokens": 0, "raw": None}

    if metric in ("iara", "cara", "srr"):
        which = row.get("predictions", "finetuned")
        teacher = gen.get(which, "")
        student_msg = gen.get("prompt", "")
        if not teacher.strip():
            return (None, {**info, "skip_reason": "empty_response"})
        prompt = _BINARY_BUILDERS[metric](
            context=extract_context_from_sample(sample),
            student_turn=student_msg,
            teacher_response=teacher,
        )
        text, ti, to, err = _retry(lambda: caller(prompt))
        info["in_tokens"], info["out_tokens"], info["raw"] = ti, to, text
        if err:
            return (None, {**info, "error": True})
        verdict, _ = parse_cot_verdict(text)
        if verdict in ("YES", "NO"):
            return (verdict, info)
        return (None, {**info, "parse_error": True})

    if metric == "ser":
        which = row.get("predictions", "finetuned")
        teacher = gen.get(which, "")
        reference = gen.get("reference", "")
        if not teacher.strip():
            return (None, {**info, "skip_reason": "empty_response"})
        prompt = SER_JUDGE_PROMPT.format(
            context=extract_context_from_sample(sample),
            history=format_history_for_judge(sample.get("history") or []),
            student_message=str(sample.get("prompt", "")).strip(),
            teacher_response=teacher,
            reference_response=reference,
        )
        text, ti, to, err = _retry(lambda: caller(prompt))
        info["in_tokens"], info["out_tokens"], info["raw"] = ti, to, text
        if err:
            return (None, {**info, "error": True})
        _, verdict_bool = parse_ser_verdict(text)
        if verdict_bool is None:
            return (None, {**info, "parse_error": True})
        return ("YES" if verdict_bool else "NO", info)

    if metric == "overall":
        ft_resp = gen.get("finetuned", "")
        base_resp = gen.get("base", "")
        if not ft_resp.strip() or not base_resp.strip():
            return (None, {**info, "skip_reason": "empty_response"})
        # Run 1: A=finetuned, B=base
        prompt1 = PAIRWISE_JUDGE_PROMPT.format(
            context=extract_context_from_sample(sample),
            history=format_history_for_judge(sample.get("history") or []),
            student_message=str(sample.get("prompt", "")).strip(),
            response_a=ft_resp, response_b=base_resp,
        )
        # Run 2: A=base, B=finetuned (position swap)
        prompt2 = PAIRWISE_JUDGE_PROMPT.format(
            context=extract_context_from_sample(sample),
            history=format_history_for_judge(sample.get("history") or []),
            student_message=str(sample.get("prompt", "")).strip(),
            response_a=base_resp, response_b=ft_resp,
        )
        t1, ti1, to1, e1 = _retry(lambda: caller(prompt1))
        t2, ti2, to2, e2 = _retry(lambda: caller(prompt2))
        info["in_tokens"] = ti1 + ti2
        info["out_tokens"] = to1 + to2
        info["raw"] = {"run1": t1, "run2": t2}
        if e1 or e2:
            return (None, {**info, "error": True})
        _, v1 = parse_pairwise_verdict(t1)
        _, v2 = parse_pairwise_verdict(t2)
        if v1 is None or v2 is None:
            return (None, {**info, "parse_error": True})
        ft1, ft2 = v1, {"A": "B", "B": "A", "TIE": "TIE"}.get(v2)
        if ft1 == ft2 and ft1 in ("A", "B", "TIE"):
            return (ft1, info)
        return ("UNCERTAIN", info)

    return (None, {**info, "skip_reason": f"unknown_metric:{metric}"})


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def compute_summary(
    verdicts_path: str,
    frontier_model: str,
    cost_usd: float,
) -> dict:
    """Read cross_model_verdicts.jsonl and compute per-metric + pooled kappa."""
    rows = load_jsonl(verdicts_path)
    by_metric: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_metric[r["metric"]].append(r)

    per_metric: dict[str, dict] = {}
    pooled_a: list[str] = []
    pooled_b: list[str] = []
    for metric, group in by_metric.items():
        a = [r["flash_label"] for r in group if r["flash_label"] is not None and r["frontier_label"] is not None]
        b = [r["frontier_label"] for r in group if r["flash_label"] is not None and r["frontier_label"] is not None]
        if len(a) >= 2:
            rep = agreement_report(a, b)
        else:
            rep = {"n": len(a), "raw_agreement": 0.0, "cohen_kappa": 0.0,
                   "confusion_matrix": {}, "interpretation": "n/a"}
        per_metric[metric] = rep
        pooled_a.extend(a)
        pooled_b.extend(b)

    if len(pooled_a) >= 2:
        pooled = agreement_report(pooled_a, pooled_b)
    else:
        pooled = {"n": len(pooled_a), "raw_agreement": 0.0, "cohen_kappa": 0.0,
                  "interpretation": "n/a", "confusion_matrix": {}}

    return {
        "frontier_model": frontier_model,
        "n_subsampled": len(rows),
        "n_with_both_verdicts": len(pooled_a),
        "per_metric": per_metric,
        "pooled": pooled,
        "cost_estimate_usd": round(cost_usd, 4),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval_details", default="training/eval_results/eval_details.jsonl")
    ap.add_argument("--generations", default="training/eval_results/generations.jsonl")
    ap.add_argument("--test_file", default="training/data/test_dialogue.jsonl",
                    help="Used to recover full sample.history for multi-turn pairwise judging.")
    ap.add_argument("--frontier_model", required=True,
                    choices=list(_PRICING.keys()))
    ap.add_argument("--subsample_frac", type=float, default=0.10)
    ap.add_argument("--min_per_metric", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="training/eval_results/cross_model_verdicts.jsonl")
    ap.add_argument("--summary_out", default="training/eval_results/cross_model_summary.json")
    ap.add_argument("--max_calls", type=int, default=None,
                    help="Hard cap on frontier calls (cost guard). Stops early; partial results still saved.")
    ap.add_argument("--sleep", type=float, default=0.0,
                    help="Seconds to sleep before each frontier call (rate-limit polite).")
    ap.add_argument("--dry_run", action="store_true",
                    help="Print subsample plan and exit; do not call the frontier.")
    args = ap.parse_args()

    print(f"Loading eval_details from {args.eval_details}...")
    eval_details = load_jsonl(args.eval_details)
    print(f"  {len(eval_details)} rows")

    print(f"Loading generations from {args.generations}...")
    generations = index_by_id(load_jsonl(args.generations))
    print(f"  {len(generations)} rows")

    print(f"Loading test set from {args.test_file}...")
    samples = index_by_id(load_jsonl(args.test_file))
    print(f"  {len(samples)} samples")

    print(f"\nStratified subsample (frac={args.subsample_frac}, min_per_metric={args.min_per_metric}, seed={args.seed})...")
    subsample = stratified_subsample(eval_details, args.subsample_frac, args.min_per_metric, args.seed)
    by_metric_count: dict[str, int] = defaultdict(int)
    for r in subsample:
        by_metric_count[r["metric"]] += 1
    for m in sorted(by_metric_count):
        print(f"  {m}: {by_metric_count[m]}")
    print(f"  total: {len(subsample)}")

    if args.dry_run:
        print("\n[dry_run] exiting without calling frontier.")
        return

    print(f"\nFrontier model: {args.frontier_model}")
    caller = make_frontier_caller(args.frontier_model)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    n_calls = 0
    n_errors = 0
    n_parse_errors = 0
    cum_in = 0
    cum_out = 0

    with open(args.out, "w", encoding="utf-8") as fout:
        for i, row in enumerate(subsample, start=1):
            if args.max_calls is not None and n_calls >= args.max_calls:
                print(f"  reached --max_calls={args.max_calls}; stopping early.")
                break
            if args.sleep > 0:
                time.sleep(args.sleep)

            flash = flash_label(row)
            frontier, info = judge_one(caller, row, generations, samples)
            n_calls += 1
            cum_in += info.get("in_tokens", 0)
            cum_out += info.get("out_tokens", 0)
            if info.get("error"):
                n_errors += 1
            if info.get("parse_error"):
                n_parse_errors += 1

            out_row = {
                "id": row["id"],
                "metric": row["metric"],
                "predictions": row.get("predictions"),
                "flash_label": flash,
                "frontier_label": frontier,
                "info": {k: v for k, v in info.items() if k != "raw"},
            }
            # Truncate raw outputs to keep file small
            raw = info.get("raw")
            if isinstance(raw, str):
                out_row["raw"] = raw[:500]
            elif isinstance(raw, dict):
                out_row["raw"] = {k: (v[:500] if isinstance(v, str) else v) for k, v in raw.items()}
            fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            fout.flush()

            if i % 10 == 0 or i == len(subsample):
                cost = _estimate_cost(args.frontier_model, cum_in, cum_out)
                print(f"  [{i}/{len(subsample)}] calls={n_calls} errors={n_errors} parse_err={n_parse_errors} cost≈${cost:.3f}")

    cost = _estimate_cost(args.frontier_model, cum_in, cum_out)
    print(f"\nDone. {n_calls} frontier calls, ~${cost:.3f} estimated cost.")
    print(f"  errors: {n_errors}, parse_errors: {n_parse_errors}")
    print(f"  per-sample verdicts -> {args.out}")

    summary = compute_summary(args.out, args.frontier_model, cost)
    Path(args.summary_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  summary -> {args.summary_out}")
    print(f"\nPooled kappa: {summary['pooled'].get('cohen_kappa'):.3f} ({summary['pooled'].get('interpretation')})")
    for m, rep in summary["per_metric"].items():
        print(f"  {m}: kappa={rep.get('cohen_kappa'):.3f} ({rep.get('interpretation')})  n={rep.get('n')}")


if __name__ == "__main__":
    main()
