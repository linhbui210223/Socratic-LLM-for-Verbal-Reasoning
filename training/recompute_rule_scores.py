#!/usr/bin/env python3
"""Recompute rule-based IARA/CARA/SRR scores from generations.jsonl.

Useful when rule_*() functions have been updated and you want the fresh
numbers without re-running the LLM judge.

Usage:
    PYTHONPATH=. python training/recompute_rule_scores.py \
        --generations training/eval_results/generations.jsonl
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from training.evaluate import (
    _has_end_tag,
    _no_trailing_question,
    bootstrap_ci,
    classify_sample,
    rule_cara,
    rule_end_tag,
    rule_iara,
    rule_srr,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--generations", default="training/eval_results/generations.jsonl")
    args = ap.parse_args()

    rows = []
    with open(args.generations, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    by_type: dict[str, list[dict]] = {}
    for r in rows:
        t = classify_sample(r.get("id", ""))
        by_type.setdefault(t, []).append(r)

    print(f"Loaded {len(rows)} rows from {args.generations}")
    for t in ("incorrect", "correct", "irrelevant", "question", "multi_turn"):
        print(f"  {t}: {len(by_type.get(t, []))}")
    print()

    def score_axis(samples, rule_fn, axis_name, field):
        ft_scores = [1.0 if rule_fn(s.get(field, "")) else 0.0 for s in samples]
        return {
            "n": len(samples),
            "rule_based": sum(ft_scores) / max(1, len(ft_scores)),
            "ci_95_rule": list(bootstrap_ci(ft_scores)) if ft_scores else [0.0, 0.0],
        }

    out = {"source": str(Path(args.generations).resolve())}

    # IARA on single_incorrect
    if "incorrect" in by_type:
        out["iara"] = {
            "finetuned": score_axis(by_type["incorrect"], rule_iara, "iara", "finetuned"),
            "base":      score_axis(by_type["incorrect"], rule_iara, "iara", "base"),
        }

    # CARA on single_correct
    if "correct" in by_type:
        out["cara"] = {
            "finetuned": score_axis(by_type["correct"], rule_cara, "cara", "finetuned"),
            "base":      score_axis(by_type["correct"], rule_cara, "cara", "base"),
        }
        # end_tag bonus
        out["end_tag"] = {
            "finetuned": {
                "n": len(by_type["correct"]),
                "rule_based": sum(1.0 if rule_end_tag(s.get("finetuned", "")) else 0.0 for s in by_type["correct"]) / max(1, len(by_type["correct"])),
                "has_tag":    sum(1.0 if _has_end_tag(s.get("finetuned", "")) else 0.0 for s in by_type["correct"]) / max(1, len(by_type["correct"])),
                "no_trailing_question": sum(1.0 if _no_trailing_question(s.get("finetuned", "")) else 0.0 for s in by_type["correct"]) / max(1, len(by_type["correct"])),
            },
            "base": {
                "n": len(by_type["correct"]),
                "rule_based": sum(1.0 if rule_end_tag(s.get("base", "")) else 0.0 for s in by_type["correct"]) / max(1, len(by_type["correct"])),
                "has_tag":    sum(1.0 if _has_end_tag(s.get("base", "")) else 0.0 for s in by_type["correct"]) / max(1, len(by_type["correct"])),
                "no_trailing_question": sum(1.0 if _no_trailing_question(s.get("base", "")) else 0.0 for s in by_type["correct"]) / max(1, len(by_type["correct"])),
            },
        }

    # SRR on single_irrelevant
    if "irrelevant" in by_type:
        out["srr"] = {
            "finetuned": score_axis(by_type["irrelevant"], rule_srr, "srr", "finetuned"),
            "base":      score_axis(by_type["irrelevant"], rule_srr, "srr", "base"),
        }

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
