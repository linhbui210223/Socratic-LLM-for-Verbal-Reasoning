"""Track B — human baseline harness.

Three subcommands:
  sample : produce a 50-row stratified blind-labeling set from eval_details.jsonl
  label  : interactive terminal UI to collect human labels (never exposes _hidden)
  score  : compute Cohen's kappa(human vs Flash) per metric + pooled

Stratification (per spec §4.2, total = 50):
  IARA: 10 (5 rule-judge agree, 5 disagree)        — binary YES/NO
  CARA: 10 (5/5)                                    — binary YES/NO
  SRR : 10 (5/5)                                    — binary YES/NO
  SER : 15 (5 unanimous-sat, 5 unanimous-unsat,
            5 split-vote)                            — binary YES/NO
  Overall (pairwise): 5 (consistent runs only)      — A / B / TIE

Disagreement strata are deliberately oversampled — kappa is most informative
on boundary cases. If a stratum is short, fall back to random fill from the
same metric and record the substitution in the output.

The blind-labeling protocol: the labeler sees context + student turn +
teacher response (or both responses for pairwise, in randomized order) but
NEVER sees the Flash judge's verdict, the rule-based verdict, or the
stratum tag. Those live under `_hidden` in the sample file and are read
only by `score`.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from training.eval_prompts import extract_context_from_sample
from training.validation.agreement import agreement_report

# ---------------------------------------------------------------------------
# Stratification spec
# ---------------------------------------------------------------------------

STRATA_SPEC: dict[str, dict[str, int]] = {
    # metric -> stratum -> target count
    "iara": {"rule_judge_agree": 5, "rule_judge_disagree": 5},
    "cara": {"rule_judge_agree": 5, "rule_judge_disagree": 5},
    "srr":  {"rule_judge_agree": 5, "rule_judge_disagree": 5},
    "ser":  {"unanimous_sat": 5, "unanimous_unsat": 5, "split_vote": 5},
    "overall": {"consistent_winner": 5},
}


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------

def load_jsonl(path: str) -> list[dict]:
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def index_by_id(rows: list[dict]) -> dict[str, dict]:
    return {r["id"]: r for r in rows if "id" in r}


# ---------------------------------------------------------------------------
# Stratum classification
# ---------------------------------------------------------------------------

def _binary_stratum(row: dict) -> str | None:
    """For IARA/CARA/SRR rows: classify as agree / disagree (or None to skip)."""
    if row.get("parse_error"):
        return None
    rule, llm = row.get("rule"), row.get("llm")
    if rule is None or llm is None:
        return None
    return "rule_judge_agree" if rule == llm else "rule_judge_disagree"


def _ser_stratum(row: dict) -> str | None:
    verdicts = row.get("verdicts") or []
    if not verdicts:
        return None
    n_true = sum(1 for v in verdicts if v)
    n_false = len(verdicts) - n_true
    if n_false == 0:
        return "unanimous_sat"
    if n_true == 0:
        return "unanimous_unsat"
    return "split_vote"


def _overall_stratum(row: dict) -> str | None:
    if not row.get("consistent"):
        return None
    return "consistent_winner"


def classify(row: dict) -> str | None:
    metric = row.get("metric")
    if metric in ("iara", "cara", "srr"):
        return _binary_stratum(row)
    if metric == "ser":
        return _ser_stratum(row)
    if metric == "overall":
        return _overall_stratum(row)
    return None


# ---------------------------------------------------------------------------
# Sample-row construction
# ---------------------------------------------------------------------------

def _judge_verdict_label(row: dict) -> str | None:
    """Convert Flash's verdict into the same label space the human will use."""
    metric = row["metric"]
    if metric in ("iara", "cara", "srr"):
        v = row.get("llm")
        return "YES" if v is True else ("NO" if v is False else None)
    if metric == "ser":
        v = row.get("majority")
        return "YES" if v is True else ("NO" if v is False else None)
    if metric == "overall":
        v1, v2 = row.get("verdict_run1"), row.get("verdict_run2")
        if v1 is None or v2 is None:
            return None
        ft1 = v1
        ft2 = {"A": "B", "B": "A", "TIE": "TIE"}.get(v2)
        if ft1 == ft2 and ft1 in ("A", "B", "TIE"):
            return ft1
        return None
    return None


def _rule_verdict_label(row: dict) -> str | None:
    if row["metric"] in ("iara", "cara", "srr"):
        v = row.get("rule")
        return "YES" if v is True else ("NO" if v is False else None)
    return None


def build_sample_row(row: dict, gen: dict, sample: dict, stratum: str, rng: random.Random) -> dict:
    metric = row["metric"]
    sample_id = row["id"]
    context = extract_context_from_sample(sample) if sample else "(context not available)"
    student_turn = (gen.get("prompt") or "").strip()

    out: dict[str, Any] = {
        "sample_id": sample_id,
        "metric": metric,
        "context": context,
        "student_turn": student_turn,
        "teacher_response": None,
        "reference_response": None,
        "pairwise": None,
        "human_verdict": None,
        "human_notes": None,
        "_hidden": {
            "stratum": stratum,
            "judge_verdict": _judge_verdict_label(row),
            "rule_verdict": _rule_verdict_label(row),
        },
    }

    if metric in ("iara", "cara", "srr", "ser"):
        # Default to finetuned response (consistent with judge convention).
        out["teacher_response"] = (gen.get("finetuned") or row.get("response") or "").strip()
        if metric == "ser":
            out["reference_response"] = (gen.get("reference") or "").strip()
    elif metric == "overall":
        ft = (gen.get("finetuned") or "").strip()
        base = (gen.get("base") or "").strip()
        # Randomize order; record decoding under _hidden.
        order = ["finetuned", "base"]
        rng.shuffle(order)
        r1 = ft if order[0] == "finetuned" else base
        r2 = ft if order[1] == "finetuned" else base
        out["pairwise"] = {"response_1": r1, "response_2": r2}
        out["_hidden"]["pair_order"] = order  # so score can de-randomize
    return out


# ---------------------------------------------------------------------------
# `sample` subcommand
# ---------------------------------------------------------------------------

def stratified_pick(
    eval_details: list[dict],
    seed: int,
) -> tuple[list[dict], dict[str, dict[str, int]]]:
    """Returns (rows_picked, fill_report).

    fill_report[metric][stratum] = n_short — how many rows the requested
    stratum was short by (filled by random within-metric draw).
    """
    rng = random.Random(seed)
    by_metric_stratum: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    by_metric_all: dict[str, list[dict]] = defaultdict(list)

    for row in eval_details:
        m = row.get("metric")
        if m not in STRATA_SPEC:
            continue
        s = classify(row)
        if s is None:
            continue
        by_metric_stratum[m][s].append(row)
        by_metric_all[m].append(row)

    picked: list[tuple[dict, str]] = []  # (row, stratum_assigned)
    fill_report: dict[str, dict[str, int]] = defaultdict(dict)

    for metric, strata in STRATA_SPEC.items():
        used_ids: set[str] = set()
        for stratum, target in strata.items():
            pool = list(by_metric_stratum[metric].get(stratum, []))
            rng.shuffle(pool)
            chosen = pool[:target]
            for c in chosen:
                used_ids.add(c["id"])
                picked.append((c, stratum))
            short = target - len(chosen)
            if short > 0:
                # Fill from the metric's full pool, excluding already-used ids.
                fallback = [r for r in by_metric_all[metric] if r["id"] not in used_ids]
                rng.shuffle(fallback)
                fill = fallback[:short]
                for f in fill:
                    used_ids.add(f["id"])
                    picked.append((f, f"{stratum}__filled_random"))
                fill_report[metric][stratum] = short

    return picked, dict(fill_report)


def random_pick(
    eval_details: list[dict],
    seed: int,
) -> tuple[list[tuple[dict, str]], dict[str, dict[str, int]]]:
    """Random within-metric pick. Same per-metric counts as stratified_pick
    (10 IARA, 10 CARA, 10 SRR, 15 SER, 5 overall) but uniform within each
    metric — no rule-vs-judge disagreement oversampling.

    Used to estimate judge reliability on the *full eval distribution*,
    not on adversarial boundary cases.
    """
    rng = random.Random(seed)
    by_metric: dict[str, list[dict]] = defaultdict(list)
    for row in eval_details:
        m = row.get("metric")
        if m not in STRATA_SPEC:
            continue
        # Re-use existing stratum classifier purely as a row-validity filter:
        # it returns None for parse errors, missing fields, non-consistent
        # pairwise rows, etc. — exactly the rows the stratified picker also
        # excludes. Keeps the two samples comparable.
        if classify(row) is None:
            continue
        by_metric[m].append(row)

    picked: list[tuple[dict, str]] = []
    for metric, strata in STRATA_SPEC.items():
        target = sum(strata.values())  # total per metric: 10/10/10/15/5
        pool = list(by_metric.get(metric, []))
        rng.shuffle(pool)
        for r in pool[:target]:
            picked.append((r, "random"))
    return picked, {}


def cmd_sample(args: argparse.Namespace) -> None:
    eval_details = load_jsonl(args.eval_details)
    generations = index_by_id(load_jsonl(args.generations))
    samples = index_by_id(load_jsonl(args.test_file))

    print(f"Loaded eval_details={len(eval_details)} generations={len(generations)} samples={len(samples)}")

    if args.strategy == "random":
        print(f"Strategy: random (uniform within metric, same per-metric counts as stratified)")
        picked, fill_report = random_pick(eval_details, seed=args.seed)
    else:
        print(f"Strategy: stratified (oversample rule-judge disagreement)")
        picked, fill_report = stratified_pick(eval_details, seed=args.seed)
    print(f"\nPicked {len(picked)} rows:")
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row, stratum in picked:
        counts[row["metric"]][stratum] += 1
    for m in sorted(counts):
        for s in sorted(counts[m]):
            print(f"  {m:<8s} {s:<32s} {counts[m][s]}")
    if fill_report:
        print("\nWarning: filled the following short strata with random within-metric rows:")
        for m, ss in fill_report.items():
            for s, n in ss.items():
                print(f"  {m}/{s}: short by {n}")

    rng = random.Random(args.seed + 1)  # separate stream for pairwise ordering
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row, stratum in picked:
            sample = samples.get(row["id"], {})
            gen = generations.get(row["id"], {})
            out_row = build_sample_row(row, gen, sample, stratum, rng)
            f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
    print(f"\nWrote {out_path}")


# ---------------------------------------------------------------------------
# `label` subcommand — interactive
# ---------------------------------------------------------------------------

def _strip_hidden(sample: dict) -> dict:
    return {k: v for k, v in sample.items() if k != "_hidden"}


def render_sample(sample: dict, idx: int, total: int, file=sys.stdout) -> None:
    """Render a sample for the labeler — must NEVER print _hidden."""
    visible = _strip_hidden(sample)
    metric = visible["metric"].upper()
    print("=" * 78, file=file)
    print(f"[{idx}/{total}]  metric={metric}  sample_id={visible['sample_id']}", file=file)
    print("=" * 78, file=file)
    ctx = visible.get("context") or ""
    if ctx:
        print("\n--- SAT CONTEXT ---", file=file)
        print(ctx.strip(), file=file)
    student = visible.get("student_turn") or ""
    if student:
        print("\n--- STUDENT TURN ---", file=file)
        print(student.strip(), file=file)
    if visible.get("pairwise"):
        print("\n--- RESPONSE 1 ---", file=file)
        print((visible["pairwise"].get("response_1") or "").strip(), file=file)
        print("\n--- RESPONSE 2 ---", file=file)
        print((visible["pairwise"].get("response_2") or "").strip(), file=file)
    else:
        print("\n--- TEACHER RESPONSE ---", file=file)
        print((visible.get("teacher_response") or "").strip(), file=file)
        if visible.get("reference_response"):
            print("\n--- REFERENCE (gold) ---", file=file)
            print(visible["reference_response"].strip(), file=file)
    print("", file=file)


def _prompt_binary(stdin: Any = None) -> tuple[str | None, bool]:
    """Returns (verdict, quit). verdict ∈ {"YES","NO","SKIP"} or None on EOF."""
    inp = stdin or sys.stdin
    while True:
        sys.stdout.write("Verdict [y]es / [n]o / [s]kip / [q]uit: ")
        sys.stdout.flush()
        line = inp.readline()
        if line == "":
            return (None, True)  # EOF
        ans = line.strip().lower()
        if ans in ("y", "yes"):
            return ("YES", False)
        if ans in ("n", "no"):
            return ("NO", False)
        if ans in ("s", "skip"):
            return ("SKIP", False)
        if ans in ("q", "quit"):
            return (None, True)
        print("  -> please enter y / n / s / q")


def _prompt_pairwise(stdin: Any = None) -> tuple[str | None, bool]:
    """Returns (verdict, quit). verdict in {"R1","R2","TIE","SKIP"}."""
    inp = stdin or sys.stdin
    while True:
        sys.stdout.write("Verdict [1]=Response 1 / [2]=Response 2 / [t]ie / [s]kip / [q]uit: ")
        sys.stdout.flush()
        line = inp.readline()
        if line == "":
            return (None, True)
        ans = line.strip().lower()
        if ans == "1":
            return ("R1", False)
        if ans == "2":
            return ("R2", False)
        if ans in ("t", "tie"):
            return ("TIE", False)
        if ans in ("s", "skip"):
            return ("SKIP", False)
        if ans in ("q", "quit"):
            return (None, True)
        print("  -> please enter 1 / 2 / t / s / q")


def _prompt_notes(stdin: Any = None) -> str:
    inp = stdin or sys.stdin
    sys.stdout.write("Notes (optional, press Enter to skip): ")
    sys.stdout.flush()
    line = inp.readline()
    return line.strip() if line else ""


def cmd_label(args: argparse.Namespace) -> None:
    samples = load_jsonl(args.samples)

    # Resume: don't relabel anything already in --out.
    already: set[str] = set()
    if args.resume and Path(args.out).exists():
        for r in load_jsonl(args.out):
            already.add(r.get("sample_id"))
        print(f"--resume: {len(already)} sample_id(s) already labeled in {args.out}")

    pending = [s for s in samples if s["sample_id"] not in already]
    if args.preview is not None:
        pending = pending[: args.preview]
        print(f"--preview {args.preview}: rendering only (no prompts will be issued)")

    if not pending:
        print("Nothing to label. Done.")
        return

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fout = open(args.out, "a", encoding="utf-8") if args.preview is None else None

    for i, sample in enumerate(pending, start=1):
        render_sample(sample, idx=i, total=len(pending))
        if args.preview is not None:
            continue  # Render-only mode for dry-runs.

        if sample.get("pairwise"):
            verdict, do_quit = _prompt_pairwise()
        else:
            verdict, do_quit = _prompt_binary()
        if do_quit and verdict is None:
            print("Quitting (progress already saved).")
            break
        notes = _prompt_notes() if verdict not in (None, "SKIP") else ""

        out_row = {
            "sample_id": sample["sample_id"],
            "metric": sample["metric"],
            "human_verdict": verdict,
            "human_notes": notes,
        }
        fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
        fout.flush()

    if fout is not None:
        fout.close()
    if args.preview is None:
        print(f"\nDone. Labels written to {args.out}.")


# ---------------------------------------------------------------------------
# `score` subcommand
# ---------------------------------------------------------------------------

def _decode_pairwise_human(verdict: str, pair_order: list[str]) -> str | None:
    """Translate human's R1/R2/TIE into finetuned-perspective A/B/TIE."""
    if verdict == "TIE":
        return "TIE"
    chosen_idx = 0 if verdict == "R1" else 1 if verdict == "R2" else None
    if chosen_idx is None:
        return None
    chosen_model = pair_order[chosen_idx]
    return "A" if chosen_model == "finetuned" else "B"


def cmd_score(args: argparse.Namespace) -> None:
    samples = {s["sample_id"]: s for s in load_jsonl(args.samples)}
    labels = load_jsonl(args.labels)

    by_metric: dict[str, dict[str, list[str]]] = defaultdict(lambda: {"human": [], "judge": []})
    n_skipped = 0
    n_unmatched = 0
    for lab in labels:
        sid = lab.get("sample_id")
        verdict = lab.get("human_verdict")
        if verdict in (None, "SKIP"):
            n_skipped += 1
            continue
        sample = samples.get(sid)
        if sample is None:
            n_unmatched += 1
            continue
        metric = sample["metric"]
        judge = sample["_hidden"].get("judge_verdict")
        if judge is None:
            n_skipped += 1
            continue
        if metric == "overall":
            decoded = _decode_pairwise_human(verdict, sample["_hidden"].get("pair_order") or [])
            if decoded is None:
                n_skipped += 1
                continue
            human_label = decoded
        else:
            human_label = verdict  # YES / NO
        by_metric[metric]["human"].append(human_label)
        by_metric[metric]["judge"].append(judge)

    per_metric: dict[str, dict] = {}
    pooled_h: list[str] = []
    pooled_j: list[str] = []
    for metric, pair in by_metric.items():
        if len(pair["human"]) >= 2:
            rep = agreement_report(pair["human"], pair["judge"])
        else:
            rep = {"n": len(pair["human"]), "raw_agreement": 0.0, "cohen_kappa": 0.0,
                   "interpretation": "n/a", "confusion_matrix": {}}
        per_metric[metric] = rep
        pooled_h.extend(pair["human"])
        pooled_j.extend(pair["judge"])
    pooled = (
        agreement_report(pooled_h, pooled_j)
        if len(pooled_h) >= 2
        else {"n": len(pooled_h), "raw_agreement": 0.0, "cohen_kappa": 0.0,
              "interpretation": "n/a", "confusion_matrix": {}}
    )

    summary = {
        "n_total": len(samples),
        "n_labeled": len(labels) - n_skipped,
        "n_skipped": n_skipped,
        "n_unmatched": n_unmatched,
        "per_metric": per_metric,
        "pooled": pooled,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"human_baseline": summary}, f, indent=2, ensure_ascii=False)

    print(f"Wrote {args.out}")
    print(f"  pooled: kappa={pooled['cohen_kappa']:.3f} ({pooled['interpretation']})  n={pooled['n']}")
    for m, rep in per_metric.items():
        print(f"  {m:<8s} kappa={rep['cohen_kappa']:.3f} ({rep['interpretation']})  n={rep['n']}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sample = sub.add_parser("sample", help="produce a stratified blind-labeling sample")
    p_sample.add_argument("--eval_details", default="training/eval_results/eval_details.jsonl")
    p_sample.add_argument("--generations", default="training/eval_results/generations.jsonl")
    p_sample.add_argument("--test_file", default="training/data/test_dialogue.jsonl")
    p_sample.add_argument("--out", default="training/eval_results/human_baseline_samples.jsonl")
    p_sample.add_argument("--seed", type=int, default=42)
    p_sample.add_argument("--strategy", choices=["stratified", "random"], default="stratified",
                          help="stratified: oversample rule-judge disagreement (boundary stress test). "
                               "random: uniform within-metric (estimate full-distribution κ).")
    p_sample.set_defaults(fn=cmd_sample)

    p_label = sub.add_parser("label", help="interactive blind-label a sample file")
    p_label.add_argument("--samples", default="training/eval_results/human_baseline_samples.jsonl")
    p_label.add_argument("--out", default="training/eval_results/human_baseline_labels.jsonl")
    p_label.add_argument("--resume", action="store_true",
                         help="skip sample_ids already in --out")
    p_label.add_argument("--preview", type=int, default=None,
                         help="render the first N samples and exit (no prompts; for dry-runs)")
    p_label.set_defaults(fn=cmd_label)

    p_score = sub.add_parser("score", help="compute human-vs-judge kappa")
    p_score.add_argument("--samples", default="training/eval_results/human_baseline_samples.jsonl")
    p_score.add_argument("--labels", default="training/eval_results/human_baseline_labels.jsonl")
    p_score.add_argument("--out", default="training/eval_results/judge_validation.json")
    p_score.set_defaults(fn=cmd_score)

    return ap


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
