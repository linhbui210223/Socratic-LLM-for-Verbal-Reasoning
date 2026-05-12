"""Backfill F1 / precision / recall onto Track B (human-baseline) validation files.

Reads the per-axis confusion matrices already stored under
`human_baseline.per_metric.<axis>.confusion_matrix` in `judge_validation*.json`,
computes binary classification metrics with positive = the FAILURE class
(default "NO"), writes them back into the same per_metric blocks, and appends
a side-by-side markdown table to RESULTS.md.

Gold = human label; Pred = LLM judge label. F1 then answers:
    "How well does the LLM judge catch real teacher failures that the human flagged?"

Skips axes with non-binary labels (e.g. `overall` uses A/B/TIE).

Usage:
    python training/backfill_human_baseline_f1.py \
        --stratified training/eval_results/judge_validation.json \
        --random     training/eval_results/judge_validation_random.json \
        --results    RESULTS.md
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import date
from pathlib import Path

BINARY_AXES = ("iara", "cara", "srr", "ser")


def metrics_from_confusion(cm: dict[str, dict[str, int]], positive: str = "NO") -> dict | None:
    """cm[gold][pred] = count. Returns dict or None if labels are non-binary."""
    labels = set(cm.keys()) | {p for row in cm.values() for p in row.keys()}
    if not labels.issubset({"YES", "NO"}):
        return None
    tp = cm.get(positive, {}).get(positive, 0)
    fp = sum(row.get(positive, 0) for label, row in cm.items() if label != positive)
    fn = sum(count for label, count in cm.get(positive, {}).items() if label != positive)
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    if precision is None or recall is None or (precision + recall) == 0:
        f1: float | None = 0.0 if (precision == 0 or recall == 0) else None
    else:
        f1 = (2 * precision * recall) / (precision + recall)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "positive_label": positive,
    }


def backfill_file(path: Path, positive: str) -> list[dict]:
    """Mutates the JSON in-place; returns rows for the markdown table."""
    data = json.loads(path.read_text())
    per_metric = data.get("human_baseline", {}).get("per_metric", {})
    rows: list[dict] = []
    for axis in BINARY_AXES:
        block = per_metric.get(axis)
        if not block or "confusion_matrix" not in block:
            continue
        m = metrics_from_confusion(block["confusion_matrix"], positive=positive)
        if m is None:
            continue
        block.update(m)
        rows.append({"axis": axis.upper(), "n": block.get("n"), **m,
                     "kappa": block.get("cohen_kappa"),
                     "agreement": block.get("raw_agreement")})
    path.write_text(json.dumps(data, indent=2))
    return rows


def fmt_pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


def fmt_kappa(x: float | None) -> str:
    return "—" if x is None else f"{x:.2f}"


def append_markdown(results_path: Path,
                    rows_strat: list[dict],
                    rows_rand: list[dict],
                    positive: str) -> None:
    today = date.today().isoformat()
    strat_by_axis = {r["axis"]: r for r in rows_strat}
    rand_by_axis = {r["axis"]: r for r in rows_rand}
    all_axes = [a for a in ("IARA", "CARA", "SRR", "SER")
                if a in strat_by_axis or a in rand_by_axis]

    lines = [
        "",
        f"### 3.3.4 Human ↔ Judge F1 / Precision / Recall (added {today})",
        "",
        f"Computed from the per-axis confusion matrices in "
        f"`judge_validation.json` and `judge_validation_random.json` "
        f"(`human_baseline.per_metric.<axis>.confusion_matrix`). "
        f"Gold = human; Pred = LLM judge. **Positive class = `{positive}` "
        f"(failure)** — F1 measures how well the judge catches real teacher "
        f"failures that the human flagged.",
        "",
        "| Axis | n | Stratified F1 / P / R | Random F1 / P / R |",
        "|------|---|----------------------|-------------------|",
    ]
    for axis in all_axes:
        s = strat_by_axis.get(axis)
        r = rand_by_axis.get(axis)
        n_s = s["n"] if s else "—"
        n_r = r["n"] if r else "—"
        s_cell = (f"{fmt_pct(s['f1'])} / {fmt_pct(s['precision'])} / "
                  f"{fmt_pct(s['recall'])}") if s else "—"
        r_cell = (f"{fmt_pct(r['f1'])} / {fmt_pct(r['precision'])} / "
                  f"{fmt_pct(r['recall'])}") if r else "—"
        lines.append(f"| {axis} | {n_s} / {n_r} | {s_cell} | {r_cell} |")
    lines.extend([
        "",
        "**Reading the table.** Recall = 0% with FN > 0 indicates *judge "
        "variance collapse*: the judge essentially never says \"failure\" so it "
        "misses every real failure the human flagged. Precision = `n/a` means "
        "the judge made no failure predictions at all (no positives to be "
        "precise about). The SER row is the only one where the judge "
        "demonstrably catches failures with high recall.",
        "",
    ])
    with results_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stratified", default="training/eval_results/judge_validation.json")
    p.add_argument("--random", default="training/eval_results/judge_validation_random.json")
    p.add_argument("--results", default="RESULTS.md")
    p.add_argument("--positive", default="NO", choices=["NO", "YES"],
                   help="Class to treat as positive for F1 (default: NO = failure)")
    p.add_argument("--no-backup", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    strat_path = Path(args.stratified)
    rand_path = Path(args.random)
    results_path = Path(args.results)

    if args.dry_run:
        for label, path in [("stratified", strat_path), ("random", rand_path)]:
            data = json.loads(path.read_text())
            per_metric = data.get("human_baseline", {}).get("per_metric", {})
            print(f"=== {label} ({path}) ===")
            for axis in BINARY_AXES:
                blk = per_metric.get(axis)
                if not blk or "confusion_matrix" not in blk:
                    continue
                m = metrics_from_confusion(blk["confusion_matrix"], positive=args.positive)
                if m is None:
                    print(f"  {axis.upper():5s} non-binary, skipped")
                    continue
                print(f"  {axis.upper():5s} n={blk.get('n'):>2}  "
                      f"TP={m['tp']} FP={m['fp']} FN={m['fn']}  "
                      f"F1={fmt_pct(m['f1'])}  P={fmt_pct(m['precision'])}  "
                      f"R={fmt_pct(m['recall'])}")
        print("\n[dry-run] no files modified.")
        return

    rows_by_file = {}
    for label, path in [("stratified", strat_path), ("random", rand_path)]:
        if not args.no_backup:
            bak = path.with_suffix(path.suffix + ".prebackfill.bak")
            shutil.copy2(path, bak)
            print(f"Backed up {label} → {bak}")
        rows_by_file[label] = backfill_file(path, positive=args.positive)
        print(f"Updated {path}: {len(rows_by_file[label])} axis blocks")

    if results_path.exists():
        append_markdown(results_path,
                        rows_by_file["stratified"],
                        rows_by_file["random"],
                        positive=args.positive)
        print(f"Appended F1/P/R table to {results_path}")
    else:
        print(f"WARNING: {results_path} does not exist; skipped markdown append")


if __name__ == "__main__":
    main()
