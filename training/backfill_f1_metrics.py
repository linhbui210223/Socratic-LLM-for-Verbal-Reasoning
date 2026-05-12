"""Backfill F1 / precision / recall onto an existing report.json + RESULTS.md.

Reads the confusion matrices already stored under each axis's `agreement_stats`
in `report.json`, computes binary classification metrics (positive = "YES",
gold = rule classifier, pred = LLM judge), writes them back into the same
`agreement_stats` blocks, and appends a markdown summary table to RESULTS.md.

Usage:
    python training/backfill_f1_metrics.py \
        --report training/eval_results/report.json \
        --results RESULTS.md
"""
from __future__ import annotations

import argparse
import json
import shutil
from datetime import date
from pathlib import Path


def metrics_from_confusion(cm: dict[str, dict[str, int]], positive: str = "YES") -> dict:
    """cm[gold_label][pred_label] = count. Returns precision/recall/f1/tp/fp/fn."""
    tp = cm.get(positive, {}).get(positive, 0)
    fp = sum(row.get(positive, 0) for label, row in cm.items() if label != positive)
    fn = sum(count for label, count in cm.get(positive, {}).items() if label != positive)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "positive_label": positive,
    }


def backfill_report(report: dict) -> list[dict]:
    """Mutates `report` in place; returns rows for the markdown table."""
    rows: list[dict] = []
    for axis in ("iara", "cara", "srr"):
        block = report.get(axis)
        if not block:
            continue
        for variant_label, variant in (("finetuned", block), ("base", block.get("base"))):
            if not variant:
                continue
            stats = variant.get("agreement_stats")
            if not stats or "confusion_matrix" not in stats:
                continue
            m = metrics_from_confusion(stats["confusion_matrix"])
            stats.update(m)
            rows.append({
                "axis": axis.upper(),
                "variant": variant_label,
                "n": stats.get("n", stats.get("n_evaluated")),
                "agreement": stats.get("raw_agreement"),
                "kappa": stats.get("cohen_kappa"),
                **m,
            })
    return rows


def fmt_pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.2f}%"


def fmt_kappa(x: float | None) -> str:
    return "—" if x is None else f"{x:.2f}"


def append_markdown_section(results_path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    today = date.today().isoformat()
    lines = [
        "",
        f"### 3.2.1 Rule ↔ Judge F1 / Precision / Recall (added {today})",
        "",
        "Computed from the per-axis confusion matrices in `report.json` "
        "(`agreement_stats.confusion_matrix`). Rule classifier is treated as the "
        "gold reference, LLM judge as the prediction. Positive class = `YES`.",
        "",
        "| Metric | Variant | n | Agreement | F1 | Precision | Recall | κ |",
        "|--------|---------|---|-----------|----|-----------|--------|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['axis']} | {r['variant']} | {r['n']} | {fmt_pct(r['agreement'])} | "
            f"{fmt_pct(r['f1'])} | {fmt_pct(r['precision'])} | {fmt_pct(r['recall'])} | "
            f"{fmt_kappa(r['kappa'])} |"
        )
    lines.append("")
    with results_path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--report", default="training/eval_results/report.json")
    p.add_argument("--results", default="RESULTS.md")
    p.add_argument("--no-backup", action="store_true", help="Skip writing report.json.bak")
    p.add_argument("--dry-run", action="store_true", help="Print rows only; do not write")
    args = p.parse_args()

    report_path = Path(args.report)
    results_path = Path(args.results)

    report = json.loads(report_path.read_text())
    rows = backfill_report(report)

    print(f"Computed F1/P/R for {len(rows)} (axis, variant) blocks:")
    for r in rows:
        print(
            f"  {r['axis']:5s} {r['variant']:9s} n={r['n']:>3}  "
            f"agree={fmt_pct(r['agreement'])}  "
            f"F1={fmt_pct(r['f1'])}  P={fmt_pct(r['precision'])}  R={fmt_pct(r['recall'])}  "
            f"κ={fmt_kappa(r['kappa'])}"
        )

    if args.dry_run:
        print("\n[dry-run] no files modified.")
        return

    if not args.no_backup:
        bak = report_path.with_suffix(report_path.suffix + ".prebackfill.bak")
        shutil.copy2(report_path, bak)
        print(f"Backed up report → {bak}")

    report_path.write_text(json.dumps(report, indent=2))
    print(f"Updated {report_path}")

    if results_path.exists():
        append_markdown_section(results_path, rows)
        print(f"Appended F1/P/R table to {results_path}")
    else:
        print(f"WARNING: {results_path} does not exist; skipped markdown append")


if __name__ == "__main__":
    main()
