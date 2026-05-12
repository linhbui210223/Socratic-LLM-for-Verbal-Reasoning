"""Track D — merge per-track artifacts into a single judge_validation.json.

Reads:
  - training/eval_results/report.json                       (Track A: rule↔judge)
  - training/eval_results/judge_validation.json             (Track B: human↔judge stratified)
  - training/eval_results/judge_validation_random.json      (Track B: human↔judge random)
  - training/eval_results/cross_model_summary.json          (Track C: Pro)
  - training/eval_results/cross_model_summary_gpt41.json    (Track C: GPT-4.1)
  - any other cross_model_summary_*.json                    (additional frontier judges)

Writes:
  - training/eval_results/judge_validation_merged.json    (merged Track A+B+C output)

NOTE on naming. The original spec (§D.2) called for the merged file to be
named `judge_validation.json`. However, Track B's `score` subcommand already
writes its per-track output to `judge_validation.json` (stratified-only).
To avoid clobbering that, this merger writes to `judge_validation_merged.json`
by default. Override with `--out` if you want the spec's filename.

Missing tracks are tolerated — the corresponding section is omitted with a
"status": "missing" marker. The merger does no new computation; it just
consolidates fields that already exist.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Field extractors — keep the merger dumb. Each helper returns either the
# extracted block or {"status": "missing", "path": <expected path>}.
# ---------------------------------------------------------------------------

def _missing(path: str) -> dict:
    return {"status": "missing", "expected_path": path}


def load_track_a(report_path: Path) -> dict:
    """Track A — rule↔judge κ from report.json's per-axis agreement_stats."""
    if not report_path.exists():
        return _missing(str(report_path))
    report = json.loads(report_path.read_text())
    out: dict[str, Any] = {"source": str(report_path), "per_metric": {}}
    for metric in ("iara", "cara", "srr"):
        block = report.get(metric, {})
        stats = block.get("agreement_stats")
        if stats is None:
            out["per_metric"][metric] = {"status": "no_agreement_stats_in_report"}
            continue
        out["per_metric"][metric] = {
            "n": block.get("n"),
            "raw_agreement": block.get("agreement"),
            "cohen_kappa": stats.get("cohen_kappa"),
            "interpretation": stats.get("interpretation"),
            "n_parse_errors": stats.get("n_parse_errors"),
        }
    if "end_tag" in report:
        out["end_tag"] = {
            "n": report["end_tag"].get("n"),
            "rule_based": report["end_tag"].get("rule_based"),
            "has_tag": report["end_tag"].get("has_tag"),
            "no_trailing_question": report["end_tag"].get("no_trailing_question"),
            "base": report["end_tag"].get("base"),
        }
    return out


def load_track_b(stratified_path: Path, random_path: Path) -> dict:
    """Track B — human↔judge κ. Both stratified and random when present."""
    out: dict[str, Any] = {}
    if stratified_path.exists():
        s = json.loads(stratified_path.read_text())
        out["stratified"] = {"source": str(stratified_path), **s.get("human_baseline", {})}
    else:
        out["stratified"] = _missing(str(stratified_path))
    if random_path.exists():
        s = json.loads(random_path.read_text())
        out["random"] = {"source": str(random_path), **s.get("human_baseline", {})}
    else:
        out["random"] = _missing(str(random_path))
    return out


def load_track_c(eval_results_dir: Path) -> dict:
    """Track C — cross-model κ, one entry per cross_model_summary*.json found."""
    out: dict[str, Any] = {"runs": {}}
    pattern = str(eval_results_dir / "cross_model_summary*.json")
    for path in sorted(glob.glob(pattern)):
        try:
            data = json.loads(Path(path).read_text())
        except (OSError, json.JSONDecodeError) as e:
            out["runs"][Path(path).name] = {"status": f"parse_error: {e}"}
            continue
        model = data.get("frontier_model", Path(path).stem)
        out["runs"][model] = {
            "source": path,
            "n_subsampled": data.get("n_subsampled"),
            "cost_estimate_usd": data.get("cost_estimate_usd"),
            "pooled": data.get("pooled"),
            "per_metric": data.get("per_metric"),
        }
    if not out["runs"]:
        return _missing(pattern)
    return out


# ---------------------------------------------------------------------------
# Summary table — flat, thesis-ready
# ---------------------------------------------------------------------------

def build_summary_table(track_a: dict, track_b: dict, track_c: dict) -> list[dict]:
    """One row per metric × κ source, suitable for a thesis table."""
    rows: list[dict] = []

    a_metrics = track_a.get("per_metric", {}) if track_a.get("per_metric") else {}
    b_strat = (track_b.get("stratified") or {}).get("per_metric", {}) or {}
    b_rand = (track_b.get("random") or {}).get("per_metric", {}) or {}
    c_runs = (track_c.get("runs") or {})

    metrics = sorted(set(list(a_metrics.keys()) + list(b_strat.keys())
                         + list(b_rand.keys()) + ["overall"]))

    for m in metrics:
        row: dict[str, Any] = {"metric": m}
        ra = a_metrics.get(m, {})
        if "cohen_kappa" in ra:
            row["rule_vs_judge_kappa"] = ra.get("cohen_kappa")
        if m in b_strat and "cohen_kappa" in b_strat[m]:
            row["human_stratified_kappa"] = b_strat[m]["cohen_kappa"]
            row["human_stratified_n"] = b_strat[m].get("n")
        if m in b_rand and "cohen_kappa" in b_rand[m]:
            row["human_random_kappa"] = b_rand[m]["cohen_kappa"]
            row["human_random_n"] = b_rand[m].get("n")
        for model, run in c_runs.items():
            per = (run.get("per_metric") or {}).get(m, {})
            if "cohen_kappa" in per:
                row[f"cross_{model}_kappa"] = per["cohen_kappa"]
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval_results_dir", default="training/eval_results")
    ap.add_argument("--out", default="training/eval_results/judge_validation_merged.json",
                    help="Merged output path. Defaults to *_merged.json to avoid clobbering Track B's judge_validation.json.")
    ap.add_argument("--judge_model", default="gemini-2.5-flash",
                    help="Headline judge name (recorded in the merged file)")
    args = ap.parse_args(argv)

    eval_dir = Path(args.eval_results_dir)
    out_path = Path(args.out)

    track_a = load_track_a(eval_dir / "report.json")
    track_b = load_track_b(
        stratified_path=eval_dir / "judge_validation.json",
        random_path=eval_dir / "judge_validation_random.json",
    )
    track_c = load_track_c(eval_dir)

    merged = {
        "schema_version": 1,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "judge_model": args.judge_model,
        "tracks": {
            "A_rule_vs_judge": track_a,
            "B_human_vs_judge": track_b,
            "C_cross_model": track_c,
        },
        "summary_table": build_summary_table(track_a, track_b, track_c),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged, indent=2, ensure_ascii=False))

    # Console summary
    print(f"\nWrote merged judge validation -> {out_path}")
    print(f"\nTrack status:")
    print(f"  A (rule↔judge):   {'OK' if 'per_metric' in track_a else 'missing'}")
    bs = "OK" if 'per_metric' in track_b.get('stratified', {}) else 'missing'
    br = "OK" if 'per_metric' in track_b.get('random', {}) else 'missing'
    print(f"  B (human↔judge):  stratified={bs}  random={br}")
    runs = list((track_c.get('runs') or {}).keys())
    print(f"  C (cross-model):  {len(runs)} run(s): {runs if runs else 'missing'}")
    print(f"\nSummary table ({len(merged['summary_table'])} rows): see judge_validation.json -> summary_table")


if __name__ == "__main__":
    main()
