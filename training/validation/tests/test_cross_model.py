"""Unit tests for cross_model.py — focuses on logic that doesn't hit the network:
flash_label normalization, stratified subsampling, summary computation.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from training.validation.cross_model import (
    compute_summary,
    flash_label,
    stratified_subsample,
)


def test_flash_label_binary_metrics():
    assert flash_label({"metric": "iara", "llm": True}) == "YES"
    assert flash_label({"metric": "iara", "llm": False}) == "NO"
    assert flash_label({"metric": "cara", "llm": True}) == "YES"
    assert flash_label({"metric": "srr", "llm": False}) == "NO"
    # parse_error rows -> None (skipped from comparison)
    assert flash_label({"metric": "iara", "llm": None, "parse_error": True}) is None
    # llm missing -> None
    assert flash_label({"metric": "iara"}) is None


def test_flash_label_ser():
    assert flash_label({"metric": "ser", "majority": True}) == "YES"
    assert flash_label({"metric": "ser", "majority": False}) == "NO"
    assert flash_label({"metric": "ser", "majority": None}) is None


def test_flash_label_overall_consistent_winner():
    # Run 1: A=ft=A (ft wins). Run 2: A=base=B (so ft=B, mapped). Both -> A.
    row = {"metric": "overall", "verdict_run1": "A", "verdict_run2": "B"}
    assert flash_label(row) == "A"
    # Both runs say B (loss).
    row = {"metric": "overall", "verdict_run1": "B", "verdict_run2": "A"}
    assert flash_label(row) == "B"
    # Both TIE.
    row = {"metric": "overall", "verdict_run1": "TIE", "verdict_run2": "TIE"}
    assert flash_label(row) == "TIE"


def test_flash_label_overall_inconsistent_is_uncertain():
    # Run 1: A wins. Run 2: A wins (so ft=B after swap). Inconsistent -> UNCERTAIN.
    row = {"metric": "overall", "verdict_run1": "A", "verdict_run2": "A"}
    assert flash_label(row) == "UNCERTAIN"


def test_flash_label_overall_missing_run_is_none():
    assert flash_label({"metric": "overall", "verdict_run1": "A", "verdict_run2": None}) is None


def test_stratified_subsample_respects_min_per_metric():
    eval_details = []
    # 100 IARA rows, 5 CARA rows
    eval_details.extend({"id": f"iara_{i}", "metric": "iara", "llm": True} for i in range(100))
    eval_details.extend({"id": f"cara_{i}", "metric": "cara", "llm": True} for i in range(5))

    sub = stratified_subsample(eval_details, subsample_frac=0.10, min_per_metric=5, seed=42)
    counts = Counter(r["metric"] for r in sub)
    # 10% of 100 = 10 IARA; 10% of 5 = 0 -> bumped to min=5 CARA.
    assert counts["iara"] == 10
    assert counts["cara"] == 5
    # No CARA row appears twice
    cara_ids = [r["id"] for r in sub if r["metric"] == "cara"]
    assert len(set(cara_ids)) == len(cara_ids)


def test_stratified_subsample_caps_at_population():
    # If population < min_per_metric, take what's there (don't error).
    eval_details = [{"id": f"srr_{i}", "metric": "srr", "llm": True} for i in range(3)]
    sub = stratified_subsample(eval_details, subsample_frac=0.10, min_per_metric=5, seed=42)
    assert len(sub) == 3


def test_stratified_subsample_skips_unparseable_flash_rows():
    eval_details = [
        {"id": "a", "metric": "iara", "llm": True},
        {"id": "b", "metric": "iara", "llm": None, "parse_error": True},
        {"id": "c", "metric": "iara"},  # llm key missing -> flash_label None
    ]
    sub = stratified_subsample(eval_details, subsample_frac=1.0, min_per_metric=0, seed=42)
    ids = {r["id"] for r in sub}
    assert ids == {"a"}


def test_stratified_subsample_is_deterministic():
    eval_details = [{"id": str(i), "metric": "iara", "llm": True} for i in range(50)]
    sub1 = stratified_subsample(eval_details, 0.20, 0, seed=42)
    sub2 = stratified_subsample(eval_details, 0.20, 0, seed=42)
    sub3 = stratified_subsample(eval_details, 0.20, 0, seed=43)
    assert [r["id"] for r in sub1] == [r["id"] for r in sub2]
    # Different seed -> different ordering (overwhelmingly likely).
    assert [r["id"] for r in sub1] != [r["id"] for r in sub3]


def test_compute_summary_basic(tmp_path: Path):
    # Synthetic verdicts: perfect agreement on 4 IARA rows, partial on 4 CARA.
    verdicts = [
        {"id": "1", "metric": "iara", "predictions": "finetuned", "flash_label": "YES", "frontier_label": "YES", "info": {}},
        {"id": "2", "metric": "iara", "predictions": "finetuned", "flash_label": "NO",  "frontier_label": "NO",  "info": {}},
        {"id": "3", "metric": "iara", "predictions": "base",      "flash_label": "YES", "frontier_label": "YES", "info": {}},
        {"id": "4", "metric": "iara", "predictions": "base",      "flash_label": "NO",  "frontier_label": "NO",  "info": {}},
        {"id": "5", "metric": "cara", "predictions": "finetuned", "flash_label": "YES", "frontier_label": "YES", "info": {}},
        {"id": "6", "metric": "cara", "predictions": "finetuned", "flash_label": "YES", "frontier_label": "NO",  "info": {}},
        {"id": "7", "metric": "cara", "predictions": "base",      "flash_label": "NO",  "frontier_label": "YES", "info": {}},
        {"id": "8", "metric": "cara", "predictions": "base",      "flash_label": "NO",  "frontier_label": "NO",  "info": {}},
    ]
    p = tmp_path / "verdicts.jsonl"
    with open(p, "w") as f:
        for v in verdicts:
            f.write(json.dumps(v) + "\n")

    summary = compute_summary(str(p), "claude-sonnet-4-6", 0.42)
    assert summary["frontier_model"] == "claude-sonnet-4-6"
    assert summary["n_subsampled"] == 8
    # IARA: 4/4 match -> kappa = 1.0
    assert summary["per_metric"]["iara"]["cohen_kappa"] == pytest.approx(1.0)
    # CARA: 2/4 match, marginals: flash YES=2,NO=2; frontier YES=2,NO=2 -> p_e=0.5, p_o=0.5 -> kappa=0
    assert summary["per_metric"]["cara"]["cohen_kappa"] == pytest.approx(0.0, abs=1e-9)
    # Pooled: 6/8 match
    assert summary["pooled"]["raw_agreement"] == pytest.approx(6 / 8)
    assert summary["cost_estimate_usd"] == pytest.approx(0.42)


def test_compute_summary_skips_none_labels(tmp_path: Path):
    # Rows where frontier failed to parse should not enter kappa.
    verdicts = [
        {"id": "1", "metric": "iara", "flash_label": "YES", "frontier_label": "YES", "info": {}},
        {"id": "2", "metric": "iara", "flash_label": "NO",  "frontier_label": None,  "info": {"parse_error": True}},
        {"id": "3", "metric": "iara", "flash_label": "YES", "frontier_label": "YES", "info": {}},
    ]
    p = tmp_path / "verdicts.jsonl"
    with open(p, "w") as f:
        for v in verdicts:
            f.write(json.dumps(v) + "\n")
    summary = compute_summary(str(p), "gpt-4o-mini", 0.0)
    assert summary["per_metric"]["iara"]["n"] == 2
