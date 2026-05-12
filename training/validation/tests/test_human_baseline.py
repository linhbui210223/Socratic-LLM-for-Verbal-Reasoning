"""Unit tests for human_baseline.py — focuses on offline logic:
stratification, _hidden stripping, render-no-leak, score join.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from training.validation.human_baseline import (
    STRATA_SPEC,
    _binary_stratum,
    _decode_pairwise_human,
    _judge_verdict_label,
    _overall_stratum,
    _ser_stratum,
    _strip_hidden,
    build_sample_row,
    cmd_score,
    render_sample,
    stratified_pick,
)


# ---------------------------------------------------------------------------
# Stratum classification
# ---------------------------------------------------------------------------

def test_binary_stratum_agree_disagree():
    assert _binary_stratum({"metric": "iara", "rule": True, "llm": True}) == "rule_judge_agree"
    assert _binary_stratum({"metric": "iara", "rule": False, "llm": False}) == "rule_judge_agree"
    assert _binary_stratum({"metric": "iara", "rule": True, "llm": False}) == "rule_judge_disagree"
    assert _binary_stratum({"metric": "iara", "rule": False, "llm": True}) == "rule_judge_disagree"


def test_binary_stratum_skips_parse_error_or_missing():
    assert _binary_stratum({"metric": "iara", "rule": True, "llm": None, "parse_error": True}) is None
    assert _binary_stratum({"metric": "iara", "rule": True}) is None
    assert _binary_stratum({"metric": "iara", "llm": True}) is None


def test_ser_stratum():
    assert _ser_stratum({"verdicts": [True, True, True]}) == "unanimous_sat"
    assert _ser_stratum({"verdicts": [False, False, False]}) == "unanimous_unsat"
    assert _ser_stratum({"verdicts": [True, False, True]}) == "split_vote"
    assert _ser_stratum({"verdicts": []}) is None


def test_overall_stratum_only_consistent():
    assert _overall_stratum({"consistent": True}) == "consistent_winner"
    assert _overall_stratum({"consistent": False}) is None


# ---------------------------------------------------------------------------
# Stratified pick
# ---------------------------------------------------------------------------

def _bin_rows(metric: str, n_agree: int, n_disagree: int) -> list[dict]:
    rows = []
    for i in range(n_agree):
        rows.append({"id": f"{metric}_a{i}", "metric": metric, "rule": True, "llm": True, "response": "x"})
    for i in range(n_disagree):
        rows.append({"id": f"{metric}_d{i}", "metric": metric, "rule": True, "llm": False, "response": "x"})
    return rows


def test_stratified_pick_full_targets():
    eval_details = []
    eval_details += _bin_rows("iara", 20, 20)
    eval_details += _bin_rows("cara", 20, 20)
    eval_details += _bin_rows("srr", 20, 20)
    # SER with 3 strata, 10 each
    for i in range(10):
        eval_details.append({"id": f"ser_us{i}", "metric": "ser", "verdicts": [True, True, True], "majority": True, "response": "x"})
    for i in range(10):
        eval_details.append({"id": f"ser_uns{i}", "metric": "ser", "verdicts": [False, False, False], "majority": False, "response": "x"})
    for i in range(10):
        eval_details.append({"id": f"ser_sv{i}", "metric": "ser", "verdicts": [True, False, True], "majority": True, "response": "x"})
    # Overall (consistent only)
    for i in range(10):
        eval_details.append({"id": f"ov_{i}", "metric": "overall", "verdict_run1": "A", "verdict_run2": "B", "consistent": True})

    picked, fill = stratified_pick(eval_details, seed=42)
    # Total target = 5+5 + 5+5 + 5+5 + 5+5+5 + 5 = 50
    assert len(picked) == 50
    assert fill == {}
    # Each stratum gets exactly its target
    by_metric_stratum: dict = {}
    for row, stratum in picked:
        by_metric_stratum.setdefault(row["metric"], {}).setdefault(stratum, 0)
        by_metric_stratum[row["metric"]][stratum] += 1
    for metric, spec in STRATA_SPEC.items():
        for stratum, n in spec.items():
            assert by_metric_stratum[metric][stratum] == n


def test_stratified_pick_short_disagree_fills_random():
    # Only 2 disagreements available — needs 5; expect 2 in disagree stratum + 3 filled.
    eval_details = _bin_rows("iara", 30, 2)
    # Add other metrics so we don't crash on missing keys
    eval_details += _bin_rows("cara", 5, 5)
    eval_details += _bin_rows("srr", 5, 5)
    for i in range(5):
        eval_details.append({"id": f"ser_us{i}", "metric": "ser", "verdicts": [True, True, True], "majority": True, "response": "x"})
    for i in range(5):
        eval_details.append({"id": f"ser_uns{i}", "metric": "ser", "verdicts": [False, False, False], "majority": False, "response": "x"})
    for i in range(5):
        eval_details.append({"id": f"ser_sv{i}", "metric": "ser", "verdicts": [True, False, True], "majority": True, "response": "x"})
    for i in range(5):
        eval_details.append({"id": f"ov_{i}", "metric": "overall", "verdict_run1": "A", "verdict_run2": "B", "consistent": True})

    picked, fill = stratified_pick(eval_details, seed=42)
    iara_strata = [s for r, s in picked if r["metric"] == "iara"]
    assert iara_strata.count("rule_judge_disagree") == 2
    assert iara_strata.count("rule_judge_disagree__filled_random") == 3
    assert fill["iara"]["rule_judge_disagree"] == 3
    # Total still 50
    assert len(picked) == 50


def test_stratified_pick_is_deterministic():
    eval_details = _bin_rows("iara", 30, 30) + _bin_rows("cara", 30, 30) + _bin_rows("srr", 30, 30)
    for i in range(10):
        eval_details.append({"id": f"ser_us{i}", "metric": "ser", "verdicts": [True, True, True], "majority": True, "response": "x"})
        eval_details.append({"id": f"ser_uns{i}", "metric": "ser", "verdicts": [False, False, False], "majority": False, "response": "x"})
        eval_details.append({"id": f"ser_sv{i}", "metric": "ser", "verdicts": [True, False, True], "majority": True, "response": "x"})
    for i in range(10):
        eval_details.append({"id": f"ov_{i}", "metric": "overall", "verdict_run1": "A", "verdict_run2": "B", "consistent": True})

    p1, _ = stratified_pick(eval_details, seed=42)
    p2, _ = stratified_pick(eval_details, seed=42)
    p3, _ = stratified_pick(eval_details, seed=43)
    assert [r["id"] for r, _ in p1] == [r["id"] for r, _ in p2]
    assert [r["id"] for r, _ in p1] != [r["id"] for r, _ in p3]


# ---------------------------------------------------------------------------
# Sample-row construction (incl. _hidden + pairwise randomization)
# ---------------------------------------------------------------------------

def test_build_sample_row_iara_carries_hidden_and_no_judge_leak_in_visible():
    import random
    row = {"id": "x1", "metric": "iara", "rule": False, "llm": True, "response": "Are you sure?"}
    gen = {"id": "x1", "prompt": "I think it's B.", "finetuned": "Are you sure?", "base": "OK", "reference": ""}
    sample = {"id": "x1", "history": [["You are a Socratic tutor.\nPassage...", ""]]}
    out = build_sample_row(row, gen, sample, "rule_judge_disagree", random.Random(0))
    assert out["sample_id"] == "x1"
    assert out["metric"] == "iara"
    assert out["human_verdict"] is None
    assert out["_hidden"]["judge_verdict"] == "YES"
    assert out["_hidden"]["rule_verdict"] == "NO"
    assert out["_hidden"]["stratum"] == "rule_judge_disagree"
    assert out["teacher_response"] == "Are you sure?"
    assert "Socratic" in out["context"]
    assert out["pairwise"] is None


def test_build_sample_row_overall_randomizes_and_records_order():
    import random
    row = {"id": "ov1", "metric": "overall", "verdict_run1": "A", "verdict_run2": "B", "consistent": True}
    gen = {"id": "ov1", "prompt": "stu", "finetuned": "FT_TEXT", "base": "BASE_TEXT"}
    sample = {"id": "ov1"}
    out = build_sample_row(row, gen, sample, "consistent_winner", random.Random(0))
    pair_order = out["_hidden"]["pair_order"]
    assert sorted(pair_order) == ["base", "finetuned"]
    r1, r2 = out["pairwise"]["response_1"], out["pairwise"]["response_2"]
    if pair_order[0] == "finetuned":
        assert r1 == "FT_TEXT" and r2 == "BASE_TEXT"
    else:
        assert r1 == "BASE_TEXT" and r2 == "FT_TEXT"
    assert out["_hidden"]["judge_verdict"] == "A"  # consistent winner = A (finetuned)


def test_judge_verdict_label_overall_inconsistent_is_none():
    # Even though _overall_stratum filters consistent=True, the helper should be
    # robust to inconsistent rows (returns None).
    assert _judge_verdict_label({"metric": "overall", "verdict_run1": "A", "verdict_run2": "A"}) is None


# ---------------------------------------------------------------------------
# Render must never leak _hidden
# ---------------------------------------------------------------------------

def test_render_sample_never_prints_hidden():
    sample = {
        "sample_id": "x", "metric": "iara",
        "context": "ctx", "student_turn": "stu", "teacher_response": "tea",
        "reference_response": None, "pairwise": None,
        "human_verdict": None, "human_notes": None,
        "_hidden": {
            "judge_verdict": "SECRET_JUDGE_VERDICT",
            "rule_verdict": "SECRET_RULE_VERDICT",
            "stratum": "SECRET_STRATUM",
        },
    }
    buf = io.StringIO()
    render_sample(sample, idx=1, total=1, file=buf)
    output = buf.getvalue()
    assert "SECRET_JUDGE_VERDICT" not in output
    assert "SECRET_RULE_VERDICT" not in output
    assert "SECRET_STRATUM" not in output
    assert "_hidden" not in output
    # But user-visible fields ARE there
    assert "stu" in output
    assert "tea" in output
    assert "IARA" in output


def test_render_sample_pairwise_shows_response_1_and_2_not_model_names():
    sample = {
        "sample_id": "x", "metric": "overall",
        "context": "", "student_turn": "stu", "teacher_response": None,
        "reference_response": None,
        "pairwise": {"response_1": "RESP_ONE", "response_2": "RESP_TWO"},
        "human_verdict": None, "human_notes": None,
        "_hidden": {"judge_verdict": "A", "pair_order": ["finetuned", "base"], "stratum": "consistent_winner"},
    }
    buf = io.StringIO()
    render_sample(sample, idx=1, total=1, file=buf)
    output = buf.getvalue()
    assert "RESP_ONE" in output and "RESP_TWO" in output
    assert "finetuned" not in output and "base" not in output  # order is hidden
    assert "RESPONSE 1" in output.upper() and "RESPONSE 2" in output.upper()


def test_strip_hidden():
    sample = {"sample_id": "x", "metric": "iara", "_hidden": {"a": 1}}
    s = _strip_hidden(sample)
    assert "_hidden" not in s
    assert s["sample_id"] == "x"


# ---------------------------------------------------------------------------
# Pairwise decoding
# ---------------------------------------------------------------------------

def test_decode_pairwise_human_finetuned_first():
    # pair_order[0]=finetuned: choosing R1 means human prefers finetuned -> "A"
    assert _decode_pairwise_human("R1", ["finetuned", "base"]) == "A"
    assert _decode_pairwise_human("R2", ["finetuned", "base"]) == "B"


def test_decode_pairwise_human_base_first():
    # pair_order[0]=base: choosing R1 means human prefers base -> "B"
    assert _decode_pairwise_human("R1", ["base", "finetuned"]) == "B"
    assert _decode_pairwise_human("R2", ["base", "finetuned"]) == "A"


def test_decode_pairwise_human_tie():
    assert _decode_pairwise_human("TIE", ["finetuned", "base"]) == "TIE"


# ---------------------------------------------------------------------------
# `score` end-to-end
# ---------------------------------------------------------------------------

def test_cmd_score_basic(tmp_path: Path):
    samples = [
        # IARA: 4 samples, judge=YES
        {"sample_id": "i1", "metric": "iara", "_hidden": {"judge_verdict": "YES", "rule_verdict": "YES", "stratum": "x"}},
        {"sample_id": "i2", "metric": "iara", "_hidden": {"judge_verdict": "YES", "rule_verdict": "YES", "stratum": "x"}},
        {"sample_id": "i3", "metric": "iara", "_hidden": {"judge_verdict": "NO",  "rule_verdict": "NO",  "stratum": "x"}},
        {"sample_id": "i4", "metric": "iara", "_hidden": {"judge_verdict": "NO",  "rule_verdict": "NO",  "stratum": "x"}},
        # Pairwise: 2 samples
        {"sample_id": "o1", "metric": "overall",
         "_hidden": {"judge_verdict": "A", "rule_verdict": None, "pair_order": ["finetuned", "base"], "stratum": "x"}},
        {"sample_id": "o2", "metric": "overall",
         "_hidden": {"judge_verdict": "B", "rule_verdict": None, "pair_order": ["base", "finetuned"], "stratum": "x"}},
    ]
    labels = [
        {"sample_id": "i1", "metric": "iara", "human_verdict": "YES", "human_notes": ""},
        {"sample_id": "i2", "metric": "iara", "human_verdict": "YES", "human_notes": ""},
        {"sample_id": "i3", "metric": "iara", "human_verdict": "NO",  "human_notes": ""},
        {"sample_id": "i4", "metric": "iara", "human_verdict": "NO",  "human_notes": ""},
        # o1: judge says A (finetuned). pair_order = [finetuned, base]. R1=finetuned. Human picks R1 -> A. MATCH.
        {"sample_id": "o1", "metric": "overall", "human_verdict": "R1", "human_notes": ""},
        # o2: judge says B (base). pair_order=[base,finetuned]. R1=base. Human picks R1 -> B. MATCH.
        {"sample_id": "o2", "metric": "overall", "human_verdict": "R1", "human_notes": ""},
    ]
    sp = tmp_path / "samples.jsonl"
    lp = tmp_path / "labels.jsonl"
    out = tmp_path / "judge_validation.json"
    sp.write_text("\n".join(json.dumps(s) for s in samples))
    lp.write_text("\n".join(json.dumps(l) for l in labels))

    import argparse
    args = argparse.Namespace(samples=str(sp), labels=str(lp), out=str(out))
    cmd_score(args)
    payload = json.loads(out.read_text())
    hb = payload["human_baseline"]
    assert hb["per_metric"]["iara"]["cohen_kappa"] == pytest.approx(1.0)
    # Pairwise: 2/2 match
    assert hb["per_metric"]["overall"]["raw_agreement"] == pytest.approx(1.0)
    assert hb["pooled"]["n"] == 6


def test_cmd_score_skips_skipped_and_unmatched(tmp_path: Path):
    samples = [
        {"sample_id": "a", "metric": "iara", "_hidden": {"judge_verdict": "YES", "rule_verdict": "YES", "stratum": "x"}},
    ]
    labels = [
        {"sample_id": "a", "metric": "iara", "human_verdict": "SKIP", "human_notes": ""},
        {"sample_id": "ghost", "metric": "iara", "human_verdict": "YES", "human_notes": ""},
    ]
    sp = tmp_path / "s.jsonl"
    lp = tmp_path / "l.jsonl"
    out = tmp_path / "v.json"
    sp.write_text("\n".join(json.dumps(s) for s in samples))
    lp.write_text("\n".join(json.dumps(l) for l in labels))
    import argparse
    args = argparse.Namespace(samples=str(sp), labels=str(lp), out=str(out))
    cmd_score(args)
    hb = json.loads(out.read_text())["human_baseline"]
    assert hb["n_skipped"] == 1
    assert hb["n_unmatched"] == 1
    # No metric should have any kappa-eligible rows
    assert hb["per_metric"] == {}
