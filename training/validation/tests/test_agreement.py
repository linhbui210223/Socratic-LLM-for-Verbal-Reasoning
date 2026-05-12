"""Unit tests for cohen_kappa and agreement_report.

Hand-computed fixtures (see comments) verify the formula directly.
"""
from __future__ import annotations

import math

import pytest

from training.validation.agreement import agreement_report, cohen_kappa


def test_cohen_kappa_perfect_agreement():
    # All raters agree => p_o = 1, kappa = 1.
    a = ["YES", "YES", "NO", "NO"]
    b = ["YES", "YES", "NO", "NO"]
    assert cohen_kappa(a, b) == pytest.approx(1.0)


def test_cohen_kappa_perfect_disagreement():
    # p_o = 0, marginals symmetric (YES=2,NO=2 each) => p_e = 0.5,
    # kappa = (0 - 0.5) / (1 - 0.5) = -1.
    a = ["YES", "YES", "NO", "NO"]
    b = ["NO", "NO", "YES", "YES"]
    assert cohen_kappa(a, b) == pytest.approx(-1.0)


def test_cohen_kappa_chance_agreement_is_zero():
    # 8 samples; both raters split YES/NO 50/50; observed agreement = chance.
    # a: YYYYNNNN, b: YNYNYNYN -> 4 matches out of 8 = 0.5.
    # marginals: a: 4/4, b: 4/4 -> p_e = 0.25 + 0.25 = 0.5.
    # kappa = (0.5 - 0.5) / (1 - 0.5) = 0.
    a = ["YES", "YES", "YES", "YES", "NO", "NO", "NO", "NO"]
    b = ["YES", "NO", "YES", "NO", "YES", "NO", "YES", "NO"]
    assert cohen_kappa(a, b) == pytest.approx(0.0, abs=1e-9)


def test_cohen_kappa_handles_unanimous_single_class():
    # Both raters always say YES. Expected agreement = 1.0; observed = 1.0.
    # Formula is undefined; convention: return 1.0.
    a = ["YES", "YES", "YES"]
    b = ["YES", "YES", "YES"]
    assert cohen_kappa(a, b) == pytest.approx(1.0)


def test_cohen_kappa_length_mismatch_raises():
    with pytest.raises(ValueError):
        cohen_kappa(["YES"], ["YES", "NO"])


def test_cohen_kappa_too_few_samples_raises():
    with pytest.raises(ValueError):
        cohen_kappa(["YES"], ["YES"])


def test_agreement_report_shape_and_values():
    a = ["YES", "YES", "NO", "NO", "YES"]
    b = ["YES", "NO", "NO", "NO", "YES"]
    # raw agreement: matches at 0,2,3,4 -> 4/5 = 0.8
    rep = agreement_report(a, b)
    assert rep["n"] == 5
    assert rep["raw_agreement"] == pytest.approx(0.8)
    assert "cohen_kappa" in rep
    assert rep["interpretation"] in {
        "poor", "slight", "fair", "moderate", "substantial", "almost perfect"
    }
    cm = rep["confusion_matrix"]
    # a=YES, b=YES: count 2 (indices 0, 4)
    # a=YES, b=NO: count 1 (index 1)
    # a=NO,  b=NO: count 2 (indices 2, 3)
    # a=NO,  b=YES: count 0
    assert cm["YES"]["YES"] == 2
    assert cm["YES"]["NO"] == 1
    assert cm["NO"]["NO"] == 2
    assert cm["NO"]["YES"] == 0


def test_interpretation_landis_koch_thresholds():
    # κ = 1.0 for perfect agreement -> "almost perfect"
    rep = agreement_report(["YES"] * 5 + ["NO"] * 5, ["YES"] * 5 + ["NO"] * 5)
    assert rep["interpretation"] == "almost perfect"

    # κ = 0 -> "slight" (0.0 ≤ κ < 0.21)
    rep = agreement_report(
        ["YES", "YES", "YES", "YES", "NO", "NO", "NO", "NO"],
        ["YES", "NO", "YES", "NO", "YES", "NO", "YES", "NO"],
    )
    assert rep["interpretation"] == "slight"


def test_three_class_labels():
    # Ternary labels (A/B/TIE) — kappa formula must handle multi-class.
    a = ["A", "A", "B", "B", "TIE"]
    b = ["A", "A", "B", "TIE", "TIE"]
    rep = agreement_report(a, b)
    assert rep["n"] == 5
    assert rep["raw_agreement"] == pytest.approx(4 / 5)
    assert math.isfinite(rep["cohen_kappa"])
