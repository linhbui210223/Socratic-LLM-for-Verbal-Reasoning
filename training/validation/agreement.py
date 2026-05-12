"""Cohen's kappa and agreement reporting for judge validation.

No external dependencies (sklearn deliberately avoided to keep deps minimal).
Handles binary (YES/NO) and multi-class nominal labels.
"""
from __future__ import annotations

from collections import Counter


def cohen_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    """Standard Cohen's kappa for two raters with categorical labels.

    Returns kappa in [-1, 1]. Raises ValueError on length mismatch or n < 2.

    Edge cases:
    - If expected agreement (p_e) is exactly 1.0 (one rater put everything in
      one category and the other matched the same single category), the formula
      is undefined — return 1.0 if observed agreement is also 1.0, else 0.0.
    """
    if len(labels_a) != len(labels_b):
        raise ValueError(
            f"label lists differ in length: {len(labels_a)} vs {len(labels_b)}"
        )
    n = len(labels_a)
    if n < 2:
        raise ValueError("need at least 2 samples to compute Cohen's kappa")

    categories = sorted(set(labels_a) | set(labels_b))
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n

    count_a = Counter(labels_a)
    count_b = Counter(labels_b)
    expected = sum((count_a[c] / n) * (count_b[c] / n) for c in categories)

    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0

    return (observed - expected) / (1.0 - expected)


def _interpret_kappa(kappa: float) -> str:
    """Landis & Koch (1977) interpretation thresholds."""
    if kappa < 0.0:
        return "poor"
    if kappa < 0.21:
        return "slight"
    if kappa < 0.41:
        return "fair"
    if kappa < 0.61:
        return "moderate"
    if kappa < 0.81:
        return "substantial"
    return "almost perfect"


def binary_classification_metrics(
    gold: list[str], pred: list[str], positive_label: str = "YES"
) -> dict:
    """Precision, recall, F1 treating `gold` as ground truth and `pred` as predictions.

    Positive class defaults to "YES" (axis fired). When the denominator is 0:
    precision is 0.0 if no positives predicted, recall is 0.0 if no positives in gold,
    F1 is 0.0 when P+R == 0.
    """
    tp = sum(1 for g, p in zip(gold, pred) if g == positive_label and p == positive_label)
    fp = sum(1 for g, p in zip(gold, pred) if g != positive_label and p == positive_label)
    fn = sum(1 for g, p in zip(gold, pred) if g == positive_label and p != positive_label)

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
        "positive_label": positive_label,
    }


def agreement_report(
    labels_a: list[str], labels_b: list[str], positive_label: str = "YES"
) -> dict:
    """Returns {n, raw_agreement, cohen_kappa, confusion_matrix, interpretation,
    precision, recall, f1}.

    `labels_a` is treated as the gold reference (e.g. rule-based) and `labels_b`
    as the predictions (e.g. LLM judge) for precision/recall/F1.
    `confusion_matrix` is a nested dict: a_label -> b_label -> count.
    Raises ValueError if lengths mismatch. Returns kappa=0.0 when n < 2.
    """
    if len(labels_a) != len(labels_b):
        raise ValueError("label lists differ in length")
    n = len(labels_a)

    raw = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n if n else 0.0

    if n >= 2:
        kappa = cohen_kappa(labels_a, labels_b)
    else:
        kappa = 0.0

    categories = sorted(set(labels_a) | set(labels_b))
    confusion: dict[str, dict[str, int]] = {a: {b: 0 for b in categories} for a in categories}
    for a, b in zip(labels_a, labels_b):
        confusion[a][b] += 1

    cls = binary_classification_metrics(labels_a, labels_b, positive_label=positive_label)

    return {
        "n": n,
        "raw_agreement": raw,
        "cohen_kappa": kappa,
        "confusion_matrix": confusion,
        "interpretation": _interpret_kappa(kappa),
        "precision": cls["precision"],
        "recall": cls["recall"],
        "f1": cls["f1"],
        "tp": cls["tp"],
        "fp": cls["fp"],
        "fn": cls["fn"],
        "positive_label": cls["positive_label"],
    }
