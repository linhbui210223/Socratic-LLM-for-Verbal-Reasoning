#!/usr/bin/env python3
"""Compile ablation results into summary table."""

import json


def extract(report):
    """Extract metrics from a report."""
    return {
        "iara": report["iara"]["llm_judge"],
        "cara": report["cara"]["llm_judge"],
        "srr": report["srr"]["llm_judge"],
        "ser": report["ser"]["llm_judge"],
        "rouge1": report["lexical"]["finetuned"]["rouge1"],
        "bleu4": report["lexical"]["finetuned"]["bleu4"],
    }


results = {}

# Load baseline
with open("training/eval_results/report.json") as f:
    results["baseline"] = extract(json.load(f))

# Load ablations
for run_name in ["no_dia_s", "no_incorrect", "no_correct", "no_irrelevant", "no_question"]:
    path = f"training/eval_results/ablations/{run_name}/report.json"
    try:
        with open(path) as f:
            results[run_name] = extract(json.load(f))
    except FileNotFoundError:
        print(f"MISSING: {path}")
        results[run_name] = None

# Save summary JSON
with open("training/eval_results/ablation_summary.json", "w") as f:
    json.dump(results, f, indent=2)

# Print ASCII table
base = results["baseline"]
labels = {
    "baseline": "Baseline      ",
    "no_dia_s": "w/o all Dia_S ",
    "no_incorrect": "w/o Incorrect ",
    "no_correct": "w/o Correct   ",
    "no_irrelevant": "w/o Irrelevant",
    "no_question": "w/o Question  ",
}

print(
    f"\n{'Run':<15}| {'IARA':>6} | {'ΔIARA':>6} | {'CARA':>6} | {'ΔCARA':>6} | {'SRR':>6} | {'ΔSRR':>6} | {'SER':>6} | {'ΔSER':>6}"
)
print("-" * 85)

for key, label in labels.items():
    r = results.get(key)
    if r is None:
        print(f"{label} | MISSING")
        continue

    d = {m: (r[m] - base[m] if key != "baseline" else None) for m in ["iara", "cara", "srr", "ser"]}

    def fmt_delta(v):
        if v is None:
            return "  -   "
        return f"{v:+.3f}"

    print(
        f"{label} | {r['iara']:.3f} | {fmt_delta(d['iara'])} | {r['cara']:.3f} | {fmt_delta(d['cara'])} | {r['srr']:.3f} | {fmt_delta(d['srr'])} | {r['ser']:.3f} | {fmt_delta(d['ser'])}"
    )

# Also include ROUGE/BLEU
print("\n" + "=" * 85)
print(f"{'Lexical Metrics':15}| {'ROUGE-1':>6} | {'ΔROUGE1':>7} | {'BLEU-4':>6} | {'ΔBLEU4':>7}")
print("-" * 85)

for key, label in labels.items():
    r = results.get(key)
    if r is None:
        continue

    d_r1 = r["rouge1"] - base["rouge1"] if key != "baseline" else None
    d_b4 = r["bleu4"] - base["bleu4"] if key != "baseline" else None

    def fmt_delta(v):
        if v is None:
            return "  -   "
        return f"{v:+.4f}"

    print(f"{label} | {r['rouge1']:.4f} | {fmt_delta(d_r1):>7} | {r['bleu4']:.4f} | {fmt_delta(d_b4):>7}")

print(f"\nSummary saved to: training/eval_results/ablation_summary.json")
