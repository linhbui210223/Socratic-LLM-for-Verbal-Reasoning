#!/usr/bin/env bash
#
# Track D — Three-phase orchestrator for the full eval + judge-validation pipeline.
#
# Phase 1 (automated, ~30 min on GPU + ~$5-10 Gemini API):
#   Runs evaluate.py to produce report.json, eval_details.jsonl, generations.jsonl.
#   Skip with: SKIP_HEADLINE=1 (use existing artifacts).
#
# Phase 2 (automated, ~15 min + ~$2 frontier API):
#   Runs Track C cross-model with Gemini Pro + GPT-4.1.
#   Skip individual models with: SKIP_PRO=1, SKIP_GPT41=1.
#
# Phase 3 (manual, ~3 hours human time):
#   Prints labeling commands. Pauses for the user. Cannot be automated.
#
# Phase 4 (automated, instant):
#   Runs report.py to merge all per-track artifacts into judge_validation_merged.json.
#
# Usage:
#   bash training/validation/run_all.sh
#   SKIP_HEADLINE=1 bash training/validation/run_all.sh        # skip phase 1
#   SKIP_HEADLINE=1 SKIP_PRO=1 bash training/validation/run_all.sh
#
# Prerequisites:
#   - GOOGLE_API_KEY in .env (always required)
#   - OPENAI_API_KEY in .env (for GPT-4.1; can SKIP_GPT41=1)
#   - GPU available for phase 1 (Qwen2.5-7B base + LoRA adapter)
#   - Adapter weights at training/checkpoints/ (or override with --adapter_path)

set -euo pipefail

# --- Config (override via env) ---
EVAL_DETAILS="${EVAL_DETAILS:-training/eval_results/eval_details.jsonl}"
GENERATIONS="${GENERATIONS:-training/eval_results/generations.jsonl}"
TEST_FILE="${TEST_FILE:-training/data/test_dialogue.jsonl}"
SEED="${SEED:-42}"
SUBSAMPLE_FRAC="${SUBSAMPLE_FRAC:-0.10}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

color() { printf "\033[1;%sm%s\033[0m\n" "$1" "$2"; }
phase() { echo; color 36 "==================================================================="; color 36 "  $1"; color 36 "==================================================================="; }
note()  { color 33 "  -> $1"; }
ok()    { color 32 "  ✓ $1"; }
fail()  { color 31 "  ✗ $1"; exit 1; }

# ===========================================================================
# Phase 1 — Headline eval
# ===========================================================================
phase "Phase 1 / 4 — Headline eval (Tracks A baseline + report.json)"

if [[ "${SKIP_HEADLINE:-0}" == "1" ]]; then
  note "SKIP_HEADLINE=1 set — skipping. Using existing $GENERATIONS / $EVAL_DETAILS / report.json."
  [[ -f training/eval_results/report.json ]] || fail "report.json not found and SKIP_HEADLINE=1. Either remove the skip or run evaluate.py first."
  [[ -f "$GENERATIONS" ]] || fail "$GENERATIONS not found and SKIP_HEADLINE=1."
else
  note "Running training/evaluate.py (CoT prompts, V2 pairwise, K=3 SER)."
  note "Cost: ~\$5-10 Gemini API. Wall time: ~30 min on GPU."
  python training/evaluate.py \
    --judge_prompt_mode cot \
    --pairwise_prompt_version v2
  ok "Phase 1 complete: report.json, eval_details.jsonl, generations.jsonl produced."
fi

# ===========================================================================
# Phase 2 — Track C cross-model
# ===========================================================================
phase "Phase 2 / 4 — Track C cross-model validation (frontier judges)"

if [[ "${SKIP_PRO:-0}" != "1" ]]; then
  note "Running cross-model with Gemini 2.5 Pro (n≈97, ~\$2)."
  python -m training.validation.cross_model \
    --eval_details "$EVAL_DETAILS" \
    --generations "$GENERATIONS" \
    --test_file "$TEST_FILE" \
    --frontier_model gemini-2.5-pro \
    --subsample_frac "$SUBSAMPLE_FRAC" \
    --seed "$SEED" \
    --out training/eval_results/cross_model_verdicts.jsonl \
    --summary_out training/eval_results/cross_model_summary.json \
    --sleep 0.3
  ok "Pro complete."
else
  note "SKIP_PRO=1 — skipping Gemini Pro."
fi

if [[ "${SKIP_GPT41:-0}" != "1" ]]; then
  if ! grep -q "^OPENAI_API_KEY=" .env 2>/dev/null; then
    note "OPENAI_API_KEY not in .env — skipping GPT-4.1. Set the key or run with SKIP_GPT41=1 to silence this."
  else
    note "Running cross-model with GPT-4.1 (n≈97, ~\$0.40)."
    python -m training.validation.cross_model \
      --eval_details "$EVAL_DETAILS" \
      --generations "$GENERATIONS" \
      --test_file "$TEST_FILE" \
      --frontier_model gpt-4.1 \
      --subsample_frac "$SUBSAMPLE_FRAC" \
      --seed "$SEED" \
      --out training/eval_results/cross_model_verdicts_gpt41.jsonl \
      --summary_out training/eval_results/cross_model_summary_gpt41.json \
      --sleep 0.5
    ok "GPT-4.1 complete."
  fi
else
  note "SKIP_GPT41=1 — skipping GPT-4.1."
fi

# ===========================================================================
# Phase 3 — Track B human labeling (manual)
# ===========================================================================
phase "Phase 3 / 4 — Track B human-baseline labeling (MANUAL — cannot automate)"

cat <<'EOF'

  Track B requires interactive human labeling — there is no shortcut. Two sample
  sets need labeling for the four-corner validation matrix.

  --- 3a. Stratified sample (boundary stress test, ~90 min) ---

  python -m training.validation.human_baseline sample \
      --eval_details training/eval_results/eval_details.jsonl \
      --generations training/eval_results/generations.jsonl \
      --test_file   training/data/test_dialogue.jsonl \
      --out         training/eval_results/human_baseline_samples.jsonl \
      --seed 42 --strategy stratified

  python -m training.validation.human_baseline label \
      --samples training/eval_results/human_baseline_samples.jsonl \
      --out     training/eval_results/human_baseline_labels.jsonl \
      --resume

  python -m training.validation.human_baseline score \
      --samples training/eval_results/human_baseline_samples.jsonl \
      --labels  training/eval_results/human_baseline_labels.jsonl \
      --out     training/eval_results/judge_validation.json

  --- 3b. Random sample (full-distribution κ, ~90 min) ---

  python -m training.validation.human_baseline sample \
      --eval_details training/eval_results/eval_details.jsonl \
      --generations training/eval_results/generations.jsonl \
      --test_file   training/data/test_dialogue.jsonl \
      --out         training/eval_results/human_baseline_random_samples.jsonl \
      --seed 42 --strategy random

  python -m training.validation.human_baseline label \
      --samples training/eval_results/human_baseline_random_samples.jsonl \
      --out     training/eval_results/human_baseline_random_labels.jsonl \
      --resume

  python -m training.validation.human_baseline score \
      --samples training/eval_results/human_baseline_random_samples.jsonl \
      --labels  training/eval_results/human_baseline_random_labels.jsonl \
      --out     training/eval_results/judge_validation_random.json

  When both sets are scored, re-run this script to trigger Phase 4 (the merge):
    SKIP_HEADLINE=1 SKIP_PRO=1 SKIP_GPT41=1 bash training/validation/run_all.sh

EOF

# Check if both Track B outputs exist; if so, proceed to Phase 4 automatically.
if [[ -f training/eval_results/judge_validation.json && \
      -f training/eval_results/judge_validation_random.json ]]; then
  ok "Both Track B outputs present — proceeding to Phase 4."
else
  note "Track B outputs not yet present. Phase 4 will be skipped this run."
  note "After labeling completes, re-run with SKIP_HEADLINE=1 SKIP_PRO=1 SKIP_GPT41=1 to merge."
  exit 0
fi

# ===========================================================================
# Phase 4 — Merge into judge_validation_merged.json
# ===========================================================================
phase "Phase 4 / 4 — Merge all per-track artifacts (Track D)"

python -m training.validation.report \
  --eval_results_dir training/eval_results \
  --out training/eval_results/judge_validation_merged.json

ok "Pipeline complete. Final artifacts:"
echo "    training/eval_results/report.json                       (Track A + headline)"
echo "    training/eval_results/judge_validation.json             (Track B stratified)"
echo "    training/eval_results/judge_validation_random.json      (Track B random)"
echo "    training/eval_results/cross_model_summary.json          (Track C Pro)"
echo "    training/eval_results/cross_model_summary_gpt41.json    (Track C GPT-4.1)"
echo "    training/eval_results/judge_validation_merged.json      (Track D merged)"
echo
echo "  See RESULTS.md for the synthesis."
