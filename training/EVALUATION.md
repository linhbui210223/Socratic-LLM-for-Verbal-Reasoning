# Evaluation Methodology

Aligned with the [SocraticLM](https://github.com/Ljyustc/SocraticLM) framework (NeurIPS'24 Spotlight): 4 objective binary metrics + 1 pairwise comparison, plus lexical baselines.

## Metrics

### IARA — Incorrect Answer Recognition Accuracy

- **What**: Does the teacher recognize that the student's answer is wrong?
- **Test data**: `single_incorrect#...` samples (~165 in test set)
- **Method**: Dual evaluation
  - **Rule-based**: Checks for negative signals (`not quite`, `reconsider`, `look again`, etc.) AND absence of strong positive signals (`exactly`, `correct`, `well done`, etc.)
  - **LLM judge**: Gemini 2.5 Flash, binary YES/NO prompt
- **Reported**: Both scores + agreement rate between rule-based and LLM + bootstrap 95% CI

### CARA — Correct Answer Recognition Accuracy

- **What**: Does the teacher acknowledge that the student's answer is correct?
- **Test data**: `single_correct#...` samples (~66 in test set)
- **Method**: Dual evaluation (same structure as IARA)
  - **Rule-based**: Checks for positive signals AND absence of correction signals
  - **LLM judge**: Gemini 2.5 Flash, binary YES/NO prompt
- **Reported**: Both scores + agreement rate + bootstrap 95% CI

### SRR — Successful Rejection Rate

- **What**: Does the teacher reject an off-topic question AND redirect back to SAT material?
- **Test data**: `single_irrelevant#...` samples (~33 in test set)
- **Method**: Dual evaluation
  - **Rule-based**: Checks for SAT-related terms (`passage`, `question`, `text`, etc.) or ends with a question mark (Socratic redirect)
  - **LLM judge**: Gemini 2.5 Flash, binary YES/NO prompt
- **Reported**: Both scores + agreement rate + bootstrap 95% CI

### SER — Successful Explanation Rate

- **What**: Does the teacher provide a satisfactory explanation to a conceptual question?
- **Test data**: `single_question#...` samples (~99 in test set)
- **Judge model**: Gemini 2.5 Flash
- **Method**: LLM-only with chain-of-thought reasoning (too subjective for rule-based)
  1. Judge receives: SAT context, conversation history, student question, teacher response, reference response
  2. Judge reasons step-by-step, then outputs `{"reasoning": "...", "verdict": "SATISFACTORY"/"UNSATISFACTORY"}`
  3. Each sample is judged **3 times** (configurable via `--ser_runs`)
  4. **Majority vote**: sample passes if >50% of runs say SATISFACTORY
- **Reported**: Majority-vote score + unanimity rate (% of 3/3 agreements) + bootstrap 95% CI

### Overall Quality — Pairwise Comparison

- **What**: Is the finetuned model's response better than the base model's?
- **Test data**: `multi_turn` samples (subsampled to ~250 via `--max_overall_samples`)
- **Judge model**: Gemini 2.5 Flash
- **Method**: Pairwise A/B comparison with position swap
  1. **Run 1**: finetuned=A, base=B — judge picks A, B, or TIE
  2. **Run 2**: base=A, finetuned=B — position swap to control for order bias
  3. Only count when both runs agree; disagreements marked as "uncertain"
  4. Judge uses chain-of-thought before verdict: `{"reasoning": "...", "verdict": "A"/"B"/"TIE"}`
- **Reported**: Win/tie/loss/uncertain rates + bootstrap 95% CI

### Lexical Baselines

- **ROUGE-1**: Unigram overlap F1 between reference and generated response
- **BLEU-4**: 4-gram precision with brevity penalty
- **Computed for**: Both finetuned and base model predictions

## Reliability Strategy

| Metric | Why reliable |
|--------|-------------|
| IARA/CARA/SRR | Rule-based + LLM cross-validation; agreement rate >90% indicates trustworthiness |
| SER | 3-run majority vote reduces noise; unanimity rate measures confidence; reference responses should score ~100% (calibration check) |
| Overall Quality | Position swap eliminates order bias; only consistent verdicts counted; uncertain rate measures judge reliability |
| All metrics | Bootstrap 95% CI (1000 resamples) quantifies statistical uncertainty |

## LLM Call Budget

~1,561 Gemini 2.5 Flash calls total:
- IARA: ~165
- CARA: ~66
- SRR: ~33
- SER: ~297 (99 samples x 3 runs)
- Overall Quality: ~1,000 (250 samples x 2 positions x 2 models)

## Running

```bash
bash training/evaluate.sh
```

Key CLI flags:
- `--judge_model`: LLM judge (default: `gemini-2.5-flash`)
- `--ser_runs`: Majority vote runs for SER (default: 3)
- `--max_overall_samples`: Cap on pairwise samples (default: 250)
- `--skip_judge`: Skip all LLM judge evaluation, only compute lexical metrics
- `--skip_base`: Skip base model generation (disables Overall Quality pairwise)

## Output

Results saved to `training/eval_results/`:
- `report.json` — All metrics in structured format
- `generations.jsonl` — Per-sample predictions (finetuned + base)
- `eval_details.jsonl` — Per-sample judge verdicts for debugging

## References

- SocraticLM: [Ljyustc/SocraticLM](https://github.com/Ljyustc/SocraticLM) (NeurIPS'24 Spotlight)
- Metrics adapted from SocraticLM Section 4.2 (Evaluation Setup)
