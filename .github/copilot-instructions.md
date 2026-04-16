# Workspace Instructions

This repository generates Socratic SAT Reading Comprehension dialogues with a LangGraph pipeline.

## What To Preserve

- Keep the state contract in `src/state.py` stable unless a change clearly requires it.
- Treat `history` as the canonical dialogue record.
- Keep `teacher_draft` as intermediate state only; the Dean node is responsible for the final teacher message.
- Preserve the `[END]` termination convention used by `src/agents.py` and `src/graph.py`.
- Keep student behavior aligned with the six built-in cognitive profiles in `main.py`.

## Build And Run

- Main generation pipeline: `python main.py`
- Legacy closing-turn repair pipeline: `python fix_legacy_dialogues.py`
- Required environment variable: `GOOGLE_API_KEY` in `.env`
- Default audit mode: `DTS_DEAN_MODE=review_only`

## Key Entry Points

- `main.py` loads the SAT examples, runs the pipeline, and writes synthesized output.
- `src/agents.py` defines the Student, Teacher, and Dean nodes.
- `src/graph.py` defines the loop and termination logic.
- `src/state.py` defines the shared `DTSState` schema.
- `pipeline/dialogue/pipeline.py` runs one DTS dialogue instance.
- `pipeline/dialogue/processing.py` handles variant retries and quality gating.

## Termination Logic (Audit-Critical)

- Preferred close trigger: student is in situation `(6)` and explicitly states the correct answer choice (A/B/C/D).
- Accepted fallback trigger: explicit correct answer choice alone can close when situation labeling is noisy.
- Closing mode is also required when the student has clearly completed the reasoning steps.
- In closing mode, teacher output must: validate answer, briefly explain why, add a short wrap-up, and append `[END]`.
- In closing mode, teacher output must not: ask any new question, introduce new steps, or reopen elimination.
- Final closing text must not contain a question mark.
- Dean/graph flow must convert `[END]` into `is_terminated=True` and stop the loop.

## Audit Checklist

- Confirm `history` is the only exported dialogue source.
- Confirm `teacher_draft` is intermediate and not the canonical final turn.
- Confirm no extra student turn appears after a valid closing teacher turn.
- Confirm legacy fixes modify only required final turns instead of regenerating full dialogues.

## Working Rules

- Prefer small, focused changes that preserve the existing dialogue flow.
- When changing prompts or node behavior, keep the Socratic style intact: guide with questions, do not reveal the answer directly.
- Do not introduce new external assumptions into the generated dialogues; stay grounded in the passage and answer choices.
- If you need setup or usage details, link to the project docs instead of duplicating them here.

## Useful Docs

- `README.md` for the full project overview.
- `QUICK_START.md` for setup and run steps.
- `IMPLEMENTATION_SUMMARY.md` for implementation notes.
- `PROJECT_OVERVIEW.txt` for a concise architecture summary.
- `STRUCTURE.md` for the refactored module layout.
- `FIX_LEGACY_README.md` for legacy close-turn repair workflow.
- `.github/skills/dts-core-reference/SKILL.md` for detailed DTS logic and termination-reference guidance.