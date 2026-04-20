# Workspace Instructions

This repository generates Socratic SAT Reading Comprehension dialogues with a LangGraph pipeline.

## Authoritative Reference

See `CLAUDE.md` for comprehensive guidance on architecture, commands, and conventions.

This file documents the **audit checklist** for termination logic — the critical requirement not fully covered elsewhere.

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
