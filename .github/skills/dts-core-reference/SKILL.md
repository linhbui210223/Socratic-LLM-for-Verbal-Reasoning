---
name: dts-core-reference
description: "Use when you need the core logic of this SAT DTS repository, including state invariants, Student/Teacher/Dean responsibilities, termination rules, and the legacy closing-turn repair workflow for synthesized_dialogues.json."
argument-hint: "Ask for: architecture recap, node behavior, termination checks, or legacy dialogue fix steps"
user-invocable: true
---

# DTS Core Reference

## What This Skill Produces
- A concise, reliable reference of how this repo works.
- A decision-based workflow for generating or repairing dialogues.
- Completion checks to verify outputs match DTS and Socratic constraints.

## When To Use
- You need a fast architecture recap before making code edits.
- You need to reason about dialogue bugs in Teacher or Dean behavior.
- You need to repair legacy dialogue endings without regenerating full dialogues.
- You need a validation checklist before accepting synthesized outputs.

## Repo Essence
- Goal: synthesize SAT Socratic dialogues with a LangGraph pipeline.
- Canonical dialogue record: history.
- Teacher writes intermediate output to teacher_draft.
- Dean owns final teacher message in normal flow.
- End-of-session convention uses [END] as the hard termination signal.

## DTS State Contract
Treat these as stable unless a change is required across the pipeline.
- history: canonical list of turns.
- teacher_draft: intermediate teacher content before review/finalization.
- is_terminated: graph stop flag.
- last_student_situation: latest classified student state, especially (6) for lightbulb.
- student_situations: trace of trajectory across turns.

## Node Responsibilities
- Student node:
  - Emits short student responses tied to one of six situations.
  - Should converge toward situation (6) by later turns.
- Teacher node:
  - Uses Socratic guidance in non-closing mode.
  - In closing mode, must stop asking questions and finish with [END].
- Dean node:
  - Reviews/finalizes teacher output (normal mode).
  - Handles [END] cleanup and termination behavior in review-only flow.

## Termination Decision Logic
Use this branching logic when implementing or reviewing close behavior.

1. Check close trigger.
- Preferred trigger for closure:
  - Student is in situation (6), and
  - Student explicitly states the correct answer choice (A/B/C/D).
- Accepted fallback trigger:
  - Student explicitly states the correct answer choice even if situation labeling is noisy.
- Also trigger closure when:
  - Student has successfully completed reasoning steps.

2. If close trigger is false:
- Stay in Socratic mode.
- Ask one focused next-step question.
- Do not terminate.

3. If close trigger is true:
- Enter closing mode.
- Teacher response must:
  - Validate the answer.
  - Briefly explain why the logic is correct using passage evidence.
  - Give a short wrap-up.
  - Append exactly [END] at the end.
- Teacher response must not:
  - Contain a question mark.
  - Introduce a new step.
  - Reopen elimination or further probing.

## Closing Prompt Contract
Use a strict prompt that forces:
- concise 2-4 short sentences,
- no question,
- exact [END] suffix,
- validation + reason + wrap-up structure.

## Legacy Dialogue Repair Workflow
Use this when fixing synthesized_dialogues.json in-place.

1. Define scope.
- Process SAT_train_268 through SAT_train_788.

2. Detect candidates.
- For each dialogue variant, find last student and last teacher turns.
- Primary candidate if:
  - student user_type is (6),
  - student explicitly states the correct choice,
  - trailing teacher message still behaves like non-closing mode.
- Fallback candidate if:
  - student explicitly states the correct choice,
  - trailing teacher message still behaves like non-closing mode,
  - and user_type metadata is missing or inconsistent.

3. Detect violations.
- Violation signals include:
  - question mark in final teacher text,
  - wording that asks for one more justification or elimination round,
  - no [END] in intended final close.

4. Regenerate final close via LLM.
- Use closing prompt contract.
- Ensure [END] exists even if model forgets.

5. Apply minimal edit.
- Replace only the problematic final teacher text.
- Avoid regenerating earlier turns unless required.

6. Validate after edit.
- Final teacher text has no question mark.
- Final teacher text ends with [END].
- Final teacher text includes: confirmation, brief reason, wrap-up.

## Audit Defaults
- Default audit mode: review-only Dean mode.
- Use per-turn Dean review only when explicitly requested for deeper pedagogical diagnostics.

## Quality Gate Checklist
Before accepting any generated or repaired dialogue:
- Socratic behavior preserved before close.
- No direct answer reveal too early.
- Student reaches (6) naturally or with late-turn convergence guardrails.
- Closing mode occurs immediately once trigger is met.
- No extra pedagogical turn after valid close.

## Practical Anchors In This Repo
- main.py: orchestrates data load, variant generation, and export.
- src/agents.py: Student, Teacher, Dean logic and close behavior.
- src/graph.py: loop and termination conditions.
- src/state.py: DTSState schema.
- pipeline/dialogue/pipeline.py: run_dts_pipeline entry.
- synthesized_dialogues.json: legacy output set that may require repair.

## Recommended Prompt Starters
- Summarize DTS core logic and invariants before I modify teacher_node.
- Audit this closing turn against the termination checklist.
- Propose minimal edits to enforce immediate closing mode after situation (6) with explicit correct choice.
- Build a verification script for legacy dialogue termination compliance.
