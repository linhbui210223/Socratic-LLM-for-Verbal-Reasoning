# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

SAT Socratic DTS — a LangGraph multi-agent pipeline that synthesizes Socratic teaching dialogues from SAT Verbal MCQs, then finetunes a ~8B LLM (Qwen2.5-7B-Instruct) to adopt the Socratic teaching style.

## Commands

```bash
# Dialogue generation (main pipeline)
python main.py                          # generates 5 variants per question, outputs synthesized_dialogues.json

# Single-turn augmentation
python build_socra_single_turn.py       # builds 4 augmentation types per dialogue

# Data preparation (flatten dialogues → per-turn JSONL)
python training/prepare_data.py

# Training (LoRA + TRL SFTTrainer)
bash training/train.sh
# or directly:
python training/train.py --train_file training/data/train_dialogue.jsonl --validation_file training/data/valid_dialogue.jsonl

# Evaluation (ROUGE/BLEU + LLM-as-a-judge)
bash training/evaluate.sh

# Inference
python training/inference.py --mode single --adapter_path training/checkpoints
```

Required env var: `GOOGLE_API_KEY` in `.env`. Per-node model overrides: `DTS_MODEL_STUDENT`, `DTS_MODEL_TEACHER`, `DTS_MODEL_DEAN`.

## Architecture

### DTS Pipeline (dialogue synthesis)

LangGraph state machine cycling Student → Teacher → Dean until `[END]` or max rounds:

- **DTSState** (`src/state.py`): shared schema. `history` is the canonical dialogue record; `teacher_draft` is intermediate only.
- **Student** (`src/agents.py`): embodies one of 6 cognitive profiles (comprehension error, logic confusion, distractor trap, knowledge gap, motivation drop, lightbulb). Makes profile-specific SAT mistakes.
- **Teacher** (`src/agents.py`): Socratic tutor — guides with questions, never reveals the answer. Appends `[END]` when student reaches correct conclusion.
- **Dean** (`src/agents.py`): quality supervisor that reviews/revises teacher responses. Mode: `review_only` (default) or `per_turn`.
- **Graph** (`src/graph.py`): `build_dts_graph(dean_mode)` returns compiled LangGraph. Converts `[END]` → `is_terminated=True` → loop exit.

Execution: `main.py` → `pipeline/dialogue/processing.py` (retries + quality gates) → `pipeline/dialogue/pipeline.py` (`run_dts_pipeline()`).

### Training pipeline (finetuning)

- **Data prep** (`training/prepare_data.py`): flattens multi-turn dialogues into per-turn `{prompt, response, history}` samples (adapted from SocraticLM's `data_preprocess.py`). Question-level splitting prevents leakage.
- **Training** (`training/train.py`): LoRA (r=64, alpha=128) via TRL SFTTrainer on Qwen2.5-7B-Instruct. `format_sample_to_messages()` converts samples to ChatML — the SAT context goes as `role: "system"`, student turns as `role: "user"`.
- **Evaluation** (`training/evaluate.py`): SocraticLM-aligned metrics — IARA/CARA/SRR (binary, rule-based + LLM cross-validation), SER (LLM majority vote), Overall Quality (pairwise A/B with position swap). Also ROUGE-1/BLEU-4 as lexical baseline.
- **Inference** (`training/inference.py`): loads base model + LoRA adapter, supports single-turn and interactive modes.
- **Config** (`training/configs/default.yaml`): centralized hyperparameters.

### Data flow

SAT questions (`data/filtered_questions_with_reasoning.json`) → `main.py` generates multi-turn dialogues → `build_socra_single_turn.py` adds single-turn augmentations → `training/prepare_data.py` flattens + splits → `training/data/{train,valid,test}_dialogue.jsonl`.

## Key Conventions

- **Termination**: Teacher appends `[END]` when student reaches correct answer. Closing text must validate the answer, explain briefly, wrap up, and contain no question marks.
- **System message alignment**: The SAT question context (passage + question + options + answer) must always be `role: "system"` in ChatML messages — consistent across `train.py`, `evaluate.py`, and `inference.py`.
- **6 cognitive profiles**: defined in `src/agents.py` as `SITUATIONS`. Student behavior must stay aligned with these.
- **`invoke_with_retry()`** in `src/agents.py`: shared LLM call wrapper with timeout/retry logic, also used by evaluate.py for judge calls.
