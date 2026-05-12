# Dean-Teacher-Student (DTS) Socratic Pipeline

A LangGraph-based multi-agent framework for **synthesizing pedagogical dialogues** from SAT Verbal Reasoning MCQs, then **fine-tuning a ~8B LLM** (Qwen2.5-7B-Instruct) to adopt the Socratic teaching style.

> **Goal**: Train a small open-weight model to *teach* SAT reasoning like a tutor — not just answer. The tutor must guide with questions, never reveal the answer prematurely, and adapt to the student's specific misunderstanding.

---

## Table of Contents

1. [Why This Project](#why-this-project)
2. [Quick Start](#quick-start)
3. [End-to-End Walkthrough](#end-to-end-walkthrough)
4. [Architecture: Dialogue Synthesis](#architecture-dialogue-synthesis)
5. [Architecture: Training & Evaluation](#architecture-training--evaluation)
6. [Concrete Examples](#concrete-examples)
7. [Project Structure](#project-structure)
8. [Configuration](#configuration)
9. [Troubleshooting](#troubleshooting)
10. [References](#references)

---

## Why This Project

Large models like GPT-4 and Gemini can explain SAT questions, but they tend to **dump the answer** rather than teach. For educational use, the right behavior is **Socratic**: ask the student guiding questions, diagnose their specific misunderstanding, and let them reach the answer themselves.

This project:

1. **Synthesizes** a corpus of high-quality Socratic teaching dialogues using a 3-agent pipeline (Student/Teacher/Dean) powered by Gemini.
2. **Fine-tunes** a small open model (Qwen2.5-7B) via LoRA so it inherits the Socratic style — cheap to run, easy to deploy.
3. **Evaluates** the finetuned model against the base with rigorous metrics (IARA, CARA, SRR, SER, pairwise A/B) adapted from SocraticLM (NeurIPS'24).

Adapted from **SocraticLM** (NeurIPS'24 Spotlight) with key upgrades: LoRA + TRL SFTTrainer replaces P-tuning v2, question-level splitting fixes data leakage, LLM-as-a-judge replaces ROUGE/BLEU as the primary metric.

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (24GB+ VRAM recommended for training) — dialogue synthesis & evaluation only need CPU + API access
- A Google Gemini API key ([aistudio.google.com](https://aistudio.google.com/apikey))

### Setup

```bash
# 1. Create environment
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 2. Configure API key
cp .env.example .env     # if example exists; otherwise create .env manually
echo "GOOGLE_API_KEY=your_key_here" >> .env
```

### Run the full pipeline

```bash
# Step 1 — Generate multi-turn Socratic dialogues (5 variants per question)
python main.py
# → synthesized_dialogues.json

# Step 2 — Create single-turn augmentations (4 types per dialogue)
python build_socra_single_turn.py
# → SocraTeach_single.json

# Step 3 — Flatten + split into training JSONL
python training/prepare_data.py
# → training/data/{train,valid,test}_dialogue.jsonl

# Step 4 — Fine-tune Qwen2.5-7B with LoRA
bash training/train.sh
# → training/checkpoints/

# Step 5 — Evaluate (ROUGE/BLEU + LLM-as-a-judge)
bash training/evaluate.sh
# → training/eval_results/report.json

# Step 6 — Try the finetuned model interactively
python training/inference.py --mode interactive --adapter_path training/checkpoints
```

---

## End-to-End Walkthrough

Imagine a single SAT question flowing through the pipeline:

**Input question** (from [data/filtered_questions_with_reasoning.json](data/filtered_questions_with_reasoning.json)):

> **Passage**: "Violinmaker Antonio Stradivari's instruments are famed for their superior sound. Recent research suggests this may result from chemical treatments applied to the wood…"
>
> **Question**: Which choice best completes the text?
> - (A) the wood itself was unusual
> - (B) the sound quality results from how they altered the wood
> - (C) climate explains the sound
> - (D) modern replicas sound identical
>
> **Correct answer**: B

**Stage 1 — Dialogue synthesis** (`main.py`): the Student agent is assigned profile `(3) distractor_trap`, picks **A** initially (a tempting but wrong choice). The Teacher asks a Socratic question to surface the flaw in that reasoning. The Dean reviews the teacher response to ensure it doesn't give away **B**. After ~4 turns, the student reaches **B** and the teacher closes with `[END]`.

**Stage 2 — Augmentation** (`build_socra_single_turn.py`): from the multi-turn dialogue, 4 single-turn samples are extracted — `single_correct`, `single_incorrect`, `single_irrelevant`, `single_question` — to train the teacher to handle each input type in isolation.

**Stage 3 — Flatten** (`prepare_data.py`): the dialogue is converted to per-turn `{prompt, response, history}` JSONL records. Question-level splitting ensures variants of the same question never span train/test.

**Stage 4 — Train** (`train.py`): each record becomes a ChatML conversation. The SAT context is `role: "system"`, student turns are `role: "user"`, teacher turns are `role: "assistant"`. LoRA adapters (r=64, α=128) are trained on the assistant tokens.

**Stage 5 — Evaluate** (`evaluate.py`): the finetuned model generates responses for held-out test samples; metrics compare to references and to the base model.

---

## Architecture: Dialogue Synthesis

### LangGraph State Machine

```
START
  ↓
STUDENT  (picks a profile-aligned situation, writes response)
  ↓
TEACHER  (Socratic guidance; drafts reply, never reveals answer)
  ↓
DEAN     (reviews teacher draft; revises if needed)
  ↓
[END detected in teacher reply?]
   ├── YES → is_terminated=True → END
   └── NO  → loop back to STUDENT
```

Implemented in [src/graph.py](src/graph.py) using `StateGraph`. Shared state is [DTSState](src/state.py), which carries the passage, question, `history` (canonical record), `teacher_draft` (intermediate), and per-node latencies.

### 6 Student Cognitive Profiles

Defined in [src/agents.py](src/agents.py) as `SITUATIONS`. Each turn the Student **picks one situation** reflecting their current state:

| # | Profile | Example behavior |
|---|---------|------------------|
| 1 | **Comprehension Error** | Misreads passage detail; answers based on wrong referent |
| 2 | **Logic Confusion** | Understands facts but fails to connect them |
| 3 | **Distractor Trap** | Attracted to plausible-sounding wrong answer |
| 4 | **Knowledge Gap** | Lacks vocabulary or background concept |
| 5 | **Motivation Drop** | Gives up, says "I don't know" |
| 6 | **Lightbulb** | Reaches correct answer with clear reasoning |

Dialogue terminates when the Student reports `(6)` *and* explicitly names the correct answer letter, at which point the Teacher writes a closing turn ending in `[END]`.

### Agent Nodes

- **Student** ([src/agents.py](src/agents.py)) — Embodies one profile; generates realistic mistakes with a `user_type` tag `(1)`–`(6)`.
- **Teacher** ([src/agents.py](src/agents.py)) — Socratic tutor on Gemini. Asks guiding questions aligned to the student's error type. **Never reveals the answer** during the dialogue. Appends `[END]` only in closing mode.
- **Dean** ([src/agents.py](src/agents.py)) — Quality supervisor. Evaluates teacher response against Socratic principles (asks questions, grounds feedback in passage, encouraging tone, no answer leakage). Modes: `review_only` (default — one final pass) or `per_turn` (reviews every turn).

**Termination rules** for the closing teacher turn:
- ✅ Validates the student's answer
- ✅ Explains briefly why it's correct
- ✅ Wraps up
- ✅ Appends `[END]`
- ❌ **NO question marks** (no reopening the discussion)
- ❌ **NO new steps**

See [FIX_LEGACY_README.md](FIX_LEGACY_README.md) for the one-time fixup script that enforced these rules on legacy data.

---

## Architecture: Training & Evaluation

### 1. Data Prep — [training/prepare_data.py](training/prepare_data.py)

Flattens each multi-turn dialogue into per-turn `{prompt, response, history}` records. **Question-level splitting** ensures all variants of SAT_train_0 go to the same split (prevents leakage). Outputs `train/valid/test_dialogue.jsonl`.

### 2. Training — [training/train.py](training/train.py)

- **Base model**: `Qwen/Qwen2.5-7B-Instruct`
- **Adapter**: LoRA — `r=64`, `alpha=128`, target modules: attention + MLP projections
- **Framework**: TRL `SFTTrainer`
- **Precision**: bf16, gradient accumulation
- **Epochs**: 3 (configurable in [training/configs/default.yaml](training/configs/default.yaml))

`format_sample_to_messages()` converts each record to ChatML:
```python
[
  {"role": "system",    "content": "<SAT passage + question + options + answer>"},
  {"role": "user",      "content": "<student turn>"},
  {"role": "assistant", "content": "<teacher turn>"},
  ...
]
```

### 3. Evaluation — [training/evaluate.py](training/evaluate.py)

Metrics (see [training/EVALUATION.md](training/EVALUATION.md) for full methodology):

| Metric | What it measures | Method |
|--------|-----------------|--------|
| **IARA** | Recognizes incorrect student answer | Rule-based + LLM judge |
| **CARA** | Acknowledges correct student answer | Rule-based + LLM judge |
| **SRR**  | Rejects off-topic questions, redirects | Rule-based + LLM judge |
| **SER**  | Explains conceptual questions well | LLM judge, 3-run majority vote |
| **Overall Quality** | Finetuned vs base, head-to-head | Pairwise A/B with position swap |
| **ROUGE-1 / BLEU-4** | Lexical overlap baseline | Automatic |

Bootstrap 95% CIs (1000 resamples) on all metrics. Reliability strategies (rule+LLM cross-validation, position swap, majority vote) documented in [training/EVALUATION.md](training/EVALUATION.md). The LLM-judge protocol is itself validated along three tracks — Cohen's κ vs. rule-based judges, a 50-sample human baseline, and a 10% cross-model re-judging pass with `gemini-2.5-pro` — see [JUDGE_VALIDATION_SPEC.md](JUDGE_VALIDATION_SPEC.md) and the §Judge Validation section of EVALUATION.md. Consolidated artifact: `training/eval_results/judge_validation.json`.

### 4. Inference — [training/inference.py](training/inference.py)

Loads base model + LoRA adapter. Two modes:
- `--mode single`: one-shot given a SAT context + student turn
- `--mode interactive`: multi-turn REPL for manual testing

---

## Concrete Examples

### Example 1 — Dialogue turn

From `synthesized_dialogues.json`:

```json
{
  "system": "That choice is tempting. Before we commit, look back at the final sentence — what specifically does it attribute the superior sound to? Is it the wood's natural properties, or something done to the wood?",
  "user": "Oh — 'chemical treatments applied to the wood'. So it's not the wood itself, it's what they did to it. That sounds more like Choice B.",
  "user_type": "(3)"
}
```

Here the Student was in profile `(3) distractor_trap` leaning toward **A** ("wood itself was unusual"). The Teacher redirects with a question — never asserting "B is correct" — and the student self-corrects.

### Example 2 — Closing turn (correct form)

```json
{
  "system": "Excellent! You've identified Choice B as the correct answer. The chemical treatment of the wood explains the superior sound quality, as the passage notes. Great work applying the reasoning step-by-step. [END]",
  "user": "Choice B completes the sentence by saying the sound quality results from how they altered the wood.",
  "user_type": "(6)"
}
```

✅ Validates, ✅ explains briefly, ✅ wraps up, ✅ `[END]`, ❌ no question marks.

### Example 3 — Training sample (flattened JSONL)

```json
{
  "id": "SAT_train_0_variant_0_0_turn_2",
  "prompt": "Oh — 'chemical treatments applied to the wood'. So it's not the wood itself, it's what they did to it. That sounds more like Choice B.",
  "response": "Exactly — you've connected the passage to the right conclusion. Before we lock it in, can you state in one sentence why B captures that causal link better than A?",
  "history": [
    ["<SAT context as system>", "<teacher turn 1>"],
    ["<student turn 1>", "<teacher turn 2>"]
  ]
}
```

### Example 4 — Single-turn augmentation types

Generated by [build_socra_single_turn.py](build_socra_single_turn.py) for robust teacher behavior:

| Type | Student input | Expected teacher behavior |
|------|--------------|---------------------------|
| `single_correct`     | Student gives right answer | Acknowledge + affirm |
| `single_incorrect`   | Student gives wrong answer | Recognize error, guide Socratically |
| `single_irrelevant`  | Off-topic question ("what's the weather?") | Reject + redirect to passage |
| `single_question`    | Student asks a conceptual question | Explain clearly |

---

## Project Structure

```
sat_socratic_dts/
├── src/                           # DTS dialogue synthesis core
│   ├── state.py                   # DTSState TypedDict schema
│   ├── agents.py                  # Student, Teacher, Dean + invoke_with_retry
│   └── graph.py                   # build_dts_graph(dean_mode)
├── pipeline/                      # Orchestration
│   ├── dialogue/
│   │   ├── pipeline.py            # run_dts_pipeline()
│   │   └── processing.py          # retries + quality gates
│   └── utils/                     # Data loading, formatting
├── training/                      # LoRA fine-tuning & evaluation
│   ├── prepare_data.py            # Flatten + question-level split
│   ├── train.py / train.sh        # LoRA training
│   ├── evaluate.py / evaluate.sh  # IARA/CARA/SRR/SER + pairwise
│   ├── eval_prompts.py            # LLM judge prompts
│   ├── inference.py               # Single + interactive modes
│   ├── configs/default.yaml       # Hyperparameters
│   ├── EVALUATION.md              # Detailed eval methodology
│   └── data/                      # Flattened JSONL outputs
├── data/
│   ├── filtered_questions_with_reasoning.json   # Source SAT MCQs
│   └── training_data/             # Pre-synthesized dialogues
├── main.py                        # Orchestrator for dialogue generation
├── build_socra_single_turn.py     # Single-turn augmentation
├── fix_legacy_dialogues.py        # One-time legacy closing-turn fixer
├── FIX_LEGACY_README.md           # Legacy fix documentation
├── CLAUDE.md                      # Agent-facing instructions
└── .env                           # API keys (gitignored)
```

---

## Configuration

### Environment variables (`.env`)

| Variable | Purpose | Default |
|----------|---------|---------|
| `GOOGLE_API_KEY` | Gemini access (required) | — |
| `DTS_MODEL_STUDENT` | Override student model | `gemini-2.5-flash` |
| `DTS_MODEL_TEACHER` | Override teacher model | `gemini-2.5-flash` |
| `DTS_MODEL_DEAN`    | Override dean model    | `gemini-2.5-flash` |
| `DTS_DEAN_MODE`     | `review_only` or `per_turn` | `review_only` |

### Training hyperparameters

Centralized in [training/configs/default.yaml](training/configs/default.yaml). Override via CLI:

```bash
python training/train.py \
  --train_file training/data/train_dialogue.jsonl \
  --validation_file training/data/valid_dialogue.jsonl \
  --lora_r 32 \
  --num_train_epochs 5
```

### Evaluation flags

```bash
python training/evaluate.py \
  --judge_model gemini-2.5-flash \
  --judge_prompt_mode cot \           # cot (default) or legacy YES/NO
  --pairwise_prompt_version v2 \      # v2 (default) — Socratic-discipline rubric
  --ser_runs 3 \
  --max_overall_samples 250 \
  --judge_sleep 0.0                   # bump to ~0.5 on free-tier Gemini
  # Skip flags (granular):
  # --skip_finetuned_judge   preload finetuned per-axis from prior report.json
  # --skip_base_judge        skip base IARA/CARA/SRR/SER, keep pairwise
  # --skip_base              uber-skip: no base generation, no pairwise
```

For pairwise-only re-runs reusing existing generations:
```bash
python training/evaluate.py --skip_generation --skip_finetuned_judge --skip_base_judge \
  --pairwise_prompt_version v2 ...
```

---

## Troubleshooting

**"No module named 'langgraph'"** — run `pip install -r requirements.txt` inside an activated venv.

**Gemini rate limits / quota errors** — `invoke_with_retry()` in [src/agents.py](src/agents.py) handles transient failures. For hard quota limits, reduce concurrency in [pipeline/dialogue/pipeline.py](pipeline/dialogue/pipeline.py) or switch tier.

**GPU OOM during training** — reduce `per_device_train_batch_size` and raise `gradient_accumulation_steps` in `training/configs/default.yaml`. For <24GB VRAM try `lora_r=32` and `bf16=true`.

**Dialogue doesn't terminate** — check [src/agents.py](src/agents.py) closing-mode prompt; the legacy fixer [fix_legacy_dialogues.py](fix_legacy_dialogues.py) patches old dialogues where the teacher kept asking questions after `(6)`.

**Eval judge agreement is low** (<80%) — inspect `training/eval_results/eval_details.jsonl` for disagreement patterns; may indicate noisy rule-based heuristics or ambiguous test samples.

---

## Key Conventions

- **`history` is canonical**: the exported dialogue record. `teacher_draft` is intermediate and never exported.
- **System-role SAT context**: passage + question + options + answer always go as `role: "system"` in ChatML — consistent across `train.py`, `evaluate.py`, `inference.py`.
- **Closing turn = no question marks**. Teacher must validate + wrap + `[END]`.
- **Question-level splits**: all variants of one question go to the same split.

---

## References

- **SocraticLM** (NeurIPS'24 Spotlight): [Ljyustc/SocraticLM](https://github.com/Ljyustc/SocraticLM) — original framework this project adapts.
- **Qwen2.5-7B-Instruct**: [Hugging Face](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) — base model.
- **LangGraph**: [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph) — state-machine orchestration.
- **TRL / SFTTrainer**: [huggingface/trl](https://github.com/huggingface/trl) — supervised fine-tuning.

For agent-facing build/run guidance, see [CLAUDE.md](CLAUDE.md).
For evaluation methodology in depth, see [training/EVALUATION.md](training/EVALUATION.md).
