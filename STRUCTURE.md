# Project Structure (Refactored)

## Overview
The project has been reorganized from a monolithic `main.py` into a clean, modular package structure under `pipeline/`.

## New Structure

```
sat_socratic_dts/
├── main.py                  # Clean orchestrator (imports from pipeline/)
├── data/
│   └── filtered_questions_with_reasoning.json
├── src/
│   ├── __init__.py
│   ├── agents.py           # Student, Teacher, Dean nodes
│   ├── graph.py            # LangGraph pipeline
│   └── state.py            # DTSState schema
└── pipeline/               # NEW: Modular pipeline subpackage
    ├── __init__.py
    ├── utils/              # Text processing, file ops, data loading
    │   ├── __init__.py
    │   ├── text_utils.py   # HTML stripping, formatting
    │   ├── file_utils.py   # Unique filename generation
    │   └── data_loader.py  # SAT data loading & reasoning extraction
    └── dialogue/           # Dialogue execution & export
        ├── __init__.py
        ├── pipeline.py     # run_dts_pipeline() - core execution
        ├── export.py       # Dialogue turn formatting for JSON export
        └── processing.py   # generate_variant_with_retries() - batch logic
```

## Key Changes

### **1. Text Utilities** (`pipeline/utils/text_utils.py`)
- `strip_html()` - Remove HTML tags and decode entities
- `format_answer_options()` - Format answer choices A/B/C/D for display

### **2. File Utilities** (`pipeline/utils/file_utils.py`)
- `get_unique_filename()` - Generate unique filenames to prevent overwrites

### **3. Data Loader** (`pipeline/utils/data_loader.py`)
- `load_sat_examples_from_json()` - Load questions from filtered JSON
- `extract_first_question_from_reasoning()` - Extract T1 (initial teacher question)
- `extract_steps_from_reasoning()` - Extract reasoning steps for structured output

### **4. Pipeline Execution** (`pipeline/dialogue/pipeline.py`)
- `run_dts_pipeline()` - Execute full DTS graph for one dialogue
  - Initializes state, streams graph events, handles errors
  - Returns final state + stop reason (terminated/recursion_limit/rate_limited/error)

### **5. Dialogue Export** (`pipeline/dialogue/export.py`)
- `format_dialogue_output()` - Pretty-print dialogue for console
- `build_dialogue_turns_for_export()` - Convert to system/user pairs for JSON export

### **6. Variant Processing** (`pipeline/dialogue/processing.py`)
- `generate_variant_with_retries()` - Generate single dialogue with retry logic
  - Implements quality gate: must have ≥1 teacher/student pair + natural END or recursion_limit
  - Escalates max_rounds on retry (10 → 14 → 18)

### **7. Main Orchestrator** (`main.py`)
- Simplified to ~100 lines
- Loads configuration, SAT examples, API key check
- Spawns ThreadPoolExecutor with variants in parallel
- Collects results and writes JSON output

## Import Flow

**main.py**
```python
from pipeline.utils import (
    load_sat_examples_from_json,
    extract_steps_from_reasoning,
    get_unique_filename,
)
from pipeline.dialogue import generate_variant_with_retries
```

**pipeline/dialogue/__init__.py** exports:
- `run_dts_pipeline()`
- `format_dialogue_output()`
- `build_dialogue_turns_for_export()`
- `generate_variant_with_retries()`

## Benefits

✅ **Clarity** - Each module has a single responsibility
✅ **Maintainability** - Easy to locate and modify specific functions
✅ **Testability** - Individual modules can be unit tested
✅ **Reusability** - `pipeline/` can be imported in other projects
✅ **Scalability** - Easy to add new utilities or dialogue processors

## Running the Pipeline

```bash
# From workspace root
cd /Users/nami-macos/Documents/BIDV-1/sat_socratic_dts
python main.py
```

The orchestrator will:
1. Load 1 SAT question (configurable via `num_questions` parameter)
2. Generate 5 dialogue variants per question (configurable via `DIALOGUES_PER_QUESTION`)
3. Use up to 3 parallel workers (configurable via `MAX_PARALLEL_VARIANTS`)
4. Write synthesized dialogues to `synthesized_dialogue_N.json`

## Configuration

Edit these constants in `main.py`:
- `DIALOGUES_PER_QUESTION` - How many variants per question (default: 5)
- `MAX_VARIANT_RETRIES` - Retry attempts per variant (default: 3)
- `MAX_PARALLEL_VARIANTS` - Parallel worker threads (default: 3)
