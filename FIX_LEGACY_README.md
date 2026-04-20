# Legacy Dialogue Closing Turn Fix Pipeline

## Overview

This pipeline fixes the closing turns of legacy dialogues (SAT_train_268 to SAT_train_788) to comply with the corrected termination logic.

## Problem

Old dialogues had improper closing turns where the teacher continued asking questions even after the student had:
1. Reached situation `(6)` (Lightbulb/Excellent)
2. Explicitly stated the correct answer choice (A, B, C, or D)

This violated closing-mode rules which require:
- NO question marks
- NO new questions or steps
- Validation, brief explanation, and wrap-up only

## Solution

The pipeline:

1. **Detects** which dialogues need fixing by checking:
   - Last student turn is situation `(6)` with explicit choice label
   - Last teacher turn violates closing rules (contains `?`, asks new questions, etc.)

2. **Regenerates** the final teacher turn via LLM with proper closing prompt:
   - Validate the student's answer
   - Briefly explain why it's correct
   - Give wrap-up
   - Append `[END]`
   - NO question marks

3. **Saves** the fixed dialogues back to `synthesized_dialogues.json`

## How to Run

```bash
python fix_legacy_dialogues.py
```

## Features

- **Checkpointing**: Saves progress every 20 fixes in `.fix_checkpoint.json`
- **Resume**: Can resume from checkpoint if interrupted
- **Progress tracking**: Shows real-time progress
- **Batch processing**: Processes multiple dialogues with rate limiting

## Expected Output

```
📂 Loading synthesized_dialogues.json...
✓ Loaded 818 question entries

[Progress] Checked: 10 | Fixed: 3
[Progress] Checked: 20 | Fixed: 7
   💾 Checkpoint saved: 20 fixes
...

============================================================
SUMMARY
============================================================
Total dialogues checked: X
Total dialogues fixed: Y
Unique questions fixed: Z
✅ Pipeline complete!
```

## Closing Turn Example

**Before (WRONG):**
```
{
  "system": "That's a great summary of your reasoning! Now, to put it all together, let's solidify our confidence: How does Choice B complete the sentence, and why does it make the most logical sense?",
  "user": "Choice B completes the sentence by saying the sound quality results from how they altered the wood. So the correct answer must be Choice B.",
  "user_type": "(6)"
}
```

**After (CORRECT):**
```
{
  "system": "Excellent! You've identified Choice B as the correct answer. The chemical treatment of the wood explains the superior sound quality, as the passage notes. Great work on applying the logical reasoning step-by-step. [END]",
  "user": "Choice B completes the sentence by saying the sound quality results from how they altered the wood. So the correct answer must be Choice B.",
  "user_type": "(6)"
}
```

Key differences:
- ✅ Validates the answer ("Excellent!")
- ✅ Explains the logic briefly
- ✅ Wraps up the session
- ✅ Appends `[END]`
- ✅ NO question mark
- ✅ NO new steps or reopening


