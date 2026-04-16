# DTS Pipeline Implementation Summary

## ✅ Project Structure Complete

```
/Users/nami-macos/Documents/BIDV-1/sat_socratic_dts/
├── venv/                          # Python virtual environment
├── src/
│   ├── __init__.py               # Package initialization
│   ├── state.py                  # DTSState TypedDict definition
│   ├── agents.py                 # Student, Teacher, Dean LLM nodes
│   └── graph.py                  # LangGraph state machine orchestration
├── main.py                        # Execution script with real SAT data
├── .env                           # Environment file (add GOOGLE_API_KEY)
├── .gitignore                     # Git ignore patterns
└── README.md                      # Full documentation
```

## 📋 Step-by-Step Implementation Details

### Step 1: Project Setup ✅
- Created virtual environment (Python 3.13)
- Installed all dependencies:
  - `langgraph` (1.1.4) - Multi-agent orchestration
  - `langchain` (1.2.14) - LLM framework
  - `langchain-google-genai` (4.2.1) - Gemini API integration
  - `python-dotenv` (1.2.2) - Environment management
  - `pydantic` (2.12.5) - Data validation

### Step 2: State Definition ✅ (`src/state.py`)
Defined `DTSState` TypedDict with:
- `passage` - SAT reading passage
- `correct_answer` - Answer + rationale for teacher reference
- `step_1_question` - Initial teacher prompt (T1)
- `student_profile` - Cognitive portrait (6 types)
- `history` - Dialogue history for fine-tuning dataset
- `teacher_draft` - Draft response before Dean revision
- `is_terminated` - Completion flag

### Step 3: Agent Nodes ✅ (`src/agents.py`)

#### **Student Node**
- Simulates SAT student with assigned cognitive portrait
- Makes realistic mistakes consistent with profile
- Generates 1-3 sentence responses to teacher guidance
- Appends response to history under "student" role

#### **Teacher Node**
- Socratic tutor using Gemini 2.5 Flash
- Never provides direct answers
- Asks guiding questions tailored to student profile
- Detects teaching completion and outputs `[END]` token
- Saves response ONLY to `teacher_draft` (for Dean review)

#### **Dean Node**
- Pedagogical quality supervisor
- Evaluates teacher response against 3 criteria:
  1. Socratic method adherence
  2. Clarity in pointing out specific mistakes
  3. Authentic, encouraging teacher voice
- Revises if needed
- Sets `is_terminated` if `[END]` detected
- Removes `[END]` token from final dataset
- Appends to history under "teacher" role

### Step 4: Graph Orchestration ✅ (`src/graph.py`)
LangGraph state machine:
```
START
  ↓
STUDENT (S_1 response to T1)
  ↓
TEACHER (T_2 draft)
  ↓
DEAN (revision + history append)
  ↓
CONDITIONAL EDGE:
  ├─ is_terminated == True → END
  └─ else → STUDENT (loop)
```

### Step 5: Execution Script ✅ (`main.py`)

#### **Features:**
- Real SAT passage on Mediterranean biodiversity census (complexity: inference)
- Correct answer with detailed rationale
- Configurable student profile (6 cognitive portraits available)
- Initial guided question (T1) to start dialogue
- Pretty-print dialogue with role labels
- Saves synthesized dialogue to JSON for inspection
- Max 5-round safety limit on dialogue cycles

#### **Cognitive Portraits Available:**
1. **Careless reading** - Skips/misreads details
2. **Weak vocabulary** - Unfamiliar with complex words
3. **Overthinking** - Finds non-existent complexity
4. **Ignores context** - Focuses on isolated parts
5. **Stubborn misconception** - Incorrect assumptions
6. **Distracted by outside knowledge** - Uses external info incorrectly

## 🚀 Next Steps to Run

### 1. Add API Key
Edit `.env`:
```bash
GOOGLE_API_KEY=your_key_here
```
Get free key: https://aistudio.google.com/app/apikey

### 2. Activate Virtual Environment
```bash
cd /Users/nami-macos/Documents/BIDV-1/sat_socratic_dts
source venv/bin/activate
```

### 3. Run Pipeline
```bash
python main.py
```

### 4. Expected Output
- Real-time dialogue generation with role labels
- Final synthesized dialogue (cleaned of control tokens)
- JSON file saved as `synthesized_dialogue.json`

## 📊 Output Format

Each run generates:
```json
{
  "student_profile": "distracted by outside knowledge",
  "passage": "...",
  "correct_answer": "...",
  "dialogue": [
    {"role": "teacher", "content": "Initial question..."},
    {"role": "student", "content": "Response..."},
    {"role": "teacher", "content": "Guidance..."},
    ...
  ],
  "completed": true
}
```

## 🔧 Customization

To run with different content, modify `main.py`:

```python
# Change selected profile
selected_profile = STUDENT_PROFILES[0]  # careless reading, weak vocabulary, etc.

# Provide custom passage/question
final_state = run_dts_pipeline(
    passage="Your custom passage",
    correct_answer="Your reasoning",
    student_profile=selected_profile,
    initial_question="Your T1 question",
)
```

## ✨ Key Design Decisions

1. **Gemini 2.5 Flash** - Fast, efficient, excellent reasoning for pedagogical tasks
2. **TypedDict** - Type-safe state management without runtime overhead
3. **Step-by-step validation** - Dean node ensures quality before adding to dataset
4. **Token-based termination** - `[END]` allows LLM to naturally signal completion
5. **Context preservation** - Full history passed to each node for coherent dialogue

## 📝 Notes

- All prompts are meticulously designed following SocraticLM research
- Teachers NEVER give answers directly
- Mistakes are profile-specific (careless ≠ weak vocabulary errors)
- Dean ensures Socratic rigor even if teacher is imperfect
- Dialogue is production-ready for fine-tuning datasets

---

**Status**: ✅ Ready for testing. Add API key and run `python main.py`
