# Dean-Teacher-Student (DTS) Socratic Pipeline

A LangGraph-based multi-agent framework for synthesizing pedagogical dialogues in SAT Verbal Reasoning using the Socratic method.

## Project Structure

```
sat_socratic_dts/
├── src/
│   ├── __init__.py
│   ├── state.py          # DTSState TypedDict definition
│   ├── agents.py         # Student, Teacher, Dean node functions
│   └── graph.py          # LangGraph state machine
├── main.py               # Execution script
├── .env                  # Environment variables (API keys)
├── .gitignore
└── requirements.txt
```

## Setup Instructions

### 1. Activate Virtual Environment

```bash
cd sat_socratic_dts
source venv/bin/activate  # macOS/Linux
# or
venv\Scripts\activate     # Windows
```

### 2. Configure API Key

Edit `.env` and add your Google Gemini API key:

```env
GOOGLE_API_KEY=your_key_here
```

Get your free API key at: https://aistudio.google.com/app/apikey

### 3. Run the Pipeline

```bash
python main.py
```

## Architecture Overview

### State Machine (DTSState)
- **passage**: SAT reading passage
- **correct_answer**: Correct answer with comprehensive rationale
- **student_profile**: One of 6 cognitive portraits
    - SITUATIONs:  
    (1) Comprehension Error: A student struggles to comprehend the main idea or specific details of the passage.;
    (2) Logic Confusion: A student does not understand the logical reasoning explained by the teacher.;
    (3) Distractor Trap: A student falls for a tempting distractor (wrong answer choice) by misinterpreting a text clue or choosing a supporting detail instead of the main idea.;
    (4) Knowledge Gap: A student lacks vocabulary knowledge or forgets grammatical rules.;
    (5) Motivation Drop: A student is easily frustrated by dense text and has weak motivation.;
    (6) The "Lightbulb" (Excellent): A student has strong reading comprehension and analytical skills, grasps the hint, and provides the correct logical connection. 

- **history**: Running dialogue history [{"role": "teacher"/"student", "content": str}]
- **teacher_draft**: Teacher's raw Socratic response (for Dean review)
- **is_terminated**: Dialogue completion flag

### Agent Nodes

#### 1. **Student Node**
- Embodies a specific cognitive portrait
- Generates realistic SAT mistakes aligned with the profile
- Responds to the Teacher's guidance authentically
- Output: Appends student response to history

#### 2. **Teacher Node**
- Acts as a Socratic tutor
- Generates guiding questions (never direct answers)
- Tailors teaching style to the student's cognitive profile
- May terminate dialogue with `[END]` token when learning objective is met
- Output: Saves response to `teacher_draft` (not yet in history)

#### 3. **Dean Node**
- Expert pedagogical supervisor
- Evaluates Teacher's response against Socratic principles:
  1. Does it ask guiding questions (not tell)?
  2. Does it point out specific mistakes grounded in the text?
  3. Is the language authentic and encouraging?
- Revises if needed, then appends final version to history
- Detects `[END]` token and sets `is_terminated` flag
- Output: Appends revised response to history

### Graph Flow

```
START
  ↓
STUDENT (generates S_t in response to T1)
  ↓
TEACHER (generates T_t draft)
  ↓
DEAN (revises → D(T_t), checks for [END])
  ↓
  ├─ is_terminated == True → END
  └─ else → STUDENT (loop)
```

## Data Output

The pipeline generates a clean dialogue suitable for fine-tuning language models:

```json
{
  "student_profile": "distracted by outside knowledge",
  "passage": "...",
  "correct_answer": "...",
  "dialogue": [
    {"role": "teacher", "content": "Initial question..."},
    {"role": "student", "content": "Student response..."},
    {"role": "teacher", "content": "Teacher guidance..."},
    ...
  ],
  "completed": true
}
```


## Key Features

✅ **Authentic Socratic Method**: Teachers ask guiding questions, never direct answers
✅ **Profile-Aware Teaching**: Adapts pedagogical strategy to each cognitive portrait
✅ **Pedagogical Quality Control**: Dean node ensures Socratic rigor and authenticity
✅ **Production-Ready Datasets**: Generates clean dialogues formatted for fine-tuning
✅ **LangGraph Integration**: Leverages modern agentic orchestration patterns

## Dependencies

- `langgraph>=1.1.0` - Multi-agent orchestration
- `langchain>=1.2.0` - LLM framework
- `langchain-google-genai>=4.2.0` - Google Gemini integration
- `python-dotenv>=1.2.0` - Environment management
- `pydantic>=2.0.0` - Data validation

## Configuration

Adjust LLM parameters in `src/agents.py`:
- `temperature=0.7` - Controls response creativity
- `model="gemini-2.5-flash"` - Fast, efficient Gemini model

## Future Extensions

- [ ] Batch pipeline for multiple student profiles
- [ ] Fine-tuning on synthesized data
- [ ] Evaluation metrics for dialogue quality
- [ ] Support for other domains (math, science)
- [ ] Interactive UI for dialogue exploration

## References

Based on: **SocraticLM** - Framework for synthesizing pedagogical content using multi-agent Socratic dialogue.
