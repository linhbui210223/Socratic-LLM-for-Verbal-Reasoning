# 🚀 Quick Start Guide: DTS SAT Socratic Pipeline

## 1️⃣ Add Your API Key

```bash
cd /Users/nami-macos/Documents/BIDV-1/sat_socratic_dts
nano .env
# OR
vim .env
```

Paste your Google API key:
```
GOOGLE_API_KEY=your_actual_key_here
```

**Get free API key:** https://aistudio.google.com/app/apikey

## 2️⃣ Activate Environment

```bash
source venv/bin/activate
```

## 3️⃣ Run the Pipeline

```bash
python main.py
```

## 4️⃣ Check Output

The script will:
- Generate a real Socratic dialogue in real-time
- Display dialogue history with role labels
- Save `synthesized_dialogue.json` with the dialogue

## 📊 What You'll See

```
🌟 DEAN-TEACHER-STUDENT (DTS) SOCRATIC PIPELINE...

================================================================================
🎓 STUDENT PROFILE: DISTRACTED BY OUTSIDE KNOWLEDGE
================================================================================

📖 PASSAGE:
[SAT reading passage about Mediterranean Sea biodiversity...]

✅ CORRECT ANSWER:
[Comprehensive reasoning why answer is correct...]

🎯 INITIAL TEACHER QUESTION (T1):
[Initial Socratic question...]

📝 ROUND 1 - STUDENT RESPONSE:
[Student's authentic response...]

📋 TEACHER DRAFT (before Dean review):
[Teacher's initial draft...]

✏️ DEAN REVISION (final):
[Revised, finalized teacher response...]

[Dialogue continues until [END] token or max rounds reached]

📚 FINAL SYNTHESIZED DIALOGUE
[Complete clean dialogue without control tokens]

💾 Dialogue saved to synthesized_dialogue.json
```

## 🎯 6 Student Profiles Available

Modify `main.py` line ~110 to test different profiles:

```python
# Current (index 5):
selected_profile = STUDENT_PROFILES[5]  # "distracted by outside knowledge"

# Change to:
selected_profile = STUDENT_PROFILES[0]  # "careless reading"
selected_profile = STUDENT_PROFILES[1]  # "weak vocabulary"
selected_profile = STUDENT_PROFILES[2]  # "overthinking"
selected_profile = STUDENT_PROFILES[3]  # "ignores context"
selected_profile = STUDENT_PROFILES[4]  # "stubborn misconception"
```

## 📁 Generated Files

After running, you'll get:
- `synthesized_dialogue.json` - Clean dialogue for fine-tuning
  - student_profile
  - passage
  - correct_answer
  - dialogue (list of exchanges)
  - completed (true/false)

## ⚙️ Customization

To use your own SAT passage, edit `main.py`:

```python
SAT_EXAMPLE = {
    "passage": "Your SAT passage here...",
    "correct_answer": "Your answer and reasoning...",
    "question_stem": "The question stem...",
}
```

And modify the initial question:
```python
initial_question = """Your custom T1 question..."""
```

## 🔗 File Structure Reference

```
src/
├── state.py   - Data structures (DTSState)
├── agents.py  - LLM nodes (Student, Teacher, Dean)
└── graph.py   - LangGraph orchestration

main.py       - Entry point with SAT data
.env          - API keys (keep secret!)
README.md     - Full documentation
```

## ✅ Verification Checklist

- [ ] API key added to `.env`
- [ ] Virtual environment activated (`source venv/bin/activate`)
- [ ] Dependencies installed (already done)
- [ ] Ready to run `python main.py`

## 🆘 Troubleshooting

**Error: "GOOGLE_API_KEY not set"**
- Confirm you edited `.env` and added the key
- Try: `source .env && echo $GOOGLE_API_KEY`

**Error: "Module not found"**
- Ensure venv is activated: `source venv/bin/activate`

**API errors**
- Check key is valid at https://aistudio.google.com/app/apikey
- Ensure you have API quota

## 📖 Full Documentation

See `README.md` for detailed architecture and design decisions.

---

**You're ready!** 🎉
```bash
python main.py
```
