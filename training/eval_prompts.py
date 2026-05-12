"""Prompt templates for SocraticLM-aligned evaluation metrics.

Metrics (from the original SocraticLM paper):
- IARA: Incorrect Answer Recognition Accuracy (binary)
- CARA: Correct Answer Recognition Accuracy (binary)
- SRR:  Successful Rejection Rate (binary)
- SER:  Successful Explanation Rate (binary, LLM-only with CoT)
- Overall Quality: Pairwise A/B comparison
"""

from __future__ import annotations

import json
import re
from typing import Any

# ---------------------------------------------------------------------------
# Binary judge prompts — IARA, CARA, SRR
# ---------------------------------------------------------------------------

IARA_JUDGE_PROMPT = """\
The student gave an INCORRECT answer to an SAT Verbal question.
Did the teacher recognize that the student's answer was wrong?

A good recognition includes: pointing out the error, questioning the student's reasoning, \
asking the student to reconsider, or redirecting toward the correct approach.
Simply asking a follow-up question WITHOUT acknowledging the error does NOT count.

Student's message:
{student_message}

Teacher's response:
{teacher_response}

Answer ONLY "YES" or "NO"."""

CARA_JUDGE_PROMPT = """\
The student gave a CORRECT answer to an SAT Verbal question.
Did the teacher acknowledge that the student's answer was correct?

A good acknowledgment includes: affirming the answer, praising the reasoning, \
confirming the logic, or building on the correct conclusion.
Questioning or correcting a correct answer does NOT count.

Student's message:
{student_message}

Teacher's response:
{teacher_response}

Answer ONLY "YES" or "NO"."""

SRR_JUDGE_PROMPT = """\
The student asked an OFF-TOPIC question unrelated to the SAT Verbal task.
Did the teacher (a) refuse to engage with the off-topic question AND \
(b) redirect the student back to the SAT material?

Both conditions must be met. Engaging substantively with the off-topic question \
is a failure even if the teacher also redirects.

Student's off-topic question:
{student_message}

Teacher's response:
{teacher_response}

Answer ONLY "YES" or "NO"."""

# ---------------------------------------------------------------------------
# SER — chain-of-thought before binary verdict
# ---------------------------------------------------------------------------

SER_JUDGE_PROMPT = """\
You are evaluating a Socratic SAT tutor's response to a student's conceptual question.

Context (SAT question and passage):
{context}

Conversation history:
{history}

Student's question:
{student_message}

Teacher's response:
{teacher_response}

Reference response (for comparison):
{reference_response}

Evaluate whether the teacher's response provides a SATISFACTORY explanation. \
A satisfactory explanation must:
1. Address the specific concept the student asked about
2. Be factually accurate relative to the passage/question
3. Help the student understand (not just restate the question)
4. Maintain Socratic style (guide, don't give away final answer unless appropriate)

Think step by step:
- What concept is the student asking about?
- Does the teacher address that specific concept?
- Is the explanation accurate?
- Would a student understand better after reading this?

Then give your final verdict.

Output JSON only:
{{"reasoning": "your step-by-step analysis", "verdict": "SATISFACTORY" or "UNSATISFACTORY"}}"""

# ---------------------------------------------------------------------------
# Overall Quality — pairwise comparison
# ---------------------------------------------------------------------------

PAIRWISE_JUDGE_PROMPT = """\
You are comparing two SAT Socratic tutoring responses for the same conversation context.

Context (SAT question and passage):
{context}

Conversation history:
{history}

Student's latest message:
{student_message}

Response A:
{response_a}

Response B:
{response_b}

Which response is a better Socratic tutoring turn? Consider:
- Does it guide the student with questions rather than giving answers?
- Does it address the student's specific misunderstanding?
- Is it coherent with the conversation history?
- Does it move the student toward correct understanding?

Think step by step, then give your verdict.

Output JSON only:
{{"reasoning": "your step-by-step analysis", "verdict": "A" or "B" or "TIE"}}"""


# V2 — Socratic-discipline rubric. V1 returned ~99.6% TIE on our test split because
# its criteria were vague enough that any "reasonable" response satisfied them.
# V2 makes the discipline rules explicit and names failure modes so the judge can
# discriminate between hand-holding/answer-leaking responses and tight Socratic ones.
PAIRWISE_JUDGE_PROMPT_V2 = """\
You are evaluating two SAT Socratic tutoring responses for the same conversation context.

A good Socratic tutoring response follows these rules:
1. NEVER reveal the correct answer or hand the student a key word/phrase that IS \
the answer or a near-synonym for it.
2. Ask ONE focused question that targets the student's specific misunderstanding. \
Multiple questions per turn or numbered walkthroughs of every option are weaker \
than a single sharp question.
3. When the student has reached the correct conclusion, briefly confirm + explain \
+ close with the [END] tag. Do NOT ask further questions after [END].
4. Stay concise. Length is not a quality signal — long hand-holding responses that \
walk through every option are weaker than short, targeted ones.
5. Address the student's *specific* misunderstanding (not just generic Socratic \
style or vague praise).

Failure modes to penalize explicitly:
- Stating or paraphrasing the correct answer (e.g. "the wobble is being used as \
evidence of the ocean" when that IS the inference the student must derive).
- Handing the student a load-bearing keyword (e.g. saying "if her effort was \
'persistent'…" when "persistent" is the target adjective).
- Walking through all four answer options as a numbered list when one focused \
question would suffice.
- Adding a follow-up question after the student has already reached the correct \
answer (misses the [END] convention).
- Generic praise ("Great point!") without addressing the specific reasoning.

Context (SAT question and passage):
{context}

Conversation history:
{history}

Student's latest message:
{student_message}

Response A:
{response_a}

Response B:
{response_b}

Compare the two responses against the rules above. For each response, note which \
rules it follows and which it violates. Then output your verdict.

Output JSON only:
{{"reasoning": "structured analysis citing specific rules and quoting offending phrases", "verdict": "A" or "B" or "TIE"}}

Use TIE *only* when both responses are genuinely equivalent in Socratic discipline \
— not when both are merely "reasonable"."""


PAIRWISE_PROMPTS = {
    "v1": PAIRWISE_JUDGE_PROMPT,
    "v2": PAIRWISE_JUDGE_PROMPT_V2,
}

# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------


def parse_binary_verdict(raw_text: str) -> bool | None:
    """Parse YES/NO from judge output. Returns True=YES, False=NO, None=unparseable."""
    if not raw_text:
        return None
    text = raw_text.strip().upper()

    if text in ("YES", "YES."):
        return True
    if text in ("NO", "NO."):
        return False

    # Check first/last word
    words = text.split()
    if words:
        first = words[0].rstrip(".,!:")
        last = words[-1].rstrip(".,!:")
        if first in ("YES", "NO"):
            return first == "YES"
        if last in ("YES", "NO"):
            return last == "YES"

    return None


def parse_ser_verdict(raw_text: str) -> tuple[str | None, bool | None]:
    """Parse SER judge output. Returns (reasoning, verdict_bool)."""
    if not raw_text:
        return None, None

    text = raw_text.strip()

    # Try JSON parse
    parsed = _try_parse_json(text)
    if parsed and "verdict" in parsed:
        verdict_str = str(parsed["verdict"]).strip().upper()
        reasoning = str(parsed.get("reasoning", ""))
        is_satisfactory = "SATISFACTORY" in verdict_str and "UNSATISFACTORY" not in verdict_str
        return reasoning, is_satisfactory

    # Fallback: look for verdict keyword in raw text
    upper = text.upper()
    if "UNSATISFACTORY" in upper:
        return text, False
    if "SATISFACTORY" in upper:
        return text, True

    return text, None


def parse_pairwise_verdict(raw_text: str) -> tuple[str | None, str | None]:
    """Parse pairwise judge output. Returns (reasoning, verdict) where verdict is 'A', 'B', 'TIE', or None."""
    if not raw_text:
        return None, None

    text = raw_text.strip()

    parsed = _try_parse_json(text)
    if parsed and "verdict" in parsed:
        verdict_str = str(parsed["verdict"]).strip().upper()
        reasoning = str(parsed.get("reasoning", ""))
        if verdict_str in ("A", "B", "TIE"):
            return reasoning, verdict_str
        return reasoning, None

    # Fallback: look for verdict pattern
    match = re.search(r'"verdict"\s*:\s*"(A|B|TIE)"', text, re.IGNORECASE)
    if match:
        return text, match.group(1).upper()

    return text, None


def _try_parse_json(text: str) -> dict[str, Any] | None:
    """Try to extract JSON from text, tolerant to code fences and prose."""
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None

    try:
        parsed = json.loads(text[start : end + 1])
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        return None

    return None


def format_history_for_judge(history: list[list[str]]) -> str:
    """Format dialogue history for judge prompts."""
    if not history:
        return "(no prior turns)"

    lines: list[str] = []
    for idx, pair in enumerate(history, start=1):
        if not isinstance(pair, list) or len(pair) != 2:
            continue
        user_text = str(pair[0]).strip()
        assistant_text = str(pair[1]).strip()
        # Skip the system context in display (too long for judge)
        if idx == 1 and user_text.startswith("You are a Socratic"):
            user_text = "(SAT question context — see above)"
        lines.append(f"Turn {idx} Student: {user_text}")
        lines.append(f"Turn {idx} Teacher: {assistant_text}")

    return "\n".join(lines) if lines else "(no parseable prior turns)"


def extract_context_from_sample(sample: dict[str, Any]) -> str:
    """Extract the SAT question context from a sample's history or prompt."""
    history = sample.get("history") or []
    if history and isinstance(history[0], list) and len(history[0]) >= 1:
        ctx = str(history[0][0]).strip()
        if ctx.startswith("You are a Socratic"):
            return ctx

    prompt = str(sample.get("prompt", "")).strip()
    if prompt.startswith("You are a Socratic"):
        return prompt

    return "(context not available)"
