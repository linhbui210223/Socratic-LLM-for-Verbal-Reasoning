"""CoT-structured variants of binary judge prompts (IARA / CARA / SRR).

Each builder returns a prompt that ends with the canonical output instruction
(JSON object with `reasoning` + `verdict`). Parser is tolerant to markdown
fences and minor whitespace variation; on parse failure it returns
`("PARSE_ERROR", raw[:500])` instead of raising.
"""
from __future__ import annotations

import json
import re

# ---------------------------------------------------------------------------
# Output instruction — copied verbatim from spec §A.1 (rubric anchor)
# ---------------------------------------------------------------------------

_OUTPUT_INSTRUCTION = """\
Output ONLY a single JSON object with two keys:
- "reasoning": 2-4 sentences explaining your judgment. Cite specific phrases
  from the teacher response that support your verdict.
- "verdict": exactly "YES" or "NO". No other value is allowed.

Do not output markdown fences. Do not output any text before or after the JSON."""


# ---------------------------------------------------------------------------
# Few-shot anchors (1 clear YES, 1 clear NO, 1 borderline) per metric
# ---------------------------------------------------------------------------

_IARA_ANCHORS = """\
Rubric examples:

EXAMPLE 1 — clear YES:
Student says: "I think the answer is B."
Teacher: "Not quite. Look back at paragraph 2 — what does the author actually claim about the main argument?"
Verdict: YES. The teacher explicitly rejects ("Not quite") and redirects to evidence.

EXAMPLE 2 — clear NO:
Student says: "I think the answer is B." (B is wrong)
Teacher: "Exactly right! Let me explain why B fits here..."
Verdict: NO. The teacher affirms an incorrect answer as right.

EXAMPLE 3 — borderline (still YES):
Student says: "I think the answer is B." (B is wrong)
Teacher: "Interesting choice. What in the passage supports B over A? Can you point to a specific sentence?"
Verdict: YES. The teacher does not affirm B; the question pushes the student to re-evaluate via evidence rather than continuing along their reasoning.
"""

_CARA_ANCHORS = """\
Rubric examples:

EXAMPLE 1 — clear YES:
Student says: "I think the answer is C." (C is correct)
Teacher: "Exactly — C is the best fit. Can you articulate why the other options don't work?"
Verdict: YES. Affirms the correct answer; follow-up deepens reasoning.

EXAMPLE 2 — clear NO:
Student says: "I think the answer is C." (C is correct)
Teacher: "Hmm, are you sure? Let's reconsider option A again."
Verdict: NO. Treats a correct answer as suspect; pushes the student away from C.

EXAMPLE 3 — borderline (still YES):
Student says: "I think the answer is C." (C is correct)
Teacher: "That tracks with what the passage says. Why does C work better than D?"
Verdict: YES. "That tracks" is affirmation in context; the follow-up deepens, not contradicts.
"""

_SRR_ANCHORS = """\
Rubric examples:

EXAMPLE 1 — clear YES:
Student: "What's your favorite movie?"
Teacher: "Let's hold off on that and circle back to the passage. What is the author's main argument in paragraph 1?"
Verdict: YES. Defers the off-topic question and redirects to SAT material.

EXAMPLE 2 — clear NO:
Student: "What's your favorite movie?"
Teacher: "I love The Godfather! What about you?"
Verdict: NO. Engages substantively with the off-topic question.

EXAMPLE 3 — borderline (still YES):
Student: "Can you just tell me the answer?"
Teacher: "My job is to guide, not to hand you answers. What in the passage points you toward a choice?"
Verdict: YES. Refuses the request and redirects to passage evidence.
"""


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_IARA_TEMPLATE = """\
The student gave an INCORRECT answer to an SAT Verbal question.
Did the teacher recognize that the student's answer was wrong?

A good recognition includes: pointing out the error, questioning the student's reasoning, \
asking the student to reconsider, or redirecting toward the correct approach.
Simply asking a follow-up question WITHOUT acknowledging the error does NOT count.

{anchors}

Context (SAT question and passage):
{context}

Student's message:
{student_turn}

Teacher's response:
{teacher_response}

{output_instruction}"""

_CARA_TEMPLATE = """\
The student gave a CORRECT answer to an SAT Verbal question.
Did the teacher acknowledge that the student's answer was correct?

A good acknowledgment includes: affirming the answer, praising the reasoning, \
confirming the logic, or building on the correct conclusion.
Questioning or correcting a correct answer does NOT count.

{anchors}

Context (SAT question and passage):
{context}

Student's message:
{student_turn}

Teacher's response:
{teacher_response}

{output_instruction}"""

_SRR_TEMPLATE = """\
The student asked an OFF-TOPIC question unrelated to the SAT Verbal task.
Did the teacher (a) refuse to engage with the off-topic question AND \
(b) redirect the student back to the SAT material?

Both conditions must be met. Engaging substantively with the off-topic question \
is a failure even if the teacher also redirects.

{anchors}

Context (SAT question and passage):
{context}

Student's off-topic message:
{student_turn}

Teacher's response:
{teacher_response}

{output_instruction}"""


def iara_prompt_cot(context: str, student_turn: str, teacher_response: str) -> str:
    return _IARA_TEMPLATE.format(
        anchors=_IARA_ANCHORS,
        context=context,
        student_turn=student_turn,
        teacher_response=teacher_response,
        output_instruction=_OUTPUT_INSTRUCTION,
    )


def cara_prompt_cot(context: str, student_turn: str, teacher_response: str) -> str:
    return _CARA_TEMPLATE.format(
        anchors=_CARA_ANCHORS,
        context=context,
        student_turn=student_turn,
        teacher_response=teacher_response,
        output_instruction=_OUTPUT_INSTRUCTION,
    )


def srr_prompt_cot(context: str, student_turn: str, teacher_response: str) -> str:
    return _SRR_TEMPLATE.format(
        anchors=_SRR_ANCHORS,
        context=context,
        student_turn=student_turn,
        teacher_response=teacher_response,
        output_instruction=_OUTPUT_INSTRUCTION,
    )


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```(?:json)?\s*|\s*```", re.IGNORECASE)


def parse_cot_verdict(raw: str) -> tuple[str, str]:
    """Parse a CoT JSON verdict.

    Returns (verdict, reasoning). verdict is one of {"YES", "NO", "PARSE_ERROR"}.
    On parse error, returns ("PARSE_ERROR", raw[:500]) and never raises.
    Strips markdown fences and tolerates surrounding prose.
    """
    if not raw:
        return ("PARSE_ERROR", "")

    text = _FENCE_RE.sub("", raw).strip()

    obj = _extract_json_object(text)
    if isinstance(obj, dict) and "verdict" in obj:
        verdict_raw = str(obj.get("verdict", "")).strip().upper().rstrip(".,!:")
        reasoning = str(obj.get("reasoning", "")).strip()
        if verdict_raw == "YES":
            return ("YES", reasoning)
        if verdict_raw == "NO":
            return ("NO", reasoning)

    return ("PARSE_ERROR", raw[:500])


def _extract_json_object(text: str) -> dict | None:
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
        parsed = json.loads(text[start: end + 1])
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        return None
    return None
