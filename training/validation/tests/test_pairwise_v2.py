"""Sanity tests for the V2 pairwise judge prompt.

V1 returned ~99.6% TIE on our test split because its 4-criterion list was too
vague. V2 makes Socratic discipline rules explicit and names failure modes.
These tests don't call the LLM — they just verify the prompt template carries
the right anchors and the registry wiring is sound.
"""
from __future__ import annotations

from training.eval_prompts import (
    PAIRWISE_JUDGE_PROMPT,
    PAIRWISE_JUDGE_PROMPT_V2,
    PAIRWISE_PROMPTS,
)


def test_v2_includes_explicit_socratic_rules():
    p = PAIRWISE_JUDGE_PROMPT_V2
    # Numbered rules
    assert "1. NEVER reveal the correct answer" in p
    assert "ONE focused question" in p
    assert "[END] tag" in p
    assert "concise" in p.lower()
    # Failure-mode anchors
    assert "Stating or paraphrasing the correct answer" in p
    assert "load-bearing keyword" in p
    assert "numbered list" in p
    assert "follow-up question after the student" in p
    assert "Generic praise" in p


def test_v2_carries_format_placeholders():
    # Same placeholders V1 used — must be preserved so the existing format() call works.
    for ph in ("{context}", "{history}", "{student_message}", "{response_a}", "{response_b}"):
        assert ph in PAIRWISE_JUDGE_PROMPT_V2


def test_v2_emits_same_verdict_format_as_v1():
    # parse_pairwise_verdict must keep working — verdict must be "A"/"B"/"TIE" JSON.
    assert '"verdict": "A" or "B" or "TIE"' in PAIRWISE_JUDGE_PROMPT_V2
    assert '"verdict": "A" or "B" or "TIE"' in PAIRWISE_JUDGE_PROMPT


def test_v2_constrains_tie_usage():
    # The original prompt accepted TIE as a default; V2 must explicitly narrow it.
    assert "TIE" in PAIRWISE_JUDGE_PROMPT_V2
    assert "genuinely equivalent" in PAIRWISE_JUDGE_PROMPT_V2


def test_pairwise_prompts_registry():
    assert PAIRWISE_PROMPTS["v1"] is PAIRWISE_JUDGE_PROMPT
    assert PAIRWISE_PROMPTS["v2"] is PAIRWISE_JUDGE_PROMPT_V2
    assert set(PAIRWISE_PROMPTS.keys()) == {"v1", "v2"}


def test_v1_unchanged_for_reproducibility():
    # V1 must still be retrievable verbatim — the spec invariant is that
    # legacy prompts stay in eval_prompts.py.
    assert PAIRWISE_JUDGE_PROMPT.startswith("You are comparing two SAT Socratic")
    assert "Which response is a better Socratic tutoring turn?" in PAIRWISE_JUDGE_PROMPT
