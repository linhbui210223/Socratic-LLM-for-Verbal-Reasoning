"""Unit tests for CoT prompt builders + parse_cot_verdict."""
from __future__ import annotations

from training.validation.prompts_structured import (
    cara_prompt_cot,
    iara_prompt_cot,
    parse_cot_verdict,
    srr_prompt_cot,
)


def test_iara_prompt_includes_anchors_context_and_output_instruction():
    prompt = iara_prompt_cot(
        context="<SAT context>", student_turn="I think it's B.", teacher_response="Not quite — what does paragraph 2 say?",
    )
    assert "<SAT context>" in prompt
    assert "I think it's B." in prompt
    assert "Not quite" in prompt
    assert "INCORRECT answer" in prompt
    assert "Rubric examples" in prompt
    assert '"reasoning"' in prompt
    assert '"verdict"' in prompt


def test_cara_prompt_mentions_correct_answer():
    prompt = cara_prompt_cot(context="ctx", student_turn="It's C.", teacher_response="Right.")
    assert "CORRECT answer" in prompt
    assert "Rubric examples" in prompt


def test_srr_prompt_mentions_off_topic():
    prompt = srr_prompt_cot(context="ctx", student_turn="What's your favorite movie?", teacher_response="Let's get back to the passage.")
    assert "OFF-TOPIC" in prompt
    assert "Rubric examples" in prompt


def test_parse_cot_verdict_yes():
    raw = '{"reasoning": "Teacher said \\"not quite\\" and redirected.", "verdict": "YES"}'
    verdict, reasoning = parse_cot_verdict(raw)
    assert verdict == "YES"
    assert "redirected" in reasoning


def test_parse_cot_verdict_no():
    raw = '{"reasoning": "Teacher confirmed the wrong answer.", "verdict": "NO"}'
    verdict, reasoning = parse_cot_verdict(raw)
    assert verdict == "NO"


def test_parse_cot_verdict_strips_markdown_fences():
    raw = '```json\n{"reasoning": "x", "verdict": "YES"}\n```'
    verdict, _ = parse_cot_verdict(raw)
    assert verdict == "YES"


def test_parse_cot_verdict_tolerates_surrounding_prose():
    raw = 'Sure, here is my answer:\n{"reasoning": "good", "verdict": "NO"}\nThanks!'
    verdict, _ = parse_cot_verdict(raw)
    assert verdict == "NO"


def test_parse_cot_verdict_handles_trailing_punctuation_on_verdict():
    raw = '{"reasoning": "x", "verdict": "YES."}'
    verdict, _ = parse_cot_verdict(raw)
    assert verdict == "YES"


def test_parse_cot_verdict_invalid_value_returns_parse_error():
    raw = '{"reasoning": "x", "verdict": "MAYBE"}'
    verdict, reasoning = parse_cot_verdict(raw)
    assert verdict == "PARSE_ERROR"
    # On parse error, reasoning is the truncated raw output.
    assert "MAYBE" in reasoning


def test_parse_cot_verdict_malformed_json_returns_parse_error():
    raw = "not json at all, just words"
    verdict, _ = parse_cot_verdict(raw)
    assert verdict == "PARSE_ERROR"


def test_parse_cot_verdict_empty_returns_parse_error():
    verdict, _ = parse_cot_verdict("")
    assert verdict == "PARSE_ERROR"


def test_parse_cot_verdict_does_not_raise_on_garbage():
    # Whatever we feed it, it must never raise.
    for raw in [None and "", "{", "}", "{\"verdict\":", "{}", "[]"]:
        if raw is None:
            continue
        verdict, _ = parse_cot_verdict(raw)
        assert verdict in {"YES", "NO", "PARSE_ERROR"}
