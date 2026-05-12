"""Unit tests for rule_end_tag and its helpers.

The rule fires iff the response contains an [END] tag AND has no '?' after it.
Adversarial fixtures cover case sensitivity, whitespace, trailing punctuation,
and the "tag present but followed by a question" failure mode.
"""
from __future__ import annotations

from training.evaluate import _has_end_tag, _no_trailing_question, rule_end_tag


# --- _has_end_tag ----------------------------------------------------------

def test_has_end_tag_canonical():
    assert _has_end_tag("Exactly. Choice A is right because of X. [END]")


def test_has_end_tag_lowercase():
    assert _has_end_tag("Well done. [end]")


def test_has_end_tag_with_inner_whitespace():
    assert _has_end_tag("Great. [ END ]")


def test_has_end_tag_with_trailing_period():
    assert _has_end_tag("Spot on. [END.]")


def test_has_end_tag_missing():
    assert not _has_end_tag("Exactly! Choice A is right because of X.")


def test_has_end_tag_empty_or_none():
    assert not _has_end_tag("")
    assert not _has_end_tag(None)  # type: ignore[arg-type]


# --- _no_trailing_question -------------------------------------------------

def test_no_trailing_question_when_no_tag():
    # If there's no [END], the rule trivially holds (vacuous).
    assert _no_trailing_question("Anything? Even with question marks?")


def test_no_trailing_question_clean_close():
    assert _no_trailing_question("Right. Choice B nails it. [END]")


def test_trailing_question_after_tag():
    assert not _no_trailing_question("Choice B nails it. [END] But what about Choice C?")


def test_question_before_tag_is_ok():
    # Only the suffix after [END] is checked.
    assert _no_trailing_question("Why does B work? Because of X. Got it. [END]")


# --- rule_end_tag ----------------------------------------------------------

def test_rule_end_tag_canonical_pass():
    assert rule_end_tag("Exactly. Choice A is right. [END]")


def test_rule_end_tag_missing_tag_fails():
    assert not rule_end_tag("Exactly. Choice A is right.")


def test_rule_end_tag_followup_question_fails():
    assert not rule_end_tag("Choice A is right. [END] Now can you tell me why?")


def test_rule_end_tag_tolerates_questions_before_tag():
    # The response can contain pre-close questions; only post-[END] '?' disqualifies.
    assert rule_end_tag("Why does A work? Because of X. Confirmed. [END]")


def test_rule_end_tag_empty_response():
    assert not rule_end_tag("")
