"""
State definition for the Dean-Teacher-Student (DTS) Socratic data synthesis pipeline.
"""

from typing import TypedDict, List


class DTSState(TypedDict):
    """
    State dictionary for the DTS multi-agent pipeline.
    Tracks the conversation, student profile, and synthesis metadata.
    """
    # Core educational content
    passage: str
    """The SAT reading passage."""

    question_stem: str
    """The actual question being asked (e.g., 'The author's primary purpose...')"""

    answer_options: list
    """List of 4 answer options with id and content."""

    correct_answer: str
    """The correct answer and comprehensive rationale."""

    correct_answer_labels: List[str]
    """Original correct answer labels from source data (e.g., [\"B\"])."""

    skill_desc: str
    """Original skill descriptor from source data (e.g., 'Inferences')."""

    reasoning_step: str
    """Multi-turn Q&A showing the problem-solving logic and process of elimination."""

    step_1_question: str
    """The initial guiding question for the student (T1)."""

    # Dialogue history for fine-tuning
    history: List[dict]
    """
    Official dialogue history formatted as a list of dicts:
    [{"role": "teacher", "content": str}, {"role": "student", "content": str}, ...]
    """

    # Internal state for processing
    teacher_draft: str
    """The Teacher's raw Socratic response (hidden from Student, before Dean revision)."""

    is_terminated: bool
    """Flag to stop the graph when [END] is detected."""

    last_student_situation: str
    """Most recent student-selected situation tag, e.g., "(1)" to "(6)"."""

    last_student_situation_reasoning: str
    """Most recent student reasoning for the selected situation."""

    student_situations: List[str]
    """Situation tag for each student turn, ordered chronologically."""

    student_situation_reasonings: List[str]
    """Reasoning for each student situation selection, ordered chronologically."""

    dean_mode: str
    """Dean execution mode: 'per_turn' (default) or 'review_only'."""

    student_latencies: List[float]
    """Per-turn Student node elapsed time in seconds."""

    teacher_latencies: List[float]
    """Per-turn Teacher node elapsed time in seconds."""

    dean_latencies: List[float]
    """Per-turn Dean node elapsed time in seconds (0 when skipped)."""

    dean_final_latencies: List[float]
    """Final Dean review latencies in seconds (review_only mode)."""

    dean_final_review: str
    """Summary note from final Dean review pass."""
