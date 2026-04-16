"""Data loading utilities for SAT questions."""
import json
from .text_utils import strip_html


def load_sat_examples_from_json(data_file_path: str, num_questions: int = 5):
    """Load multiple SAT examples from the filtered questions JSON file."""
    with open(data_file_path, 'r') as f:
        data = json.load(f)

    examples = []
    for i, key in enumerate(list(data.keys())[:num_questions]):
        entry = data[key]

        # Extract relevant fields
        stimulus = strip_html(entry['content']['stimulus'])
        rationale = strip_html(entry['content']['rationale'])
        question_stem = strip_html(entry['content']['stem'])
        reasoning_step = entry.get('reasoning_step', '')  # Get reasoning steps
        skill_desc = entry.get('skill_desc', '')
        correct_answer_labels = entry.get('content', {}).get('correct_answer', [])
        correct_answer_option = None
        correct_key = None

        # Find the correct answer based on the keys field
        if 'keys' in entry['content'] and entry['content']['keys']:
            correct_key = entry['content']['keys'][0]
            for option in entry['content']['answerOptions']:
                if option['id'] == correct_key:
                    correct_answer_option = strip_html(option['content'])
                    break

        # Extract all answer options
        answer_options = []
        for idx, option in enumerate(entry['content']['answerOptions']):
            answer_options.append({
                "id": option['id'],
                "content": strip_html(option['content']),
                "is_correct": option['id'] == correct_key
            })

        examples.append({
            "question_stem": question_stem,
            "passage": stimulus,
            "answer_options": answer_options,
            "correct_answer": f"The correct answer is: {correct_answer_option}\n\nRationale: {rationale}",
            "correct_answer_labels": correct_answer_labels,
            "skill_desc": skill_desc,
            "reasoning_step": reasoning_step,
        })

    return examples


def extract_first_question_from_reasoning(reasoning_step: str) -> str:
    """Extract the first question from the reasoning_step.

    The reasoning_step contains multi-turn Q&A separated by ** markers.
    This extracts the first question to use as T1.
    """
    if not reasoning_step:
        return "Let's analyze this passage carefully. What key information stands out to you?"

    # Split by ** which separates questions from answers/explanations
    parts = reasoning_step.split("**")
    if parts:
        # The first part before ** is the first question
        first_question = parts[0].strip()
        if first_question:
            return first_question

    return "Let's analyze this passage carefully. What key information stands out to you?"


def extract_steps_from_reasoning(reasoning_step: str) -> list[str]:
    """Extract step-like guiding questions from reasoning_step text."""
    import re
    
    if not reasoning_step:
        return []

    steps = []
    for match in re.findall(r"([^*\n][^*]*?)\s*\*\*", reasoning_step):
        step = match.strip()
        if step:
            steps.append(step)

    if steps:
        return steps

    fallback_steps = [line.strip() for line in reasoning_step.splitlines() if line.strip()]
    return fallback_steps
