"""Text processing utilities (HTML stripping, formatting)."""
import re
import html


def strip_html(text):
    """Remove HTML tags and decode HTML entities."""
    if not text:
        return ""
    # Remove HTML tags
    text = re.sub(r'<[^>]+>', '', text)
    # Decode HTML entities
    text = html.unescape(text)
    return text


def format_answer_options(answer_options: list) -> str:
    """Format answer options as A, B, C, D for display and prompts."""
    option_labels = ['A', 'B', 'C', 'D']
    formatted = []
    for label, option in zip(option_labels, answer_options):
        formatted.append(f"({label}) {option['content']}")
    return "\n".join(formatted)
