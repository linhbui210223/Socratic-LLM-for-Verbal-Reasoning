"""Dialogue export utilities."""
from src.state import DTSState


def format_dialogue_output(state: DTSState) -> str:
    """Pretty-print the final synthesized dialogue."""
    output = []
    output.append("\n" + "="*80)
    output.append("📚 FINAL SYNTHESIZED DIALOGUE")
    output.append("="*80 + "\n")

    for item in state["history"]:
        role = item["role"].upper()
        content = item["content"]
        if role == "TEACHER":
            output.append(f"👨‍🏫 TEACHER:\n{content}\n")
        else:
            output.append(f"👧 STUDENT:\n{content}\n")

    output.append("="*80 + "\n")
    return "\n".join(output)


def build_dialogue_turns_for_export(state: DTSState) -> list[dict]:
    """Convert role-based history to paired system/user turns with user_type."""
    history = state["history"]
    situation_tags = state.get("student_situations", [])
    turns = []

    student_idx = 0
    i = 0
    while i + 1 < len(history):
        current = history[i]
        nxt = history[i + 1]
        if current["role"] == "teacher" and nxt["role"] == "student":
            user_type = situation_tags[student_idx] if student_idx < len(situation_tags) else "(1)"
            turns.append(
                {
                    "system": current["content"],
                    "user": nxt["content"],
                    "user_type": user_type,
                }
            )
            student_idx += 1
            i += 2
        else:
            i += 1

    if state["is_terminated"] and history and history[-1]["role"] == "teacher":
        turns.append({"END": "True", "system": history[-1]["content"]})

    return turns
