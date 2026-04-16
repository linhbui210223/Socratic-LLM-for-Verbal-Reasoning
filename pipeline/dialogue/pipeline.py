"""Dialogue execution module."""
from src.state import DTSState
from src.graph import dts_graph, dts_graph_review_only
from src.agents import dean_final_review_node
from pipeline.utils.text_utils import format_answer_options


def build_natural_initial_teacher_turn(initial_question: str) -> str:
    """Wrap the extracted Step 1 question with a natural tutor lead-in."""
    question = (initial_question or "").strip()
    if not question:
        return "To solve this problem, let's start with this: what detail in the passage feels most important?"

    normalized = question.lower()
    if normalized.startswith("to solve this problem") or normalized.startswith("let's start"):
        return question

    return f"To solve this problem, we need to figure out this first: {question}"


def run_dts_pipeline(
    question_stem: str,
    passage: str,
    answer_options: list,
    correct_answer: str,
    correct_answer_labels: list[str],
    skill_desc: str,
    reasoning_step: str,
    initial_question: str,
    max_rounds: int = 12,
    dean_mode: str = "review_only",
) -> tuple[DTSState, str]:
    """
    Execute the DTS pipeline for a single dialogue variant.

    Args:
        question_stem: The SAT question
        passage: The SAT reading passage
        answer_options: List of 4 multiple choice options
        correct_answer: The correct answer with rationale
        correct_answer_labels: Original correct answer labels from source data
        skill_desc: Skill descriptor from source data
        reasoning_step: Multi-turn Q&A showing the problem-solving logic and elimination strategy
        initial_question: The first Teacher question (T1) - extracted from reasoning_step
        max_rounds: Safety limit on dialogue rounds to prevent infinite loops

    Returns:
        Tuple of (final state, stop reason)
    """
    initial_teacher_turn = build_natural_initial_teacher_turn(initial_question)

    # Initialize state
    initial_state: DTSState = {
        "question_stem": question_stem,
        "passage": passage,
        "answer_options": answer_options,
        "correct_answer": correct_answer,
        "correct_answer_labels": correct_answer_labels,
        "skill_desc": skill_desc,
        "reasoning_step": reasoning_step,
        "step_1_question": initial_question,
        "history": [{"role": "teacher", "content": initial_teacher_turn}],
        "teacher_draft": "",
        "is_terminated": False,
        "last_student_situation": "(1)",
        "last_student_situation_reasoning": "",
        "student_situations": [],
        "student_situation_reasonings": [],
        "dean_mode": dean_mode,
        "student_latencies": [],
        "teacher_latencies": [],
        "dean_latencies": [],
        "dean_final_latencies": [],
        "dean_final_review": "",
    }

    print(f"\n{'='*80}")
    print(f"🎓 DTS RUN STARTED")
    print(f"{'='*80}")
    print(f"\n📖 PASSAGE:\n{passage}\n")
    print(f"❓ QUESTION:\n{question_stem}\n")
    print(f"📋 ANSWER OPTIONS:\n{format_answer_options(answer_options)}\n")
    print(f"✅ CORRECT ANSWER:\n{correct_answer}\n")
    print(f"🧠 REASONING STRATEGY:\n{reasoning_step}\n")
    print(f"📍 T1 (RAW STEP-1 QUESTION):\n{initial_question}\n")
    print(f"🗣️ T1 (NATURALIZED):\n{initial_teacher_turn}\n")
    print(f"🧭 DEAN MODE: {dean_mode}\n")

    # Run the graph with safety limit
    round_num = 0
    state = initial_state
    stop_reason = "max_rounds_or_stream_end"
    graph = dts_graph_review_only if dean_mode == "review_only" else dts_graph

    try:
        for event in graph.stream(state, {"recursion_limit": max_rounds}):
            round_num += 1
            node_name = list(event.keys())[0]
            node_state = event[node_name]

            if node_name == "student":
                student_response = node_state["history"][-1]["content"]
                print(f"📝 ROUND {round_num} - STUDENT RESPONSE:\n{student_response}\n")

            elif node_name == "teacher":
                if dean_mode == "review_only":
                    teacher_final = node_state["history"][-1]["content"]
                    print(f"👨‍🏫 TEACHER RESPONSE:\n{teacher_final}\n")
                else:
                    teacher_draft = node_state["teacher_draft"]
                    print(f"📋 TEACHER DRAFT (before Dean review):\n{teacher_draft}\n")

            elif node_name == "dean":
                if len(node_state["history"]) > round_num:
                    teacher_final = node_state["history"][-1]["content"]
                    print(f"✏️ DEAN REVISION (final):\n{teacher_final}\n")

            state = node_state

            if state["is_terminated"]:
                print(f"🎓 DIALOGUE COMPLETE! Teaching objective achieved.\n")
                stop_reason = "terminated"
                break

        if state["is_terminated"] and dean_mode == "review_only":
            state = dean_final_review_node(state)
            if state.get("dean_final_review"):
                print(f"🏁 DEAN FINAL REVIEW: {state['dean_final_review']}\n")

    except Exception as e:
        err_text = str(e).lower()
        if "recursion limit" in err_text:
            stop_reason = "recursion_limit"
        elif any(tag in err_text for tag in ["503", "429", "unavailable", "rate", "resource exhausted", "deadline", "timeout"]):
            stop_reason = "rate_limited"
        else:
            stop_reason = "error"
        print(f"⚠️ Error during execution: {e}\n")

    def summarize(name: str, values: list[float]) -> None:
        if not values:
            return
        print(
            f"⏱️ {name}: calls={len(values)}, avg={sum(values)/len(values):.2f}s, "
            f"min={min(values):.2f}s, max={max(values):.2f}s"
        )

    print("\n📊 LATENCY SUMMARY")
    summarize("student", state.get("student_latencies", []))
    summarize("teacher", state.get("teacher_latencies", []))
    summarize("dean_turn", state.get("dean_latencies", []))
    summarize("dean_final", state.get("dean_final_latencies", []))

    return state, stop_reason
