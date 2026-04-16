"""
LangGraph state machine for the Dean-Teacher-Student (DTS) pipeline.
Orchestrates the multi-agent Socratic dialogue synthesis.
"""

import os
from langgraph.graph import StateGraph, START, END
from .state import DTSState
from .agents import student_node, teacher_node, dean_node


def _read_positive_int_env(name: str, default: int) -> int:
    """Read a positive integer env var safely; fall back to default on invalid values."""
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(raw)
        if value > 0:
            return value
    except ValueError:
        pass
    return default


MAX_STUDENT_TURNS = _read_positive_int_env("DTS_MAX_STUDENT_TURNS", 6)


def build_dts_graph(dean_mode: str = "per_turn"):
    """
    Builds the compiled LangGraph state machine for the DTS pipeline.

    Flow (per_turn):
    START -> Student -> Teacher -> Dean -> Conditional:
        - If is_terminated == True: END
        - Else: Student (loop)

    Flow (review_only):
    START -> Student -> Teacher -> Conditional:
        - If is_terminated == True: END
        - Else: Student (loop)
    """
    graph = StateGraph(DTSState)

    # Add nodes
    graph.add_node("student", student_node)
    graph.add_node("teacher", teacher_node)
    graph.add_node("dean", dean_node)

    # Add edges
    graph.add_edge(START, "student")  # Entry point: Student responds to initial T1
    graph.add_edge("student", "teacher")  # Student response triggers Teacher draft

    # Conditional edge: check if teaching is complete
    def should_continue(state: DTSState):
        """Termination condition: if is_terminated is True, end; else loop to student."""
        if state["is_terminated"]:
            return "end"

        student_turns = sum(1 for item in state.get("history", []) if item.get("role") == "student")
        if student_turns >= MAX_STUDENT_TURNS:
            state["is_terminated"] = True
            return "end"

        else:
            return "student"

    if dean_mode == "review_only":
        graph.add_conditional_edges(
            "teacher",
            should_continue,
            {"end": END, "student": "student"}
        )
    else:
        graph.add_edge("teacher", "dean")  # Teacher draft goes to Dean for revision
        graph.add_conditional_edges(
            "dean",
            should_continue,
            {"end": END, "student": "student"}
        )

    return graph.compile()


# Export compiled graphs
dts_graph = build_dts_graph(dean_mode="per_turn")
dts_graph_review_only = build_dts_graph(dean_mode="review_only")
