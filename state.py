"""
Debate state schema for the Multi-Agent Debate System.

Defines the shared TypedDict that every node in the LangGraph workflow
reads from and writes to.  Each node may ONLY modify its own fields —
see STATE MUTATION RULES in the project spec for ownership mapping.

IMPORTANT: All agent implementations MUST use ``state.get("field", default)``
rather than ``state["field"]`` for non-guaranteed fields, since the TypedDict
is declared with ``total=False`` to support LangGraph's partial-update model.
Fields that are always present (set by ``create_initial_state``) may use
direct indexing safely.
"""

from __future__ import annotations

from typing import TypedDict


class DebateState(TypedDict, total=False):
    """
    Shared state for the entire debate graph.

    Field ownership (which node may WRITE):
        topic              → initialize_debate (via create_initial_state)
        current_round      → loop_controller
        max_rounds         → initialize_debate (via create_initial_state)
        debate_style       → initialize_debate (via create_initial_state)
        arguments_for      → for_agent
        arguments_against  → against_agent
        evaluator_scores   → evaluator_agent
        debate_history     → for_agent, against_agent
        current_turn       → for_agent, against_agent, evaluator_agent, judge_agent, loop_controller
        final_verdict      → judge_agent
        winner             → judge_agent
        transcript_path    → transcript utility (post-graph)
    """

    # ── Debate metadata ───────────────────────────────────────────────
    topic: str
    debate_style: str
    max_rounds: int
    current_round: int

    # ── Accumulated arguments ─────────────────────────────────────────
    arguments_for: list[str]
    arguments_against: list[str]

    # ── Evaluation ────────────────────────────────────────────────────
    evaluator_scores: list[dict]

    # ── History (append-only log of every action) ─────────────────────
    debate_history: list[str]

    # ── Turn tracking ─────────────────────────────────────────────────
    current_turn: str

    # ── Final judgement ───────────────────────────────────────────────
    final_verdict: str
    winner: str

    # ── Output path ───────────────────────────────────────────────────
    transcript_path: str


def create_initial_state(
    topic: str,
    max_rounds: int = 3,
    debate_style: str = "formal",
) -> DebateState:
    """
    Return a fresh DebateState with all fields initialised.

    Every key is populated so that downstream nodes can safely use
    direct indexing (``state["topic"]``) for these core fields.
    """
    return DebateState(
        topic=topic,
        debate_style=debate_style,
        max_rounds=max_rounds,
        current_round=1,
        arguments_for=[],
        arguments_against=[],
        evaluator_scores=[],
        debate_history=[],
        current_turn="initialize",
        final_verdict="",
        winner="",
        transcript_path="",
    )
