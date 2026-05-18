"""
LangGraph workflow for the Multi-Agent Debate System.

Implements the full debate graph:

    initialize_debate
        ↓
    for_agent
        ↓
    against_agent
        ↓
    evaluator_agent
        ↓
    loop_controller
       ├── "continue" → for_agent  (next round)
       └── "judge"    → judge_agent
                           ↓
                          END

Key LangGraph features used:
    - StateGraph with TypedDict state schema
    - Conditional edges via ``add_conditional_edges``
    - Cyclic execution (loop_controller → for_agent cycle)
    - Node-based modular orchestration
"""

from __future__ import annotations

from typing import Literal

from langgraph.graph import END, StateGraph

from agents.against_agent import build_against_agent
from agents.evaluator_agent import build_evaluator_agent
from agents.for_agent import build_for_agent
from agents.judge_agent import build_judge_agent
from config import Config
from state import DebateState, create_initial_state


# ── Constants ────────────────────────────────────────────────────────────────

# Safety net: abort the graph if rounds exceed this hard limit.
# This guards against any future logic errors causing unbounded loops.
_HARD_MAX_ROUNDS: int = 20


# ── Helper nodes ────────────────────────────────────────────────────────────


def initialize_debate(state: DebateState) -> dict:
    """
    Entry node that sets the debate in motion.

    The actual initial state is constructed by ``create_initial_state()``
    before the graph is compiled.  This node provides a clean entry
    point that could later be extended (topic validation, etc.).
    """
    return {
        "current_turn": "initialized",
    }


def loop_controller(state: DebateState) -> dict:
    """
    Decision node that determines whether to continue debating
    or proceed to the final judgement.

    When continuing, increments ``current_round`` so the next FOR
    agent sees the updated round number.  Sets ``current_turn`` to
    an explicit signal that the conditional edge function reads.
    """
    current = state.get("current_round", 1)
    maximum = state.get("max_rounds", 3)

    # Hard safety guard — should never trigger in normal operation.
    if current >= _HARD_MAX_ROUNDS:
        return {"current_turn": "loop_judge"}

    if current < maximum:
        return {
            "current_round": current + 1,
            "current_turn": "loop_continue",
        }
    return {
        "current_turn": "loop_judge",
    }


def should_continue(state: DebateState) -> Literal["continue", "judge"]:
    """
    Conditional edge function that reads the explicit signal set by
    ``loop_controller`` and routes accordingly.

    Routes based on ``current_turn`` rather than re-deriving the
    condition from round arithmetic.  This avoids the off-by-one
    error that occurs when ``loop_controller`` chooses not to
    increment ``current_round`` on the final round.
    """
    turn = state.get("current_turn", "")
    if turn == "loop_continue":
        return "continue"
    return "judge"


# ── Graph builder ───────────────────────────────────────────────────────────


def build_debate_graph(llm=None):
    """
    Construct and compile the full LangGraph debate workflow.

    Parameters
    ----------
    llm :
        An optional ``ChatGroq`` instance shared across all agents.
        If ``None`` each agent creates its own from ``Config``.

    Returns
    -------
    CompiledGraph
        A compiled LangGraph ready for ``invoke()``.
    """
    # Instantiate the four agent node functions
    for_agent_fn = build_for_agent(llm)
    against_agent_fn = build_against_agent(llm)
    evaluator_agent_fn = build_evaluator_agent(llm)
    judge_agent_fn = build_judge_agent(llm)

    # ── Build the graph ───────────────────────────────────────────────
    graph = StateGraph(DebateState)

    # Add all nodes
    graph.add_node("initialize_debate", initialize_debate)
    graph.add_node("for_agent", for_agent_fn)
    graph.add_node("against_agent", against_agent_fn)
    graph.add_node("evaluator_agent", evaluator_agent_fn)
    graph.add_node("loop_controller", loop_controller)
    graph.add_node("judge_agent", judge_agent_fn)

    # ── Define edges ──────────────────────────────────────────────────

    # Entry point
    graph.set_entry_point("initialize_debate")

    # Linear chain: initialize → FOR → AGAINST → evaluator → loop
    graph.add_edge("initialize_debate", "for_agent")
    graph.add_edge("for_agent", "against_agent")
    graph.add_edge("against_agent", "evaluator_agent")
    graph.add_edge("evaluator_agent", "loop_controller")

    # Conditional edge: loop_controller branches
    graph.add_conditional_edges(
        "loop_controller",
        should_continue,
        {
            "continue": "for_agent",  # cycle back for next round
            "judge": "judge_agent",   # proceed to final verdict
        },
    )

    # Terminal edge
    graph.add_edge("judge_agent", END)

    # ── Compile ───────────────────────────────────────────────────────
    return graph.compile()


def run_debate(
    topic: str,
    max_rounds: int = 3,
    debate_style: str = "formal",
) -> DebateState:
    """
    High-level entry point: build the graph, create initial state,
    invoke the workflow, and return the final state.

    This is the main function called by the Streamlit UI.
    """
    # Validate configuration early
    errors = Config.validate()
    if errors:
        raise RuntimeError(
            f"Configuration errors: {'; '.join(errors)}"
        )

    # Clamp rounds to config maximum
    effective_rounds = min(max_rounds, Config.MAX_ROUNDS)
    effective_rounds = max(effective_rounds, 1)

    initial_state = create_initial_state(
        topic=topic,
        max_rounds=effective_rounds,
        debate_style=debate_style,
    )

    compiled_graph = build_debate_graph()
    final_state = compiled_graph.invoke(initial_state)

    return final_state
