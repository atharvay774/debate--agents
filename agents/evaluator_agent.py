"""
Evaluator Agent — scores both sides after each debate round.

State ownership:
    - WRITES: evaluator_scores, current_turn

Produces a structured JSON scorecard across five criteria (logic,
evidence, rebuttal, clarity, persuasiveness) for each side and
identifies the round winner.
"""

from __future__ import annotations

import logging
import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from config import Config
from state import DebateState
from utils.scoring import parse_evaluator_response

logger = logging.getLogger("debate-system")

# ── Prompt cache ────────────────────────────────────────────────────────────
_cached_evaluator_prompt: str | None = None


def _load_prompt() -> str:
    """Load and cache the evaluator prompt template from disk."""
    global _cached_evaluator_prompt
    if _cached_evaluator_prompt is not None:
        return _cached_evaluator_prompt

    prompt_path = os.path.join(Config.PROMPTS_DIR, "evaluator_prompt.txt")
    try:
        with open(prompt_path, "r", encoding="utf-8") as f:
            _cached_evaluator_prompt = f.read()
    except FileNotFoundError:
        logger.error("Prompt file not found: %s", prompt_path)
        _cached_evaluator_prompt = (
            "Score the following debate round.\n"
            "Topic: {topic}\n"
            "FOR argument:\n{argument_for}\n\n"
            "AGAINST argument:\n{argument_against}\n\n"
            "Return JSON with for_scores, against_scores (logic, evidence, "
            "rebuttal, clarity, persuasiveness on 1-10), round_winner, reasoning."
        )
    return _cached_evaluator_prompt


def _build_prompt(state: DebateState) -> str:
    """
    Render the evaluator prompt template.

    Injects the current round's FOR and AGAINST arguments (the last
    entries in their respective lists) and round metadata.
    """
    template = _load_prompt()

    current_idx = state["current_round"] - 1
    arguments_for = state.get("arguments_for", [])
    arguments_against = state.get("arguments_against", [])

    argument_for = (
        arguments_for[current_idx]
        if current_idx < len(arguments_for)
        else "No FOR argument available for this round."
    )
    argument_against = (
        arguments_against[current_idx]
        if current_idx < len(arguments_against)
        else "No AGAINST argument available for this round."
    )

    return template.format(
        topic=state["topic"],
        current_round=state["current_round"],
        max_rounds=state["max_rounds"],
        argument_for=argument_for,
        argument_against=argument_against,
    )


def _default_scores() -> dict:
    """Return safe default scores when parsing fails."""
    return {
        "for_scores": {
            "logic": 5,
            "evidence": 5,
            "rebuttal": 5,
            "clarity": 5,
            "persuasiveness": 5,
        },
        "against_scores": {
            "logic": 5,
            "evidence": 5,
            "rebuttal": 5,
            "clarity": 5,
            "persuasiveness": 5,
        },
        "round_winner": "tie",
        "reasoning": "Unable to parse evaluator response. Default scores assigned.",
    }


def _invoke_llm(llm: ChatGroq, state: DebateState) -> str | None:
    """
    Call the evaluator LLM with retry on empty responses.

    Returns the raw text output, or None on persistent failure.
    """
    prompt = _build_prompt(state)
    system_msg = SystemMessage(
        content=(
            "You are an impartial debate evaluator. "
            "Score both sides fairly and return ONLY "
            "valid JSON."
        )
    )
    max_retries = Config.LLM_MAX_RETRIES

    for attempt in range(1, max_retries + 1):
        try:
            response = llm.invoke([system_msg, HumanMessage(content=prompt)])
            text = response.content

            if not text or not text.strip():
                logger.warning(
                    "Evaluator received empty response (attempt %d/%d)",
                    attempt, max_retries,
                )
                continue

            return text.strip()

        except Exception as exc:
            logger.error(
                "Evaluator LLM call failed (attempt %d/%d): %s",
                attempt, max_retries, exc,
            )

    return None


def build_evaluator_agent(llm: ChatGroq | None = None) -> callable:
    """
    Return the evaluator agent node function for use in the LangGraph.

    Parameters
    ----------
    llm :
        A pre-configured ``ChatGroq`` instance.  If ``None`` a new one
        is created from the global ``Config``.

    Returns
    -------
    callable
        A function ``(DebateState) -> dict`` suitable for LangGraph.
    """

    _llm = llm or ChatGroq(
        api_key=Config.GROQ_API_KEY,
        model_name=Config.MODEL_NAME,
        temperature=0.3,  # lower temperature for deterministic scores
    )

    def evaluator_agent(state: DebateState) -> dict:
        """Execute the evaluator: score both sides for the current round."""
        raw_output = _invoke_llm(_llm, state)

        # Parse structured scores from LLM output
        scores = None
        if raw_output:
            scores = parse_evaluator_response(raw_output)

        if scores is None:
            logger.warning("Using default evaluator scores for round %d", state["current_round"])
            scores = _default_scores()

        updated_scores = list(state.get("evaluator_scores", []))
        updated_scores.append(scores)

        return {
            "evaluator_scores": updated_scores,
            "current_turn": "evaluator",
        }

    return evaluator_agent
