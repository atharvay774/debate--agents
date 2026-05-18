"""
FOR Agent — argues IN SUPPORT of the debate topic.

State ownership:
    - WRITES: arguments_for, debate_history, current_turn

This node constructs a persuasive argument for the given topic using
the Groq LLM.  It reads the full debate history to enable rebuttal
of the opponent's latest points in subsequent rounds.
"""

from __future__ import annotations

import logging
import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from config import Config
from state import DebateState
from utils.formatter import (
    format_argument_for_prompt,
    sanitize_error,
    truncate,
    word_count,
)

logger = logging.getLogger("debate-system")

# ── Prompt cache ────────────────────────────────────────────────────────────
_cached_for_prompt: str | None = None


def _load_prompt() -> str:
    """Load and cache the FOR prompt template from disk."""
    global _cached_for_prompt
    if _cached_for_prompt is not None:
        return _cached_for_prompt

    prompt_path = os.path.join(Config.PROMPTS_DIR, "for_prompt.txt")
    try:
        with open(prompt_path, "r", encoding="utf-8") as f:
            _cached_for_prompt = f.read()
    except FileNotFoundError:
        logger.error("Prompt file not found: %s", prompt_path)
        _cached_for_prompt = (
            "You are an expert debater arguing FOR the topic: {topic}\n"
            "Round {current_round} of {max_rounds}.\n"
            "Provide a strong argument in 120-150 words.\n"
            "Debate history:\n{debate_history}\n\nARGUMENT:"
        )
    return _cached_for_prompt


def _build_prompt(state: DebateState) -> str:
    """Render the FOR prompt template with current debate state."""
    template = _load_prompt()
    replacements = format_argument_for_prompt(
        topic=state["topic"],
        debate_style=state.get("debate_style", "formal"),
        current_round=state["current_round"],
        max_rounds=state["max_rounds"],
        debate_history=state.get("debate_history", []),
    )
    return template.format(**replacements)


def _invoke_llm(llm: ChatGroq, state: DebateState) -> str:
    """
    Call the LLM with retry on empty/None/short responses.

    Returns the argument text, or a placeholder on persistent failure.
    """
    prompt = _build_prompt(state)
    system_msg = SystemMessage(
        content=(
            "You are an expert debater arguing FOR the "
            "given resolution. Be concise, analytical, "
            "and evidence-driven."
        )
    )

    max_retries = Config.LLM_MAX_RETRIES
    min_words = Config.MIN_ARGUMENT_WORDS

    for attempt in range(1, max_retries + 1):
        try:
            response = llm.invoke([system_msg, HumanMessage(content=prompt)])
            text = response.content

            # Guard: content may be None
            if not text or not text.strip():
                logger.warning(
                    "FOR agent received empty response (attempt %d/%d)",
                    attempt, max_retries,
                )
                continue

            text = text.strip()

            # Guard: response too short to be useful
            if word_count(text) < min_words:
                logger.warning(
                    "FOR agent response too short (%d words, need %d) "
                    "(attempt %d/%d)",
                    word_count(text), min_words, attempt, max_retries,
                )
                continue

            return text

        except Exception as exc:
            logger.error(
                "FOR agent LLM call failed (attempt %d/%d): %s",
                attempt, max_retries, exc,
            )
            if attempt == max_retries:
                return f"[FOR agent was unable to generate an argument due to a technical error. Please retry.]"

    return f"[FOR agent could not produce a sufficient argument after {max_retries} attempts.]"


def build_for_agent(llm: ChatGroq | None = None) -> callable:
    """
    Return the FOR agent node function for use in the LangGraph.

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
        temperature=Config.TEMPERATURE,
    )

    def for_agent(state: DebateState) -> dict:
        """Execute the FOR agent: generate an argument for the topic."""
        argument = _invoke_llm(_llm, state)

        # Enforce word limit
        argument = truncate(argument, max_words=150)

        # Append to debate history
        history_entry = f"Round {state['current_round']} | FOR: {argument}"
        updated_history = list(state.get("debate_history", []))
        updated_history.append(history_entry)

        updated_arguments = list(state.get("arguments_for", []))
        updated_arguments.append(argument)

        return {
            "arguments_for": updated_arguments,
            "debate_history": updated_history,
            "current_turn": "for_agent",
        }

    return for_agent
