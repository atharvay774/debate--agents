"""
AGAINST Agent — argues IN OPPOSITION to the debate topic.

State ownership:
    - WRITES: arguments_against, debate_history, current_turn

This node constructs a critical counterargument against the given topic
using the Groq LLM.  It reads the full debate history (which now
includes the FOR agent's latest argument) to mount effective rebuttals.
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
    truncate,
    word_count,
)

logger = logging.getLogger("debate-system")

# ── Prompt cache ────────────────────────────────────────────────────────────
_cached_against_prompt: str | None = None


def _load_prompt() -> str:
    """Load and cache the AGAINST prompt template from disk."""
    global _cached_against_prompt
    if _cached_against_prompt is not None:
        return _cached_against_prompt

    prompt_path = os.path.join(Config.PROMPTS_DIR, "against_prompt.txt")
    try:
        with open(prompt_path, "r", encoding="utf-8") as f:
            _cached_against_prompt = f.read()
    except FileNotFoundError:
        logger.error("Prompt file not found: %s", prompt_path)
        _cached_against_prompt = (
            "You are an expert debater arguing AGAINST the topic: {topic}\n"
            "Round {current_round} of {max_rounds}.\n"
            "Provide a strong counterargument in 120-150 words.\n"
            "Debate history:\n{debate_history}\n\nARGUMENT:"
        )
    return _cached_against_prompt


def _build_prompt(state: DebateState) -> str:
    """Render the AGAINST prompt template with current debate state."""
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
            "You are an expert debater arguing AGAINST "
            "the given resolution. Be skeptical, "
            "contradiction-focused, and critical."
        )
    )

    max_retries = Config.LLM_MAX_RETRIES
    min_words = Config.MIN_ARGUMENT_WORDS

    for attempt in range(1, max_retries + 1):
        try:
            response = llm.invoke([system_msg, HumanMessage(content=prompt)])
            text = response.content

            if not text or not text.strip():
                logger.warning(
                    "AGAINST agent received empty response (attempt %d/%d)",
                    attempt, max_retries,
                )
                continue

            text = text.strip()

            if word_count(text) < min_words:
                logger.warning(
                    "AGAINST agent response too short (%d words, need %d) "
                    "(attempt %d/%d)",
                    word_count(text), min_words, attempt, max_retries,
                )
                continue

            return text

        except Exception as exc:
            logger.error(
                "AGAINST agent LLM call failed (attempt %d/%d): %s",
                attempt, max_retries, exc,
            )
            if attempt == max_retries:
                return "[AGAINST agent was unable to generate a counterargument due to a technical error. Please retry.]"

    return f"[AGAINST agent could not produce a sufficient counterargument after {max_retries} attempts.]"


def build_against_agent(llm: ChatGroq | None = None) -> callable:
    """
    Return the AGAINST agent node function for use in the LangGraph.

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

    def against_agent(state: DebateState) -> dict:
        """Execute the AGAINST agent: generate a counterargument."""
        argument = _invoke_llm(_llm, state)

        # Enforce word limit
        argument = truncate(argument, max_words=150)

        # Append to debate history
        history_entry = f"Round {state['current_round']} | AGAINST: {argument}"
        updated_history = list(state.get("debate_history", []))
        updated_history.append(history_entry)

        updated_arguments = list(state.get("arguments_against", []))
        updated_arguments.append(argument)

        return {
            "arguments_against": updated_arguments,
            "debate_history": updated_history,
            "current_turn": "against_agent",
        }

    return against_agent
