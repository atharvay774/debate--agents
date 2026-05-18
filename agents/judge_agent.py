"""
Judge Agent — delivers the final verdict after all rounds complete.

State ownership:
    - WRITES: final_verdict, winner

Reviews the entire debate history and all evaluator scores, then
renders a comprehensive final decision identifying the overall winner
and explaining the reasoning behind the judgement.
"""

from __future__ import annotations

import logging
import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from config import Config
from state import DebateState
from utils.formatter import format_debate_history, format_scores_table
from utils.scoring import aggregate_scores, parse_judge_response

logger = logging.getLogger("debate-system")

# ── Prompt cache ────────────────────────────────────────────────────────────
_cached_judge_prompt: str | None = None


def _load_prompt() -> str:
    """Load and cache the judge prompt template from disk."""
    global _cached_judge_prompt
    if _cached_judge_prompt is not None:
        return _cached_judge_prompt

    prompt_path = os.path.join(Config.PROMPTS_DIR, "judge_prompt.txt")
    try:
        with open(prompt_path, "r", encoding="utf-8") as f:
            _cached_judge_prompt = f.read()
    except FileNotFoundError:
        logger.error("Prompt file not found: %s", prompt_path)
        _cached_judge_prompt = (
            "You are the final judge of this debate.\n"
            "Topic: {topic}\n"
            "Rounds debated: {total_rounds}\n\n"
            "Scores:\n{scores_summary}\n\n"
            "History:\n{full_history}\n\n"
            'Return JSON: {{"winner": "FOR or AGAINST", "final_verdict": "reasoning"}}'
        )
    return _cached_judge_prompt


def _build_prompt(state: DebateState) -> str:
    """
    Render the judge prompt template with full debate context.

    Injects all scores, the full debate history, and round count so
    the judge has complete information for a fair verdict.
    """
    template = _load_prompt()

    evaluator_scores = state.get("evaluator_scores", [])
    scores_summary = format_scores_table(evaluator_scores)
    full_history = format_debate_history(state.get("debate_history", []))

    # Append aggregated totals for the judge's convenience
    agg = aggregate_scores(evaluator_scores)
    scores_summary += (
        f"\n--- Overall Totals ---\n"
        f"  FOR total:     {agg['for_total']} ({agg['for_avg']} avg/round)\n"
        f"  AGAINST total: {agg['against_total']} ({agg['against_avg']} avg/round)\n"
        f"  FOR round wins:     {agg['for_wins']}\n"
        f"  AGAINST round wins: {agg['against_wins']}\n"
    )

    return template.format(
        topic=state["topic"],
        total_rounds=state.get("current_round", 1),
        scores_summary=scores_summary,
        full_history=full_history,
    )


def _invoke_llm(llm: ChatGroq, state: DebateState) -> str | None:
    """
    Call the judge LLM with retry on empty responses.

    Returns the raw text output, or None on persistent failure.
    """
    prompt = _build_prompt(state)
    system_msg = SystemMessage(
        content=(
            "You are the final judge of this debate. "
            "Be neutral, academic, and thorough. "
            "Return ONLY valid JSON."
        )
    )
    max_retries = Config.LLM_MAX_RETRIES

    for attempt in range(1, max_retries + 1):
        try:
            response = llm.invoke([system_msg, HumanMessage(content=prompt)])
            text = response.content

            if not text or not text.strip():
                logger.warning(
                    "Judge received empty response (attempt %d/%d)",
                    attempt, max_retries,
                )
                continue

            return text.strip()

        except Exception as exc:
            logger.error(
                "Judge LLM call failed (attempt %d/%d): %s",
                attempt, max_retries, exc,
            )

    return None


def build_judge_agent(llm: ChatGroq | None = None) -> callable:
    """
    Return the judge agent node function for use in the LangGraph.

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
        temperature=0.3,  # lower temperature for deterministic verdict
    )

    def judge_agent(state: DebateState) -> dict:
        """Execute the judge: deliver the final verdict."""
        raw_output = _invoke_llm(_llm, state)

        # Parse structured verdict from LLM output
        verdict_data = None
        if raw_output:
            verdict_data = parse_judge_response(raw_output)

        if verdict_data is None:
            logger.warning("Judge output unparseable — falling back to score-based decision")
            # Fallback: use score aggregation to pick a winner
            agg = aggregate_scores(state.get("evaluator_scores", []))
            if agg["for_total"] >= agg["against_total"]:
                winner = "FOR"
            else:
                winner = "AGAINST"
            verdict_data = {
                "winner": winner,
                "final_verdict": (
                    f"Based on cumulative evaluator scores "
                    f"(FOR: {agg['for_total']}, AGAINST: {agg['against_total']}), "
                    f"{winner} wins. The judge was unable to produce "
                    f"a detailed verdict due to a parsing error."
                ),
                "key_factors": [
                    "Cumulative evaluator score totals",
                    "Fallback decision due to output parsing failure",
                ],
            }

        winner = str(verdict_data.get("winner", "FOR")).strip().upper()
        if winner not in ("FOR", "AGAINST"):
            winner = "FOR"

        final_verdict = str(verdict_data.get("final_verdict", ""))

        return {
            "final_verdict": final_verdict,
            "winner": winner,
            "current_turn": "judge",
        }

    return judge_agent
