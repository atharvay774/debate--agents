"""
Formatter utilities for consistent display across agents and UI.

Provides helpers for rendering debate history, scores, and arguments
in a human-readable format suitable for both prompt injection and
Streamlit display.
"""

from __future__ import annotations


def format_debate_history(history: list[str]) -> str:
    """
    Render the full debate history as a numbered, readable block.

    Each entry in *history* is expected to be a string of the form
    ``"Round N | SIDE: argument text"``.  If the list is empty a
    placeholder is returned instead.
    """
    if not history:
        return "No debate history yet. This is the opening round."
    return "\n".join(f"{i + 1}. {entry}" for i, entry in enumerate(history))


def format_scores_table(scores: list[dict]) -> str:
    """
    Render evaluator scores as a compact text table.

    Each dict in *scores* is expected to have the keys:
    ``for_scores``, ``against_scores``, ``round_winner``, ``reasoning``.
    """
    if not scores:
        return "No scores available yet."

    lines: list[str] = []
    for idx, entry in enumerate(scores, start=1):
        fs = entry.get("for_scores", {})
        a_s = entry.get("against_scores", {})
        f_total = sum(fs.values()) if isinstance(fs, dict) else 0
        a_total = sum(a_s.values()) if isinstance(a_s, dict) else 0
        winner = entry.get("round_winner", "tie")

        lines.append(f"--- Round {idx} ---")
        lines.append(f"  FOR    total: {f_total}/50")
        lines.append(f"  AGAINST total: {a_total}/50")
        lines.append(f"  Round winner: {winner}")
        lines.append("")

    return "\n".join(lines)


def format_argument_for_prompt(
    topic: str,
    debate_style: str,
    current_round: int,
    max_rounds: int,
    debate_history: list[str],
) -> dict[str, str]:
    """
    Build the replacement map used to fill in prompt templates.

    Returns a dict whose keys match the ``{placeholder}`` tokens in
    the ``.txt`` prompt files.
    """
    return {
        "topic": topic,
        "debate_style": debate_style,
        "current_round": str(current_round),
        "max_rounds": str(max_rounds),
        "debate_history": format_debate_history(debate_history),
    }


def truncate(text: str, max_words: int = 150) -> str:
    """Truncate *text* to approximately *max_words* words."""
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words])


def word_count(text: str) -> int:
    """Return the number of whitespace-separated tokens in *text*."""
    return len(text.split())


def sanitize_error(exc: Exception) -> str:
    """
    Return a safe, user-visible error description that does NOT
    expose internal details such as API keys, URLs, or stack traces.
    """
    msg = str(exc)
    # Mask common sensitive substrings that may appear in exceptions
    sensitive_patterns = ("gsk_", "api_key", "authorization", "bearer")
    for pattern in sensitive_patterns:
        if pattern.lower() in msg.lower():
            return "[API error — check your GROQ_API_KEY and network connection]"
    # Truncate very long messages (stack traces)
    if len(msg) > 120:
        return f"[LLM call failed: {msg[:100]}...]"
    return f"[LLM call failed: {msg}]"
