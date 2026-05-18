"""
Transcript export utilities for the Multi-Agent Debate System.

Generates a complete Markdown debate transcript and saves it to
``outputs/debates/`` with a timestamped filename.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

from utils.scoring import aggregate_scores


def _ensure_output_dir(output_dir: str) -> None:
    """Create the output directory if it does not already exist."""
    os.makedirs(output_dir, exist_ok=True)


def _slugify(text: str, max_length: int = 60) -> str:
    """
    Convert *text* to a filesystem-safe slug suitable for filenames.
    Limits length and replaces spaces / special characters.
    """
    slug = "".join(c if c.isalnum() or c == " " else "-" for c in text)
    slug = slug.strip().replace(" ", "-")
    return slug[:max_length].rstrip("-")


def _build_summary_markdown(evaluator_scores: list[dict]) -> str:
    """Build a proper Markdown table for the score summary section."""
    if not evaluator_scores:
        return "No scores available."

    agg = aggregate_scores(evaluator_scores)
    lines: list[str] = []

    lines.append(f"| Round | FOR Total | AGAINST Total | Round Winner |")
    lines.append(f"|-------|-----------|---------------|--------------|")

    for idx, entry in enumerate(evaluator_scores, start=1):
        fs = entry.get("for_scores", {})
        a_s = entry.get("against_scores", {})
        f_total = sum(fs.values()) if isinstance(fs, dict) else 0
        a_total = sum(a_s.values()) if isinstance(a_s, dict) else 0
        rw = entry.get("round_winner", "tie").upper()
        lines.append(f"| {idx}     | {f_total}/50      | {a_total}/50           | {rw:12} |")

    lines.append(f"| **Total** | **{agg['for_total']}** | **{agg['against_total']}** | |")
    lines.append(f"| **Avg** | **{agg['for_avg']}** | **{agg['against_avg']}** | |")

    return "\n".join(lines)


def generate_transcript(
    topic: str,
    max_rounds: int,
    arguments_for: list[str],
    arguments_against: list[str],
    evaluator_scores: list[dict],
    debate_history: list[str],
    winner: str,
    final_verdict: str,
    output_dir: str,
) -> str:
    """
    Build the full Markdown transcript string for the completed debate
    and save it to disk.

    Returns the absolute path of the saved transcript file.
    """
    _ensure_output_dir(output_dir)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    slug = _slugify(topic)
    filename = f"debate-{slug}-{timestamp}.md"
    filepath = os.path.join(output_dir, filename)

    lines: list[str] = []

    # ── Header ────────────────────────────────────────────────────────
    lines.append("# Debate Transcript")
    lines.append("")
    lines.append(f"**Topic:** {topic}")
    lines.append(f"**Rounds:** {max_rounds}")
    lines.append(f"**Date:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    lines.append(f"**Winner:** {winner}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # ── Round-by-round ────────────────────────────────────────────────
    rounds_count = min(len(arguments_for), len(arguments_against))
    for r in range(rounds_count):
        lines.append(f"## Round {r + 1}")
        lines.append("")
        lines.append("### FOR Argument")
        lines.append("")
        lines.append(arguments_for[r] if r < len(arguments_for) else "(unavailable)")
        lines.append("")
        lines.append("### AGAINST Argument")
        lines.append("")
        lines.append(arguments_against[r] if r < len(arguments_against) else "(unavailable)")
        lines.append("")

        if r < len(evaluator_scores):
            scores = evaluator_scores[r]
            fs = scores.get("for_scores", {})
            a_s = scores.get("against_scores", {})
            lines.append("### Evaluator Scores")
            lines.append("")
            lines.append("| Criterion      | FOR | AGAINST |")
            lines.append("|----------------|-----|---------|")
            for criterion in ("logic", "evidence", "rebuttal", "clarity", "persuasiveness"):
                f_val = fs.get(criterion, "-") if isinstance(fs, dict) else "-"
                a_val = a_s.get(criterion, "-") if isinstance(a_s, dict) else "-"
                lines.append(f"| {criterion.capitalize():<14} | {f_val:>3} | {a_val:>7} |")
            lines.append("")

            round_winner = scores.get("round_winner", "tie")
            reasoning = scores.get("reasoning", "")
            lines.append(f"**Round Winner:** {round_winner.upper()}")
            lines.append("")
            if reasoning:
                lines.append(f"*Evaluator Reasoning:* {reasoning}")
                lines.append("")

        lines.append("---")
        lines.append("")

    # ── Final Verdict ─────────────────────────────────────────────────
    lines.append("## Final Verdict")
    lines.append("")
    lines.append(f"**Winner: {winner}**")
    lines.append("")
    lines.append(final_verdict)
    lines.append("")

    # ── Score Summary (proper Markdown table) ─────────────────────────
    lines.append("## Score Summary")
    lines.append("")
    lines.append(_build_summary_markdown(evaluator_scores))
    lines.append("")

    # ── Full History ──────────────────────────────────────────────────
    if debate_history:
        lines.append("## Full Debate History")
        lines.append("")
        for entry in debate_history:
            lines.append(f"- {entry}")
        lines.append("")

    content = "\n".join(lines)

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)

    return filepath
