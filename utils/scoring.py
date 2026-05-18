"""
Scoring utilities for evaluating and aggregating debate scores.

Provides helpers for parsing raw LLM evaluator output, computing
aggregate statistics, and detecting malformed score data.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

logger = logging.getLogger("debate-system")


def _extract_json_block(raw_output: str) -> str | None:
    """
    Attempt to extract a JSON object from potentially noisy LLM output.

    Strategies (tried in order):
        1. Direct ``json.loads`` on stripped input.
        2. Regex for `````json ... ````` code fences.
        3. Regex for ````` ... ````` generic code fences.
        4. Greedy outermost ``{ ... }`` brace matching (handles nested
           objects better than the non-greedy regex).
    """
    if not raw_output or not raw_output.strip():
        return None

    stripped = raw_output.strip()

    # Strategy 1: direct parse
    try:
        json.loads(stripped)
        return stripped
    except json.JSONDecodeError:
        pass

    # Strategy 2: ```json ... ``` code fences
    pattern_json = r"```(?:json)?\s*([\s\S]*?)\s*```"
    match = re.search(pattern_json, stripped)
    if match:
        candidate = match.group(1).strip()
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass

    # Strategy 3: outermost brace matching (greedy, handles nesting)
    start = stripped.find("{")
    if start == -1:
        return None
    # Track brace depth to find the matching closing brace
    depth = 0
    end = -1
    for i in range(start, len(stripped)):
        ch = stripped[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end != -1 and end > start:
        candidate = stripped[start : end + 1]
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass

    return None


def parse_evaluator_response(raw_output: str) -> dict[str, Any] | None:
    """
    Attempt to extract a JSON score object from the evaluator's raw
    text output.

    Returns ``None`` if every strategy fails.
    """
    block = _extract_json_block(raw_output)
    if block is None:
        logger.warning("Failed to extract JSON from evaluator output")
        return None

    try:
        data = json.loads(block)
        if isinstance(data, dict):
            return _normalise_scores(data)
    except json.JSONDecodeError:
        logger.warning("Extracted block is not valid JSON")
    return None


def _normalise_scores(data: dict) -> dict[str, Any]:
    """
    Ensure score values are integers between 1 and 10, and round_winner
    is lowercase.  Also guarantees all five criterion keys exist.
    """
    for side in ("for_scores", "against_scores"):
        scores = data.get(side, {})
        if not isinstance(scores, dict):
            scores = {}
        for criterion in ("logic", "evidence", "rebuttal", "clarity", "persuasiveness"):
            val = scores.get(criterion, 5)
            try:
                val = int(val)
            except (TypeError, ValueError):
                val = 5
            scores[criterion] = max(1, min(10, val))
        data[side] = scores

    winner = str(data.get("round_winner", "tie")).strip().lower()
    if winner not in ("for", "against"):
        winner = "tie"
    data["round_winner"] = winner

    return data


def compute_total(scores: dict[str, int]) -> int:
    """Return the sum of all five scoring criteria."""
    return sum(scores.values())


def aggregate_scores(all_scores: list[dict]) -> dict[str, Any]:
    """
    Compute cumulative totals and average-per-round for both sides.

    Returns a dict with keys ``for_total``, ``against_total``,
    ``for_avg``, ``against_avg``, ``for_wins``, ``against_wins``,
    ``rounds``.
    """
    for_total = 0
    against_total = 0
    for_wins = 0
    against_wins = 0
    rounds = len(all_scores)

    for entry in all_scores:
        fs = entry.get("for_scores", {})
        a_s = entry.get("against_scores", {})
        for_total += compute_total(fs) if isinstance(fs, dict) else 0
        against_total += compute_total(a_s) if isinstance(a_s, dict) else 0
        rw = entry.get("round_winner", "tie")
        if rw == "for":
            for_wins += 1
        elif rw == "against":
            against_wins += 1

    return {
        "for_total": for_total,
        "against_total": against_total,
        "for_avg": round(for_total / rounds, 1) if rounds else 0,
        "against_avg": round(against_total / rounds, 1) if rounds else 0,
        "for_wins": for_wins,
        "against_wins": against_wins,
        "rounds": rounds,
    }


def parse_judge_response(raw_output: str) -> dict[str, Any] | None:
    """
    Extract the judge's verdict JSON from raw LLM output.

    Returns ``None`` on failure.
    """
    block = _extract_json_block(raw_output)
    if block is None:
        logger.warning("Failed to extract JSON from judge output")
        return None

    try:
        data = json.loads(block)
        if isinstance(data, dict) and "winner" in data:
            return data
    except json.JSONDecodeError:
        logger.warning("Judge output is not valid JSON")
    return None
