"""Agents package for the Multi-Agent Debate System."""

from agents.for_agent import build_for_agent
from agents.against_agent import build_against_agent
from agents.evaluator_agent import build_evaluator_agent
from agents.judge_agent import build_judge_agent

__all__ = [
    "build_for_agent",
    "build_against_agent",
    "build_evaluator_agent",
    "build_judge_agent",
]
