"""
Configuration module for the Multi-Agent Debate System.

Loads all environment variables from the .env file using python-dotenv.
Exposes a centralized Config object that all other modules import from.

NEVER hardcode secrets or model parameters anywhere else in the project.
"""

from __future__ import annotations

import logging
import os
from dotenv import load_dotenv

load_dotenv()

# ── Application-wide logger ─────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("debate-system")


class Config:
    """Centralized configuration loaded from environment variables."""

    # ── Groq API ──────────────────────────────────────────────────────
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")

    # ── Model settings ────────────────────────────────────────────────
    MODEL_NAME: str = os.getenv("MODEL_NAME", "llama-3.3-70b-versatile")
    TEMPERATURE: float = float(os.getenv("TEMPERATURE", "0.7"))

    # ── Debate settings ───────────────────────────────────────────────
    MAX_ROUNDS: int = int(os.getenv("MAX_ROUNDS", "3"))

    # ── Retry / resilience ────────────────────────────────────────────
    LLM_MAX_RETRIES: int = int(os.getenv("LLM_MAX_RETRIES", "2"))
    MIN_ARGUMENT_WORDS: int = int(os.getenv("MIN_ARGUMENT_WORDS", "40"))

    # ── Paths ─────────────────────────────────────────────────────────
    BASE_DIR: str = os.path.dirname(os.path.abspath(__file__))
    PROMPTS_DIR: str = os.path.join(BASE_DIR, "prompts")
    OUTPUTS_DIR: str = os.path.join(BASE_DIR, "outputs", "debates")

    @classmethod
    def validate(cls) -> list[str]:
        """Return a list of validation errors. Empty means everything is OK."""
        errors: list[str] = []
        if not cls.GROQ_API_KEY:
            errors.append(
                "GROQ_API_KEY is not set. "
                "Please add it to your .env file."
            )
        if cls.MAX_ROUNDS < 1:
            errors.append("MAX_ROUNDS must be at least 1.")
        if not (0.0 <= cls.TEMPERATURE <= 2.0):
            errors.append("TEMPERATURE must be between 0.0 and 2.0.")
        if cls.LLM_MAX_RETRIES < 0:
            errors.append("LLM_MAX_RETRIES must be non-negative.")
        return errors
