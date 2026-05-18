"""
Streamlit UI for the Multi-Agent Debate System.

Provides a clean sidebar for debate configuration and a main area
that displays round-by-round arguments, evaluator scores, the final
verdict, and a transcript download button.
"""

from __future__ import annotations

import os
import sys

import streamlit as st

# Ensure the project root is on sys.path so sibling modules resolve
# when Streamlit executes this file directly.
_project_root = os.path.dirname(os.path.abspath(__file__))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from config import Config
from graph import run_debate
from utils.scoring import aggregate_scores
from utils.transcript import generate_transcript


# ── Page configuration ──────────────────────────────────────────────────────

st.set_page_config(
    page_title="Multi-Agent Debate System",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Custom CSS ──────────────────────────────────────────────────────────────

st.markdown(
    """
    <style>
        .argument-box {
            padding: 1rem 1.25rem;
            border-radius: 0.5rem;
            margin-bottom: 1rem;
            line-height: 1.6;
        }
        .for-box {
            background-color: #e8f5e9;
            border-left: 4px solid #2e7d32;
        }
        .against-box {
            background-color: #ffebee;
            border-left: 4px solid #c62828;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Helper renderers ────────────────────────────────────────────────────────


def _render_argument(text: str, side: str) -> None:
    """Display a single argument in a styled box."""
    css_class = "for-box" if side == "FOR" else "against-box"
    st.markdown(
        f'<div class="argument-box {css_class}">{text}</div>',
        unsafe_allow_html=True,
    )


def _render_round_scores(entry: dict, round_num: int) -> None:
    """Display a single round's evaluator scores."""
    fs = entry.get("for_scores", {})
    a_s = entry.get("against_scores", {})

    cols = st.columns([1, 1, 1])
    with cols[0]:
        st.metric("Round", round_num)
    with cols[1]:
        f_total = sum(fs.values()) if isinstance(fs, dict) else 0
        st.metric("FOR Score", f"{f_total}/50")
    with cols[2]:
        a_total = sum(a_s.values()) if isinstance(a_s, dict) else 0
        st.metric("AGAINST Score", f"{a_total}/50")

    # Detailed breakdown table
    criteria = ("logic", "evidence", "rebuttal", "clarity", "persuasiveness")
    rows = []
    for c in criteria:
        f_val = fs.get(c, "-") if isinstance(fs, dict) else "-"
        a_val = a_s.get(c, "-") if isinstance(a_s, dict) else "-"
        rows.append({
            "Criterion": c.capitalize(),
            "FOR": f_val,
            "AGAINST": a_val,
        })
    st.table(rows)

    round_winner = entry.get("round_winner", "tie")
    reasoning = entry.get("reasoning", "")
    st.success(f"**Round {round_num} Winner:** {round_winner.upper()}")
    if reasoning:
        st.caption(f"*{reasoning}*")


def _render_final_verdict(winner: str, verdict: str) -> None:
    """Display the judge's final verdict."""
    emoji = "🏆" if winner else "⚖️"
    st.header(f"{emoji} Final Verdict")
    st.subheader(f"Winner: **{winner}**")
    st.write(verdict)


# ── Sidebar ─────────────────────────────────────────────────────────────────


def _render_sidebar() -> dict:
    """Render the configuration sidebar and return user inputs."""
    with st.sidebar:
        st.title("⚖️ Debate Arena")
        st.caption("Configure your debate and let AI agents argue.")

        st.text_input(
            label="Debate Topic / Resolution",
            placeholder="e.g. AI will replace most software engineers by 2035",
            key="topic_input",
        )

        st.selectbox(
            label="Debate Style",
            options=["formal", "academic", "casual", "lincoln-douglas"],
            index=0,
            key="style_input",
        )

        st.slider(
            label="Number of Rounds",
            min_value=1,
            max_value=Config.MAX_ROUNDS,
            value=min(3, Config.MAX_ROUNDS),
            step=1,
            key="rounds_input",
        )

        st.divider()

        start = st.button(
            "🎙️ Start Debate",
            type="primary",
            use_container_width=True,
        )

        st.divider()
        st.caption(
            "Powered by LangGraph + Groq\n"
            "Multi-Agent Debate System v1.0"
        )

    return {
        "topic": st.session_state.get("topic_input", "").strip(),
        "style": st.session_state.get("style_input", "formal"),
        "rounds": st.session_state.get("rounds_input", 3),
        "start": start,
    }


# ── Main ────────────────────────────────────────────────────────────────────


def main() -> None:
    """Entry point for the Streamlit application."""
    inputs = _render_sidebar()

    if not inputs["start"]:
        st.info("Enter a debate topic in the sidebar and click **Start Debate**.")
        return

    topic = inputs["topic"]
    if not topic:
        st.warning("Please enter a debate topic to begin.")
        return

    # Validate configuration
    config_errors = Config.validate()
    if config_errors:
        for err in config_errors:
            st.error(err)
        return

    rounds = inputs["rounds"]
    style = inputs["style"]

    # ── Execute debate ────────────────────────────────────────────────
    with st.spinner("Debate in progress — agents are arguing..."):
        try:
            final_state = run_debate(
                topic=topic,
                max_rounds=rounds,
                debate_style=style,
            )
        except RuntimeError as exc:
            st.error(f"Configuration error: {exc}")
            return
        except Exception as exc:
            st.error(f"Debate execution failed: {exc}")
            return

    # ── Display results ───────────────────────────────────────────────
    st.title(f"📊 Debate Results: *{topic}*")

    # Round-by-round display
    arguments_for = final_state.get("arguments_for", [])
    arguments_against = final_state.get("arguments_against", [])
    evaluator_scores = final_state.get("evaluator_scores", [])

    total_rounds = min(len(arguments_for), len(arguments_against))

    for r in range(total_rounds):
        st.header(f"Round {r + 1}")
        col_for, col_against = st.columns(2)

        with col_for:
            st.subheader("🟢 FOR")
            if r < len(arguments_for):
                _render_argument(arguments_for[r], "FOR")

        with col_against:
            st.subheader("🔴 AGAINST")
            if r < len(arguments_against):
                _render_argument(arguments_against[r], "AGAINST")

        # Evaluator scores for this round
        if r < len(evaluator_scores):
            with st.expander("Show Evaluator Scores", expanded=False):
                _render_round_scores(evaluator_scores[r], r + 1)

        st.divider()

    # ── Aggregate scores overview ─────────────────────────────────────
    if evaluator_scores:
        st.header("📈 Score Overview")
        agg = aggregate_scores(evaluator_scores)
        col1, col2, col3 = st.columns(3)
        col1.metric("FOR Total", f"{agg['for_total']}/{agg['rounds'] * 50}")
        col2.metric("AGAINST Total", f"{agg['against_total']}/{agg['rounds'] * 50}")
        col3.metric("FOR Round Wins", f"{agg['for_wins']} / {agg['rounds']}")
        col4, col5, col6 = st.columns(3)
        col4.metric("FOR Avg/Round", agg["for_avg"])
        col5.metric("AGAINST Avg/Round", agg["against_avg"])
        col6.metric("AGAINST Round Wins", f"{agg['against_wins']} / {agg['rounds']}")
        st.divider()

    # ── Final verdict ─────────────────────────────────────────────────
    winner = final_state.get("winner", "N/A")
    verdict = final_state.get("final_verdict", "No verdict produced.")

    _render_final_verdict(winner, verdict)

    # ── Transcript export ─────────────────────────────────────────────
    st.divider()
    try:
        transcript_path = generate_transcript(
            topic=topic,
            max_rounds=total_rounds,
            arguments_for=arguments_for,
            arguments_against=arguments_against,
            evaluator_scores=evaluator_scores,
            debate_history=final_state.get("debate_history", []),
            winner=winner,
            final_verdict=verdict,
            output_dir=Config.OUTPUTS_DIR,
        )
        st.success(f"Transcript saved to: `{transcript_path}`")

        # Offer download
        if os.path.exists(transcript_path):
            with open(transcript_path, "r", encoding="utf-8") as f:
                transcript_content = f.read()
            st.download_button(
                label="📄 Download Transcript (Markdown)",
                data=transcript_content,
                file_name=os.path.basename(transcript_path),
                mime="text/markdown",
                use_container_width=True,
            )
    except Exception as exc:
        st.error(f"Transcript export failed: {exc}")


if __name__ == "__main__":
    main()
