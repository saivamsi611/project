"""Page 6: About Project (`ui/pages/about.py`)."""

import streamlit as st
from ui.components import render_architecture_flow, render_page_header


def render(metadata: dict) -> None:
    render_page_header(
        "Ensemble Effort Estimation for Novice Agile Teams Using Machine Learning",
        "B.Tech Final-Year Capstone Project · Inspired by Alsaadi & Saeedi (2024), Information and Software Technology, Vol. 170.",
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("**Project Introduction**")
            st.write(
                "Agile teams deliver software incrementally across sprints, where each sprint contains user stories "
                "estimated in relative **Story Points** (`1, 2, 3, 5, 8, 13, 21`). AgileEffort AI turns historical "
                "user-story records into a practical, data-driven sprint estimation workspace."
            )
        with st.container(border=True):
            st.markdown("**Problem Statement**")
            st.write(
                "Novice Agile teams lack past sprint benchmarks and experience. Purely subjective guessing causes "
                "overestimation (wasted capacity) or underestimation (missed deadlines and low quality)."
            )

    with c2:
        with st.container(border=True):
            st.markdown("**Key Objectives**")
            st.markdown(
                "- Replicate and enhance Alsaadi & Saeedi (2024) using the real Mendeley dataset.\n"
                "- Prevent data leakage via in-fold Mutual Information selection (`K = 5`), imputation, scaling, and encoding.\n"
                "- Combine **Extra Trees**, **KNN**, and **MLP** into an equal-weight & weighted Voting Regressor.\n"
                "- Deliver a real-life SQLite-backed SaaS web app with history, actual-effort feedback, and analytics."
            )

    st.write("")
    e1, e2 = st.columns(2)
    with e1:
        with st.container(border=True):
            st.markdown("**Existing System Limitations**")
            st.markdown(
                "- Subjective discussion / Planning Poker biases novice teams.\n"
                "- Single ML models carry individual algorithm blind spots.\n"
                "- No persistent prediction tracking or actual-effort feedback loop."
            )
    with e2:
        with st.container(border=True):
            st.markdown("**Proposed System Advantages**")
            st.markdown(
                "- Combines 3 diverse algorithms with lowest fold-to-fold error variance.\n"
                "- Transparent uncertainty ranges, feature importances & similar past stories.\n"
                "- SQLite history, CSV/HTML/Markdown exports, and Light/Dark SaaS UI."
            )

    st.write("")
    st.markdown("**System Architecture & Five-Phase Flow**")
    render_architecture_flow()

    with st.container(border=True):
        st.markdown("**Technology Stack & Academic Reference**")
        st.markdown(
            f"`Python 3.11+` · `Streamlit` · `Scikit-learn {metadata.get('sklearn_version', '1.6.1')}` · "
            "`Pandas` · `NumPy` · `Plotly` · `Matplotlib` · `Joblib` · `SQLite`"
        )
        st.caption(
            "**Paper:** B. Alsaadi & K. Saeedi (2024), *Ensemble Effort Estimation for Novice Agile Teams*, "
            "*Information and Software Technology*, Vol. 170, 107447. DOI: `10.1016/j.infsof.2024.107447`  \n"
            "**Dataset:** *User_stories_dataset (Effort estimation)*, Mendeley Data V1. DOI: `10.17632/v42jh4nfzh.1`"
        )
