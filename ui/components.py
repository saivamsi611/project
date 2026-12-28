"""
Reusable Minimal Streamlit UI Helpers
Uses native Streamlit widgets (`st.container`, `st.metric`, `st.caption`) for clean readability.
"""

import plotly.graph_objects as go
import streamlit as st

NAVY = "#0A1F44"
GOLD = "#C9A227"

MODEL_COLORS = {
    "Extra Trees": "#0E7490",
    "KNN": "#2563EB",
    "MLP": "#B45309",
    "Voting Ensemble": GOLD,
}

PLOTLY_CONFIG = {"displayModeBar": False}


def render_page_header(title: str, subtitle: str) -> None:
    """Clean native title, subtle gold accent bar, and subtitle."""
    st.title(title)
    st.markdown('<div class="accent-line"></div>', unsafe_allow_html=True)
    st.caption(subtitle)


def render_five_phase_workflow() -> None:
    """Native 5-column bordered card strip for the project methodology."""
    phases = [
        ("1. Data Collection", "136 valid Mendeley user stories, 12 effort drivers."),
        ("2. Preprocessing", "Clean text/ranges, drop 2 duplicates, scale & encode in folds."),
        ("3. Feature Selection", "Mutual Information inside CV selects top K = 5 drivers."),
        ("4. Effort Estimation", "Extra Trees, KNN & MLP averaged via Voting Regressor."),
        ("5. Evaluation", "Leak-free 10-fold CV scored with MAE, MSE & RMSE."),
    ]
    cols = st.columns(5)
    for col, (title, desc) in zip(cols, phases):
        with col:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.caption(desc)


def style_plotly(fig: go.Figure, height: int = 370) -> go.Figure:
    """Minimal, crisp Plotly styling matching Navy & Gold."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,1)",
        margin=dict(l=16, r=16, t=48, b=20),
        title_font=dict(size=14, color=NAVY),
        xaxis=dict(gridcolor="#E2E8F0"),
        yaxis=dict(gridcolor="#E2E8F0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig

