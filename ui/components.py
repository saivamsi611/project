"""
Reusable Modern UI Components
Clean cards, headers, workflow grid, capacity meter, and consistent Plotly styling.
"""

import plotly.graph_objects as go
import streamlit as st

SLATE = "#0F172A"
BLUE = "#2563EB"
INDIGO = "#4F46E5"
EMERALD = "#10B981"
AMBER = "#D97706"

MODEL_COLORS = {
    "Extra Trees": "#10B981",
    "KNN": "#3B82F6",
    "MLP": "#F59E0B",
    "Voting Ensemble": "#4F46E5",
    "Equal Voting (1, 1, 1)": "#4F46E5",
    "Weighted Voting (ET=2, KNN=1, MLP=3)": "#2563EB",
    "Adaptive In-Fold Weighted Voting": "#10B981",
}

PLOTLY_CONFIG = {"displayModeBar": False}


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="pg-header">
            <h1 class="pg-title">{title}</h1>
            <p class="pg-sub">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_title(title: str) -> None:
    st.markdown(
        f'<div class="sec-title"><span class="sec-bar"></span>{title}</div>',
        unsafe_allow_html=True,
    )


def kpi_html(label: str, value: str, sub: str = "", tone: str = "accent") -> str:
    tone_cls = {
        "accent": "kpi-accent",
        "emerald": "kpi-emerald",
        "indigo": "kpi-indigo",
        "amber": "kpi-amber",
    }.get(tone, "kpi-accent")
    sub_block = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="kpi-card {tone_cls}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-val">{value}</div>'
        f"{sub_block}"
        f"</div>"
    )


def render_kpi(label: str, value: str, sub: str = "", tone: str = "accent") -> None:
    st.markdown(kpi_html(label, value, sub, tone), unsafe_allow_html=True)


def render_five_phase_workflow() -> None:
    phases = [
        ("1", "Data Collection", "136 valid Mendeley stories across 12 effort drivers."),
        ("2", "Preprocessing", "Cleaning, range parsing, scaling & encoding in folds."),
        ("3", "Feature Selection", "Mutual Information picks top K = 5 drivers."),
        ("4", "Effort Estimation", "ET, KNN & MLP combined in a Voting Regressor."),
        ("5", "Evaluation", "Leak-free 10-fold CV with MAE, MSE & RMSE."),
    ]
    cards = "".join(
        f'<div class="wf-card">'
        f'<div class="wf-num">{n}</div>'
        f'<div class="wf-title">{t}</div>'
        f'<div class="wf-desc">{d}</div>'
        f"</div>"
        for n, t, d in phases
    )
    st.markdown(f'<div class="wf-grid">{cards}</div>', unsafe_allow_html=True)


def render_capacity_bar(used_sp: float, capacity_sp: float) -> None:
    pct = (used_sp / capacity_sp * 100.0) if capacity_sp > 0 else 0.0
    width_pct = min(pct, 100.0)
    if pct <= 85:
        color, label = "#10B981", "Healthy Capacity"
    elif pct <= 100:
        color, label = "#F59E0B", "Near Full Capacity"
    else:
        color, label = "#EF4444", "Over Capacity — Consider Splitting or Deferring"
    st.markdown(
        f"""
        <div class="kpi-card">
            <div style="display:flex;justify-content:space-between;align-items:center;font-size:0.86rem;">
                <strong>Sprint Capacity Utilization</strong>
                <span style="color:{color};font-weight:700;">{pct:.0f}% · {label}</span>
            </div>
            <div class="cap-track">
                <div class="cap-fill" style="width:{width_pct:.1f}%;background:{color};"></div>
            </div>
            <div style="font-size:0.8rem;color:#64748B;">
                Committed: <strong>{used_sp:.0f} SP</strong> (Fibonacci) of <strong>{capacity_sp:.0f} SP</strong> sprint capacity
                &nbsp;|&nbsp; Remaining: <strong>{max(0.0, capacity_sp - used_sp):.0f} SP</strong>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 370) -> go.Figure:
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.96)",
        font=dict(family="Inter, system-ui, -apple-system, sans-serif", color=SLATE, size=12),
        title_font=dict(size=14, color=SLATE),
        margin=dict(l=18, r=18, t=50, b=22),
        xaxis=dict(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1"),
        yaxis=dict(gridcolor="#E2E8F0", zerolinecolor="#CBD5E1"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig
