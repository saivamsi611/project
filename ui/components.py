"""
Reusable UI Components & Inline Lucide SVG Icons (`ui/components.py`)
Supports Light and Dark theme variables seamlessly.
"""

from pathlib import Path
import html
import plotly.graph_objects as go
import streamlit as st

CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "styles.css"

ICONS = {
    "layers": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "activity": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "users": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
    "target": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
    "file": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/></svg>',
    "cpu": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>',
    "sliders": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/></svg>',
    "info": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>',
    "database": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/></svg>',
}

LOGO_SVG = """<svg width="32" height="32" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">
  <rect width="32" height="32" rx="9" fill="#0F172A"/>
  <path d="M9 21L13.5 13L17.5 18L21 11L23 21" stroke="#60A5FA" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="21" cy="11" r="2.2" fill="#10B981"/>
</svg>"""

PLOTLY_CONFIG = {"displayModeBar": False}

MODEL_COLORS = {
    "Extra Trees": "#10B981",
    "KNN": "#2563EB",
    "MLP": "#F59E0B",
    "Voting Ensemble": "#4F46E5",
}


def load_css(dark_mode: bool = False) -> None:
    """Inject `assets/styles.css` and toggle dark mode variables cleanly."""
    css = CSS_PATH.read_text(encoding="utf-8") if CSS_PATH.exists() else ""
    if dark_mode:
        override = """
        :root {
          --bg-canvas: #090D16 !important;
          --bg-surface: #111827 !important;
          --bg-subtle: #1E293B !important;
          --bg-sidebar: #0D1321 !important;
          --border: #1E293B !important;
          --border-strong: #334155 !important;
          --text-primary: #F1F5F9 !important;
          --text-secondary: #94A3B8 !important;
          --text-muted: #64748B !important;
          --shadow-card: 0 1px 3px rgba(0,0,0,0.35) !important;
          --emerald-bg: rgba(16,185,129,0.18) !important;
          --emerald-fg: #34D399 !important;
          --amber-bg: rgba(245,158,11,0.18) !important;
          --amber-fg: #FBBF24 !important;
          --rose-bg: rgba(239,68,68,0.18) !important;
          --rose-fg: #F87171 !important;
          --indigo-bg: rgba(99,102,241,0.20) !important;
          --indigo-fg: #A5B4FC !important;
        }
        .stMarkdown, .stMarkdown p, .stMarkdown li, label, h1, h2, h3, h4, span {
          color: #F1F5F9;
        }
        """
        css = css + "\n" + override
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="ae-header"><h1 class="ae-title">{html.escape(title)}</h1>'
        f'<p class="ae-subtitle">{html.escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, sub: str = "", icon_name: str = "activity") -> None:
    svg = ICONS.get(icon_name, ICONS["activity"])
    sub_html = f'<div class="kpi-sub">{html.escape(sub)}</div>' if sub else ""
    st.markdown(
        f'<div class="kpi-card">'
        f'  <div class="kpi-top"><span class="kpi-label">{html.escape(label)}</span>'
        f'  <span class="kpi-icon-box">{svg}</span></div>'
        f'  <div class="kpi-val">{html.escape(value)}</div>'
        f'  {sub_html}'
        f'</div>',
        unsafe_allow_html=True,
    )


def badge_html(text: str, variant: str = "neutral") -> str:
    cls = {
        "Low": "pill-low",
        "Medium": "pill-medium",
        "High": "pill-high",
        "low": "pill-low",
        "medium": "pill-medium",
        "high": "pill-high",
        "indigo": "pill-indigo",
        "neutral": "pill-neutral",
    }.get(variant, "pill-neutral")
    return f'<span class="ae-pill {cls}">{html.escape(text)}</span>'


def render_info_banner(message: str) -> None:
    st.markdown(
        f'<div class="ae-banner">{ICONS["info"]}<span>{message}</span></div>',
        unsafe_allow_html=True,
    )


def render_architecture_flow() -> None:
    steps = [
        ("Phase 01", "Data Collection", "136 valid Mendeley user stories, 12 effort drivers"),
        ("Phase 02", "Preprocessing", "Cleaning, range parsing, scaling & One-Hot encoding"),
        ("Phase 03", "Feature Selection", "Leak-free Mutual Information (top K = 5 drivers)"),
        ("Phase 04", "Ensemble Model", "Extra Trees, KNN & MLP in Voting Regressor"),
        ("Phase 05", "Evaluation & App", "10-fold CV (MAE, RMSE, R²) & SQLite SaaS UI"),
    ]
    nodes = "".join(
        f'<div class="arch-node"><div class="arch-step">{s}</div>'
        f'<div class="arch-title">{t}</div><div class="arch-desc">{d}</div></div>'
        for s, t, d in steps
    )
    st.markdown(f'<div class="arch-grid">{nodes}</div>', unsafe_allow_html=True)


def style_plotly(fig: go.Figure, height: int = 320, dark_mode: bool = False) -> go.Figure:
    text_col = "#E2E8F0" if dark_mode else "#0F172A"
    grid_col = "#1E293B" if dark_mode else "#E2E8F0"
    muted_col = "#94A3B8" if dark_mode else "#475569"
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, -apple-system, sans-serif", color=muted_col, size=12),
        title_font=dict(size=14, color=text_col, family="Inter, sans-serif"),
        margin=dict(l=12, r=12, t=44, b=16),
        xaxis=dict(gridcolor=grid_col, zerolinecolor=grid_col, tickfont=dict(color=muted_col)),
        yaxis=dict(gridcolor=grid_col, zerolinecolor=grid_col, tickfont=dict(color=muted_col)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color=muted_col)),
        hoverlabel=dict(
            bgcolor="#0F172A" if not dark_mode else "#1E293B",
            font_color="#FFFFFF",
            bordercolor="#334155",
        ),
    )
    return fig
