"""Global Sidebar Navigation (`ui/sidebar.py`)."""

import streamlit as st
from ui.components import LOGO_SVG
from ui.storage import set_setting

PAGES = [
    "Dashboard",
    "Effort Prediction",
    "Prediction History",
    "Analytics",
    "Model Information",
    "About Project",
    "Settings",
]

PAGE_LABELS = {
    "Dashboard": "◻  Dashboard",
    "Effort Prediction": "✦  Effort Prediction",
    "Prediction History": "↺  Prediction History",
    "Analytics": "▤  Analytics",
    "Model Information": "◈  Model Information",
    "About Project": "ⓘ  About Project",
    "Settings": "⚙  Settings",
}


def render_sidebar(metadata: dict, model_loaded_via: str) -> str:
    """Render responsive sidebar with logo, 7 pages, theme toggle, status & profile."""
    with st.sidebar:
        st.markdown(
            f"""
            <div class="ae-brand">
                {LOGO_SVG}
                <div>
                    <div class="ae-brand-name">AgileEffort AI<span class="ae-ver">v1.0</span></div>
                    <div class="ae-brand-sub">ML Effort Estimation</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        current = st.session_state.get("nav_page", "Dashboard")
        if current not in PAGES:
            current = "Dashboard"

        selected = st.radio(
            "Navigation",
            options=PAGES,
            index=PAGES.index(current),
            format_func=lambda p: PAGE_LABELS[p],
            label_visibility="collapsed",
        )
        st.session_state["nav_page"] = selected

        st.markdown("<hr style='border-color:var(--border);margin:14px 0;'>", unsafe_allow_html=True)

        # Light / Dark theme toggle persisted in session_state + SQLite
        dark_on = st.toggle(
            "Dark Mode",
            value=bool(st.session_state.get("dark_mode", False)),
            key="sidebar_dark_toggle",
        )
        if dark_on != st.session_state.get("dark_mode", False):
            st.session_state["dark_mode"] = dark_on
            set_setting("dark_mode", "1" if dark_on else "0")
            st.rerun()

        # Model status pill
        status_cls = "pill-low" if model_loaded_via in ("joblib", "rebuilt_from_cleaned_csv") else "pill-medium"
        status_txt = "Model: Trained" if model_loaded_via in ("joblib", "rebuilt_from_cleaned_csv") else "Demo Preview"
        st.markdown(
            f'<div style="margin:8px 0 4px 0;">'
            f'<span class="ae-pill {status_cls}"><span class="ae-dot"></span>{status_txt}</span>'
            f'</div>'
            f'<div style="font-size:0.7rem;color:var(--text-muted);margin-bottom:6px;">'
            f'Voting Ensemble · {metadata.get("training_rows", 134)} stories</div>',
            unsafe_allow_html=True,
        )

        # Compact profile card
        st.markdown(
            """
            <div class="ae-profile">
                <div class="ae-avatar">AT</div>
                <div>
                    <div class="ae-profile-name">Agile Team Lead</div>
                    <div class="ae-profile-role">B.Tech Capstone Demo</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected
