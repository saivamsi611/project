"""Animated Horizontal Website Navigation Bar (`ui/navbar.py`)."""

import streamlit as st
from ui.components import LOGO_SVG
from ui.storage import set_setting

PAGES = [
    ("Dashboard", "Home"),
    ("Effort Prediction", "Predict"),
    ("Prediction History", "History"),
    ("Analytics", "Analytics"),
    ("Model Information", "Models"),
    ("About Project", "About"),
    ("Settings", "Settings"),
]
PAGE_KEYS = [p[0] for p in PAGES]


def render_navbar() -> str:
    """Render a clean, animated horizontal top navbar with logo and theme toggle."""
    current = st.session_state.get("nav_page", "Dashboard")
    if current not in PAGE_KEYS:
        current = "Dashboard"

    st.markdown('<div class="ae-nav-row">', unsafe_allow_html=True)
    cols = st.columns([2.2] + [0.95] * len(PAGES) + [0.55], vertical_alignment="center")

    with cols[0]:
        st.markdown(
            f'<div class="nav-brand">{LOGO_SVG}'
            f'<span class="nav-wordmark">AgileEffort AI</span>'
            f'<span class="nav-dot" title="Model Ready"></span></div>',
            unsafe_allow_html=True,
        )

    for idx, (full_name, short_label) in enumerate(PAGES):
        is_active = current == full_name
        with cols[idx + 1]:
            if st.button(
                short_label,
                key=f"nav_{full_name}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                if not is_active:
                    st.session_state["nav_page"] = full_name
                    st.rerun()

    with cols[-1]:
        dark_on = bool(st.session_state.get("dark_mode", False))
        if st.button("☀" if dark_on else "☾", key="nav_theme_toggle", help="Toggle Light / Dark mode", width="stretch"):
            new_mode = not dark_on
            st.session_state["dark_mode"] = new_mode
            set_setting("dark_mode", "1" if new_mode else "0")
            st.rerun()

    st.markdown('</div><div class="nav-divider"></div>', unsafe_allow_html=True)
    return current
