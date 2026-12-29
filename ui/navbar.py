"""
Real Single-HTML Animated Sticky Website Navbar (`ui/navbar.py`)
Uses query parameters (`?page=...&theme=...`) so navigation renders as true
animated HTML/CSS links with zero Streamlit button wrapping or column gaps!
"""

import streamlit as st
from ui.components import LOGO_SVG
from ui.storage import set_setting

SUN_SVG = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/></svg>'
MOON_SVG = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/></svg>'

NAV_ITEMS = [
    ("dashboard", "Dashboard", "Home"),
    ("predict", "Effort Prediction", "Predict"),
    ("batch", "Batch CSV", "Batch CSV"),
    ("history", "Prediction History", "History"),
    ("analytics", "Analytics", "Analytics"),
    ("models", "Model Information", "Models"),
    ("about", "About Project", "About"),
    ("settings", "Settings", "Settings"),
]

SLUG_TO_PAGE = {slug: page for slug, page, _ in NAV_ITEMS}
PAGE_TO_SLUG = {page: slug for slug, page, _ in NAV_ITEMS}


def sync_route_and_theme() -> str:
    """Sync active page & theme from URL query params cleanly."""
    qp = st.query_params

    # Sync theme param if toggled via navbar icon
    if "theme" in qp:
        tval = str(qp["theme"]).lower()
        if tval in ("dark", "light"):
            is_dark = tval == "dark"
            if st.session_state.get("dark_mode") != is_dark:
                st.session_state["dark_mode"] = is_dark
                set_setting("dark_mode", "1" if is_dark else "0")

    # Sync page param
    if "page" in qp:
        slug = str(qp["page"]).lower()
        if slug in SLUG_TO_PAGE:
            st.session_state["nav_page"] = SLUG_TO_PAGE[slug]

    return st.session_state.get("nav_page", "Dashboard")


def render_navbar(active_page: str, dark_mode: bool) -> None:
    """Render true animated sticky glassmorphic HTML navigation bar."""
    active_slug = PAGE_TO_SLUG.get(active_page, "dashboard")
    next_theme = "light" if dark_mode else "dark"
    theme_icon = SUN_SVG if dark_mode else MOON_SVG

    links_html = "".join(
        f'<a class="site-link{" active" if slug == active_slug else ""}" '
        f'href="?page={slug}" target="_self">{label}</a>'
        for slug, _, label in NAV_ITEMS
    )

    st.markdown(
        f"""
        <nav class="site-nav">
            <a class="site-brand" href="?page=dashboard" target="_self">
                {LOGO_SVG}
                <span class="site-brand-text">AgileEffort AI</span>
                <span class="site-brand-badge"><span class="site-live-dot"></span>Live</span>
            </a>
            <div class="site-links">{links_html}</div>
            <a class="site-theme-btn" href="?page={active_slug}&theme={next_theme}" target="_self" title="Toggle theme">
                {theme_icon}
            </a>
        </nav>
        """,
        unsafe_allow_html=True,
    )
