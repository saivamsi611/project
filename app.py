"""
Ensemble Effort Estimation for Novice Agile Teams Using Machine Learning
Modern, responsive, modular 6-page Streamlit application.

Run from project root using:
    .\.venv311\Scripts\python.exe -m streamlit run app.py
"""

import sys
from pathlib import Path
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ui.data_loader import load_model_bundle, load_reports_data, predict_story_effort  # noqa: F401
from ui.pages import about, dataset_analysis, home, performance, prediction, sprint_planner
from ui.sprint_helpers import init_session_state
from ui.styles import inject_custom_css

PAGES = [
    "Home",
    "Effort Prediction",
    "Sprint Planner",
    "Model Performance",
    "Dataset Analysis",
    "About Project",
]

st.set_page_config(
    page_title="Agile Effort Estimator",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_sidebar(metadata: dict) -> str:
    with st.sidebar:
        st.markdown(
            """
            <div class="sb-brand">
                <div class="sb-logo">AE</div>
                <div>
                    <div class="sb-title">Agile Effort Estimator</div>
                    <div class="sb-sub">Ensemble ML Platform</div>
                    <div class="live-badge"><span class="live-dot"></span>Model Ready</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        default_page = st.session_state.get("nav_page", "Home")
        if default_page not in PAGES:
            default_page = "Home"

        selected = st.radio(
            "Navigation",
            options=PAGES,
            index=PAGES.index(default_page),
            label_visibility="collapsed",
        )
        st.session_state["nav_page"] = selected

        st.markdown("---")
        chips = "".join(f'<span class="sb-chip">{f}</span>' for f in metadata["selected_features"])
        backlog_count = len(st.session_state.get("sprint_backlog", []))
        hist_count = len(st.session_state.get("prediction_history", []))
        st.markdown(
            f"""
            <div class="sb-card">
                <div class="sb-label">Active Ensemble</div>
                <div style="color:#E2E8F0;line-height:1.45;">
                    <strong>Voting Regressor</strong><br>
                    ET + KNN + MLP · <strong>{metadata['training_rows']}</strong> stories
                </div>
                <div class="sb-label" style="margin-top:0.6rem;">Top-{metadata['k_selected']} MI Drivers</div>
                <div>{chips}</div>
                <div style="margin-top:0.65rem;padding-top:0.5rem;border-top:1px solid rgba(148,163,184,0.2);font-size:0.74rem;color:#94A3B8;">
                    History: <strong style="color:#E2E8F0;">{hist_count}</strong> &nbsp;•&nbsp;
                    Backlog: <strong style="color:#E2E8F0;">{backlog_count}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    return selected


def main() -> None:
    inject_custom_css()
    init_session_state()

    try:
        pipeline, metadata = load_model_bundle()
    except Exception as exc:
        st.error(f"Could not load the trained ML pipeline: {exc}")
        st.stop()

    reports = load_reports_data()
    page = render_sidebar(metadata)

    if page == "Home":
        home.render(metadata, reports)
    elif page == "Effort Prediction":
        prediction.render(pipeline, metadata, reports)
    elif page == "Sprint Planner":
        sprint_planner.render()
    elif page == "Model Performance":
        performance.render(metadata, reports)
    elif page == "Dataset Analysis":
        dataset_analysis.render(reports)
    else:
        about.render(metadata)


if __name__ == "__main__":
    main()
