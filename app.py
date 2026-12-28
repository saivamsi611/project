"""
Ensemble Effort Estimation for Novice Agile Teams Using Machine Learning
Clean, minimal modular Streamlit entry point.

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
from ui.pages import about, dataset_analysis, home, performance, prediction
from ui.styles import inject_custom_css

PAGES = [
    "Home",
    "Effort Prediction",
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
    """Clean minimal sidebar with title, navigation, and model summary."""
    with st.sidebar:
        st.markdown("## 📊 Agile Effort Estimator")
        st.caption("Ensemble ML · Novice Agile Teams")
        st.divider()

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

        st.divider()
        st.markdown("**Active Model**")
        st.caption(
            f"Voting Regressor (ET + KNN + MLP)  \n"
            f"Training rows: **{metadata['training_rows']}**  \n"
            f"Top-{metadata['k_selected']} MI drivers: "
            + ", ".join(f"`{f}`" for f in metadata["selected_features"])
        )
    return selected


def main() -> None:
    inject_custom_css()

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
        prediction.render(pipeline, metadata)
    elif page == "Model Performance":
        performance.render(metadata, reports)
    elif page == "Dataset Analysis":
        dataset_analysis.render(reports)
    else:
        about.render(metadata)


if __name__ == "__main__":
    main()
