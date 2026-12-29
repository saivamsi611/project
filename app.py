"""
AgileEffort AI — Modern B2B SaaS Application
Ensemble Effort Estimation for Novice Agile Teams Using Machine Learning

Run from project root using:
    .\.venv311\Scripts\python.exe -m streamlit run app.py
"""

import sys
from pathlib import Path
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.predict import (  # noqa: F401
    load_datasets_and_reports,
    load_model_bundle,
    load_model_metrics,
    predict_effort,
)
from ui.components import load_css
from ui.pages import (
    about,
    analytics,
    dashboard,
    history,
    model_info,
    predict_effort as predict_page,
    settings,
)
from ui.sidebar import render_sidebar
from ui.storage import get_setting, init_db

st.set_page_config(
    page_title="AgileEffort AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    init_db()

    # Load persisted theme preference on first session boot
    if "dark_mode" not in st.session_state:
        st.session_state["dark_mode"] = get_setting("dark_mode", "0") == "1"

    dark_mode = bool(st.session_state["dark_mode"])
    load_css(dark_mode=dark_mode)

    try:
        pipeline, metadata = load_model_bundle()
    except Exception as exc:
        st.error(f"Could not load the trained ML pipeline: {exc}")
        st.stop()

    reports = load_datasets_and_reports()
    model_metrics = load_model_metrics()
    page = render_sidebar(metadata, metadata.get("loaded_via", "joblib"))

    if page == "Dashboard":
        dashboard.render(metadata, reports, model_metrics, dark_mode)
    elif page == "Effort Prediction":
        predict_page.render(pipeline, metadata, reports, dark_mode)
    elif page == "Prediction History":
        history.render()
    elif page == "Analytics":
        analytics.render(reports, model_metrics, dark_mode)
    elif page == "Model Information":
        model_info.render(metadata, model_metrics, reports, dark_mode)
    elif page == "About Project":
        about.render(metadata)
    else:
        settings.render(metadata)


if __name__ == "__main__":
    main()
