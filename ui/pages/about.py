"""Page 5: About Project (Clean Minimal Layout)."""

import streamlit as st
from ui.components import render_five_phase_workflow, render_page_header


def render(metadata: dict) -> None:
    render_page_header(
        "About Project",
        "Problem statement, objectives, five-phase methodology, algorithms, tech stack, and references.",
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            st.subheader("Introduction & Problem")
            st.write(
                "Accurate software development effort estimation (SDEE) supports realistic sprint planning in Scrum. "
                "Novice Agile teams lack historical calibration, so subjective guessing causes inconsistent Story Points "
                "and misallocated developer effort. This app offers a data-driven ML ensemble baseline from 12 effort drivers."
            )
    with c2:
        with st.container(border=True):
            st.subheader("Objectives")
            st.markdown(
                "- Follow the methodology and 12 drivers of Alsaadi & Saeedi (2024).\n"
                "- Audit, clean, and explore the real Mendeley user-story dataset.\n"
                "- Apply leak-free scaling, encoding, and Mutual Information selection.\n"
                "- Train Extra Trees, KNN, MLP, and an equal-weight Voting Regressor.\n"
                "- Deploy the saved Joblib pipeline in a clean Streamlit web app."
            )

    st.divider()
    st.subheader("Proposed Methodology — Five-Phase Workflow")
    render_five_phase_workflow()

    st.divider()
    a1, a2 = st.columns(2, gap="large")
    with a1:
        with st.container(border=True):
            st.subheader("ML Algorithms")
            st.markdown(
                "- **Mutual Information:** Selects top `K = 5` informative effort drivers.\n"
                "- **Extra Trees Regressor:** Randomized decision-tree ensemble.\n"
                "- **K-Nearest Neighbors (KNN):** Averages the 5 closest scaled stories.\n"
                "- **Multi-Layer Perceptron (MLP):** Neural network (`64 → 32` hidden layers).\n"
                "- **Voting Regressor:** Equal-weight average `(ET + KNN + MLP) / 3`."
            )
    with a2:
        with st.container(border=True):
            st.subheader("Technologies Used")
            st.markdown(
                "Python `3.11` · Streamlit · Plotly · Matplotlib · Pandas · NumPy · "
                f"Scikit-learn `{metadata['sklearn_version']}` · Joblib"
            )
            st.caption(
                "Architecture keeps ML code (`src/`), saved artifacts (`models/`), reports (`reports/`), "
                "and modular pages (`ui/`) cleanly separated."
            )

    st.divider()
    st.caption(
        "**Primary Paper:** Bashaer Alsaadi & Kawther Saeedi (2024), *Ensemble Effort Estimation for Novice Agile Teams*, "
        "*Information and Software Technology*, Vol. 170, 107447. DOI: `10.1016/j.infsof.2024.107447`  \n"
        "**Dataset:** *User_stories_dataset (Effort estimation)*, Mendeley Data V1. DOI: `10.17632/v42jh4nfzh.1`"
    )

