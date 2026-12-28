"""Page 1: Home Dashboard (Clean Minimal Streamlit Layout)."""

import streamlit as st
from ui.components import render_five_phase_workflow, render_page_header


def render(metadata: dict, reports: dict) -> None:
    render_page_header(
        "Ensemble Effort Estimation for Novice Agile Teams",
        "Predict Agile user-story effort (Story Points) using Extra Trees, KNN, and MLP combined in a Voting Regressor.",
    )

    cleaned_count = len(reports["dataset"]) if "dataset" in reports else metadata["training_rows"]
    raw_count = len(reports["raw_dataset"]) if "raw_dataset" in reports else None

    mae_text = "—"
    if "metrics" in reports:
        ens_match = reports["metrics"][reports["metrics"]["model"] == "Voting Ensemble"]
        if not ens_match.empty:
            mae_text = f"{ens_match.iloc[0]['mae_mean']:.3f} SP"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "User Stories",
        str(cleaned_count),
        help=f"{raw_count} rows in raw CSV before removing duplicates." if raw_count else None,
        border=True,
    )
    c2.metric("Effort Drivers", "12", border=True)
    c3.metric("Selected Model", "Voting Ensemble", border=True)
    c4.metric("10-Fold CV MAE", mae_text, border=True)

    st.divider()
    st.subheader("Quick Navigation")
    n1, n2, n3, n4 = st.columns(4)
    links = [
        (n1, "Effort Prediction", "Estimate Story Points from the 12 effort drivers.", "Open Predictor"),
        (n2, "Model Performance", "Compare ET, KNN, MLP & Ensemble MAE, MSE, RMSE.", "View Metrics"),
        (n3, "Dataset Analysis", "Preview data, stats, missing values & charts.", "Explore Data"),
        (n4, "About Project", "Problem statement, methodology & references.", "Read More"),
    ]
    for col, page_name, desc, btn_label in links:
        with col:
            with st.container(border=True):
                st.markdown(f"**{page_name}**")
                st.caption(desc)
                if st.button(btn_label, key=f"quick_{page_name}", width="stretch"):
                    st.session_state["nav_page"] = page_name
                    st.rerun()

    st.divider()
    st.subheader("Five-Phase Workflow")
    render_five_phase_workflow()

    st.caption(
        "Reference: Alsaadi & Saeedi (2024), Information and Software Technology, Vol. 170, 107447. "
        "Dataset DOI: 10.17632/v42jh4nfzh.1 — all metrics shown are genuine runs from this project."
    )

