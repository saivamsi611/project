"""Page 1: Modern Home Dashboard."""

import streamlit as st
from ui.components import render_five_phase_workflow, render_kpi, render_section_title


def render(metadata: dict, reports: dict) -> None:
    st.markdown(
        """
        <div class="hero">
            <div class="hero-pill">B.Tech Final-Year Project • Ensemble ML Platform</div>
            <h1>Ensemble Effort Estimation for Novice Agile Teams</h1>
            <p>Estimate Agile user-story Story Points with confidence, inspect similar historical
            stories, plan balanced sprints, and compare equal vs. weighted Voting Regressors —
            all powered by real, leak-free Machine Learning.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cleaned_count = len(reports["dataset"]) if "dataset" in reports else metadata["training_rows"]
    raw_count = len(reports["raw_dataset"]) if "raw_dataset" in reports else None
    raw_sub = f"{raw_count} raw ({raw_count - cleaned_count} duplicates dropped)" if raw_count else "Unique cleaned records"

    mae_text, mae_sub = "—", "Run ensemble.py"
    if "metrics" in reports:
        ens_match = reports["metrics"][reports["metrics"]["model"] == "Voting Ensemble"]
        if not ens_match.empty:
            ens = ens_match.iloc[0]
            mae_text = f"{ens['mae_mean']:.3f} SP"
            mae_sub = f"10-fold CV (± {ens['mae_std']:.3f})"

    hist_count = len(st.session_state.get("prediction_history", []))
    backlog_sp = sum(i["Fibonacci SP"] for i in st.session_state.get("sprint_backlog", []))

    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        render_kpi("User Stories", str(cleaned_count), raw_sub, "accent")
    with c2:
        render_kpi("Voting Ensemble MAE", mae_text, mae_sub, "indigo")
    with c3:
        render_kpi("Effort Drivers", "12", f"Top K={metadata['k_selected']} selected by MI", "emerald")
    with c4:
        render_kpi("Session Backlog", f"{backlog_sp} SP", f"{hist_count} estimates in history", "amber")

    render_section_title("Explore Features")
    n1, n2, n3, n4 = st.columns(4, gap="medium")
    cards = [
        (n1, "🔮 Effort Prediction", "12-driver form, similar past stories, and HTML/MD report export.", "Effort Prediction", "Open Predictor"),
        (n2, "📋 Sprint Planner", "Build a sprint backlog, monitor team capacity & export CSV.", "Sprint Planner", "Open Planner"),
        (n3, "📈 Model Performance", "Compare ET, KNN, MLP, Equal & Weighted Voting Ensembles.", "Model Performance", "View Metrics"),
        (n4, "🗂️ Dataset Analysis", "Audit rows, types, missing values, stats & interactive charts.", "Dataset Analysis", "Explore Data"),
    ]
    for col, title, desc, target, btn in cards:
        with col:
            st.markdown(
                f'<div class="feature-card" style="margin-bottom:0.5rem;"><h4>{title}</h4><p>{desc}</p></div>',
                unsafe_allow_html=True,
            )
            if st.button(btn, key=f"home_{target}", width="stretch"):
                st.session_state["nav_page"] = target
                st.rerun()

    render_section_title("Five-Phase Research Workflow")
    render_five_phase_workflow()

    st.markdown(
        """
        <div class="soft-note">
            <strong>Real Data Guarantee:</strong> Powered strictly by the official Mendeley dataset
            published with Alsaadi &amp; Saeedi (2024), <em>Information and Software Technology</em>, Vol. 170, 107447.
            Zero dummy predictions or fabricated metrics.
        </div>
        """,
        unsafe_allow_html=True,
    )
