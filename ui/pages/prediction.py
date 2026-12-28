"""Page 2: Effort Prediction (Clean Minimal Form -> Real Joblib Pipeline)."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.evaluation import nearest_fibonacci
from src.preprocessing import ALL_FEATURES
from ui.components import MODEL_COLORS, PLOTLY_CONFIG, render_page_header, style_plotly
from ui.data_loader import predict_story_effort, sprint_effort_label

DEV_TYPE_LABELS = {
    "M": "Mobile App (M)",
    "Hardware development": "Hardware Development",
    "web": "Web Development",
    "Deep Learning Model": "Deep Learning Model",
    "database": "Database Development",
}


def render(pipeline, metadata: dict) -> None:
    render_page_header(
        "Effort Prediction",
        "Enter the 12 effort drivers below. Features marked ★ are the active Top-5 Mutual Information drivers.",
    )
    st.caption(
        "Active Top-5 MI drivers: " + ", ".join(f"`{f}`" for f in metadata["selected_features"])
    )

    selected_set = set(metadata["selected_features"])
    options = metadata["dropdown_options"]

    def tag(col: str, label: str) -> str:
        return f"★ {label}" if col in selected_set else label

    with st.form("effort_prediction_form", border=True):
        story_title = st.text_input(
            "User Story Summary (optional)",
            placeholder="As a user, I want to filter tasks by due date, so that I stay on schedule.",
        )

        c1, c2, c3 = st.columns(3, gap="large")
        with c1:
            st.markdown("**Personnel & Hardware**")
            experience = st.number_input(
                tag("Experience", "Experience (months)"),
                min_value=0.0,
                max_value=120.0,
                value=12.0,
                step=1.0,
                help="Team software development experience in months. Dataset range: 1–30.",
            )
            team_members = st.number_input(
                tag("Teammembers", "Number of team members"),
                min_value=1,
                max_value=20,
                value=3,
                step=1,
                help="Developers working on the story. Dataset range: 2–4.",
            )
            ext_hw = st.radio(
                tag("externalhardware", "External hardware"),
                options=["No (0)", "Yes (1)"],
                horizontal=True,
                help="Camera, sensor, wearable, or IoT device required?",
            )
            external_hardware = 1 if "Yes" in ext_hw else 0

        with c2:
            st.markdown("**Story Sizing & Priority**")
            priority = st.number_input(
                tag("Priority", "Priority (1 = highest)"),
                min_value=1,
                max_value=20,
                value=3,
                step=1,
                help="Importance order (1 = highest). Dataset range: 1–13.",
            )
            size = st.slider(
                tag("Size", "Size (1–5)"),
                min_value=1,
                max_value=5,
                value=3,
                help="Relative story size on Zia's 1–5 scale.",
            )
            complexity = st.slider(
                tag("Complexity", "Complexity (1–5)"),
                min_value=1,
                max_value=5,
                value=3,
                help="Dependencies, research effort, and missing skills (1–5).",
            )
            nof_tasks = st.number_input(
                tag("Noftasks", "Number of tasks"),
                min_value=1,
                max_value=20,
                value=3,
                step=1,
                help="Distinct task categories (UI, backend, DB, diagrams). Dataset range: 1–7.",
            )

        with c3:
            st.markdown("**Technical Environment**")
            platform = st.selectbox(
                tag("platform", "Platform"),
                options=options["platform"],
                index=options["platform"].index("Android Studio") if "Android Studio" in options["platform"] else 0,
            )
            pl = st.selectbox(
                tag("PL", "Programming languages"),
                options=options["PL"],
                index=options["PL"].index("Java") if "Java" in options["PL"] else 0,
            )
            dev_choices = options["developmenttype"]
            dev_type = st.selectbox(
                tag("developmenttype", "Development type"),
                options=dev_choices,
                index=dev_choices.index("M") if "M" in dev_choices else 0,
                format_func=lambda v: DEV_TYPE_LABELS.get(v, v),
            )
            dbms = st.selectbox(
                tag("dbms", "Database system"),
                options=options["dbms"],
                index=options["dbms"].index("Firebase") if "Firebase" in options["dbms"] else 0,
            )
            related_tech = st.selectbox(
                tag("relatedtechnologies", "Related technologies"),
                options=options["relatedtechnologies"],
                index=options["relatedtechnologies"].index("none") if "none" in options["relatedtechnologies"] else 0,
            )

        with st.expander("Optional: test a custom / unseen technology"):
            u1, u2 = st.columns(2)
            custom_platform = u1.text_input("Custom Platform", placeholder="e.g., WebAssembly")
            custom_tech = u2.text_input("Custom Related Technology", placeholder="e.g., Blockchain")

        submitted = st.form_submit_button("Predict Effort", type="primary", width="stretch")

    if not submitted:
        return

    final_platform = custom_platform.strip() if custom_platform.strip() else platform
    final_tech = custom_tech.strip() if custom_tech.strip() else related_tech

    input_row = pd.DataFrame(
        [
            {
                "Teammembers": int(team_members),
                "Experience": float(experience),
                "Size": int(size),
                "Complexity": int(complexity),
                "Priority": int(priority),
                "Noftasks": int(nof_tasks),
                "externalhardware": int(external_hardware),
                "PL": str(pl),
                "developmenttype": str(dev_type),
                "platform": str(final_platform),
                "relatedtechnologies": str(final_tech),
                "dbms": str(dbms),
            }
        ]
    )[ALL_FEATURES]

    try:
        preds = predict_story_effort(pipeline, input_row)
    except Exception as exc:
        st.error(f"Could not compute prediction: {exc}")
        return

    ens_raw = preds["Voting Ensemble"]
    if not np.isfinite(ens_raw):
        st.error("Model returned a non-finite value. Please check your inputs.")
        return

    ens_display = max(0.0, ens_raw)
    fib_sp = nearest_fibonacci(ens_display)
    spread = max(preds["Extra Trees"], preds["KNN"], preds["MLP"]) - min(
        preds["Extra Trees"], preds["KNN"], preds["MLP"]
    )
    agreement = (
        "Strong agreement"
        if spread < 1.5
        else "Moderate spread"
        if spread < 3.5
        else "High disagreement — discuss as a team"
    )

    st.divider()
    with st.container(border=True):
        st.subheader("Predicted Effort Result")
        r1, r2, r3 = st.columns(3)
        r1.metric("Voting Ensemble", f"{ens_display:.2f} SP")
        r2.metric("Nearest Fibonacci", f"{fib_sp} SP")
        r3.metric("Model Spread", f"{spread:.2f} SP", help=agreement)
        st.info(f"**Sprint Guidance:** {sprint_effort_label(fib_sp)} · **{agreement}**")
        if story_title.strip():
            st.caption(f"User story: *\"{story_title.strip()}\"*")

    if ens_raw < 1.0:
        st.warning("Raw prediction was below 1.0 SP and clamped to ≥ 0.00 for display.")
    if custom_platform.strip() or custom_tech.strip():
        st.warning("Unseen custom value safely encoded as all-zeros via `handle_unknown='ignore'`.")
    if team_members < 2 or team_members > 4 or experience > 30:
        st.warning("Personnel input is outside the training range (2–4 members, 1–30 months). Treat cautiously.")
    if fib_sp >= 13 or size == 5:
        st.warning("Only 5 stories in the training set have ≥ 13 SP — large-story estimates carry higher uncertainty.")

    left, right = st.columns([1, 1.3], gap="large")
    with left:
        st.subheader("Model Breakdown")
        m1, m2 = st.columns(2)
        m1.metric("Extra Trees", f"{max(0.0, preds['Extra Trees']):.2f} SP", border=True)
        m2.metric("KNN (k=5)", f"{max(0.0, preds['KNN']):.2f} SP", border=True)
        m3, m4 = st.columns(2)
        m3.metric("MLP Neural Net", f"{max(0.0, preds['MLP']):.2f} SP", border=True)
        m4.metric("Ensemble Avg", f"{ens_display:.2f} SP", border=True)
        st.caption("Voting Ensemble equals `(ET + KNN + MLP) / 3` using the Top-5 MI drivers.")

    with right:
        chart_df = pd.DataFrame(
            {
                "Model": ["Extra Trees", "KNN", "MLP", "Voting Ensemble"],
                "Predicted SP": [max(0.0, preds[m]) for m in ["Extra Trees", "KNN", "MLP", "Voting Ensemble"]],
            }
        )
        fig = px.bar(
            chart_df,
            x="Model",
            y="Predicted SP",
            color="Model",
            text_auto=".2f",
            title="Prediction Comparison",
            color_discrete_map=MODEL_COLORS,
        )
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Story Points")
        fig.update_traces(textposition="outside")
        st.plotly_chart(style_plotly(fig, height=320), width="stretch", config=PLOTLY_CONFIG)

    with st.expander("View exact input row sent to pipeline"):
        st.dataframe(input_row, width="stretch", hide_index=True)

