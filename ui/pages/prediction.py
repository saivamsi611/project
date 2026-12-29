"""Page 2: Effort Prediction + Similar Historical Stories + Sprint Add + Export Report."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.evaluation import nearest_fibonacci
from src.preprocessing import ALL_FEATURES
from ui.components import (
    MODEL_COLORS,
    PLOTLY_CONFIG,
    kpi_html,
    render_page_header,
    render_section_title,
    style_plotly,
)
from ui.data_loader import predict_story_effort, sprint_effort_label
from ui.sprint_helpers import (
    add_to_sprint_backlog,
    build_prediction_html_report,
    build_prediction_markdown_report,
    find_similar_stories,
    init_session_state,
    record_prediction_history,
)

DEV_TYPE_LABELS = {
    "M": "Mobile App (M)",
    "Hardware development": "Hardware Development",
    "web": "Web Development",
    "Deep Learning Model": "Deep Learning Model",
    "database": "Database Development",
}


def render(pipeline, metadata: dict, reports: dict) -> None:
    init_session_state()
    render_page_header(
        "Effort Prediction",
        "Predict Agile Story Points from 12 effort drivers, compare with similar historical stories, export reports, and add to your sprint backlog.",
    )

    selected_set = set(metadata["selected_features"])
    chips_html = "".join(f'<span class="chip-blue">★ {f}</span>' for f in metadata["selected_features"])
    st.markdown(f'<div class="chip-row">{chips_html}</div>', unsafe_allow_html=True)

    options = metadata["dropdown_options"]

    def tag(col: str, label: str) -> str:
        return f"★ {label}" if col in selected_set else label

    with st.form("effort_prediction_form", border=True):
        story_title = st.text_input(
            "User Story Summary (optional context)",
            placeholder="As a student, I want to filter assignments by deadline, so that I submit on time.",
        )

        c1, c2, c3 = st.columns(3, gap="large")
        with c1:
            st.markdown("**Personnel & Hardware**")
            experience = st.number_input(
                tag("Experience", "Experience (months)"),
                min_value=0.0, max_value=120.0, value=12.0, step=1.0,
                help="Team software development experience in months. Dataset range: 1–30.",
            )
            team_members = st.number_input(
                tag("Teammembers", "Number of team members"),
                min_value=1, max_value=20, value=3, step=1,
                help="Developers working on the story. Dataset range: 2–4.",
            )
            ext_hw = st.radio(
                tag("externalhardware", "External hardware"),
                options=["No (0)", "Yes (1)"], horizontal=True,
                help="Camera, sensor, wearable, or IoT device required?",
            )
            external_hardware = 1 if "Yes" in ext_hw else 0

        with c2:
            st.markdown("**Story Sizing & Priority**")
            priority = st.number_input(
                tag("Priority", "Priority (1 = highest)"),
                min_value=1, max_value=20, value=3, step=1,
                help="Importance order (1 = highest). Dataset range: 1–13.",
            )
            size = st.slider(
                tag("Size", "Size (1–5 scale)"), min_value=1, max_value=5, value=3,
                help="Relative story size on Zia's 1–5 scale.",
            )
            complexity = st.slider(
                tag("Complexity", "Complexity (1–5 scale)"), min_value=1, max_value=5, value=3,
                help="Dependencies, research effort, and unfamiliar skills (1–5).",
            )
            nof_tasks = st.number_input(
                tag("Noftasks", "Number of tasks"),
                min_value=1, max_value=20, value=3, step=1,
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

    # Persist last prediction so clicking "Add to Sprint Backlog" or Download keeps results visible!
    if submitted:
        final_platform = custom_platform.strip() if custom_platform.strip() else platform
        final_tech = custom_tech.strip() if custom_tech.strip() else related_tech

        input_dict = {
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
        input_row = pd.DataFrame([input_dict])[ALL_FEATURES]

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

        similar_df = None
        if "dataset" in reports:
            similar_df = find_similar_stories(pipeline, reports["dataset"], input_row, top_n=5)

        entry = record_prediction_history(story_title, input_dict, preds, fib_sp, spread)
        st.session_state["last_prediction"] = {
            "story_title": story_title,
            "input_dict": input_dict,
            "preds": preds,
            "ens_raw": ens_raw,
            "ens_display": ens_display,
            "fib_sp": fib_sp,
            "spread": spread,
            "custom_used": bool(custom_platform.strip() or custom_tech.strip()),
            "entry": entry,
            "similar_df": similar_df,
        }

    result = st.session_state.get("last_prediction")
    if not result:
        return

    preds = result["preds"]
    ens_display = result["ens_display"]
    fib_sp = result["fib_sp"]
    spread = result["spread"]
    input_dict = result["input_dict"]
    guidance = sprint_effort_label(fib_sp)

    if spread < 1.5:
        agree_text, pill_bg, pill_fg = "Strong agreement", "#DCFCE7", "#166534"
    elif spread < 3.5:
        agree_text, pill_bg, pill_fg = "Moderate spread", "#FEF9C3", "#854D0E"
    else:
        agree_text, pill_bg, pill_fg = "High spread — discuss", "#FEE2E2", "#991B1B"

    story_line = (
        f'<div class="result-meta" style="font-style:italic;opacity:0.92;">Story ({result["entry"]["ID"]}): “{result["story_title"].strip()}”</div>'
        if result["story_title"].strip()
        else f'<div class="result-meta" style="opacity:0.85;">Saved as <strong>{result["entry"]["ID"]}</strong> in Prediction History</div>'
    )
    st.markdown(
        f"""
        <div class="result-banner">
            <div class="result-kicker">Voting Regressor (Ensemble) Estimate</div>
            <div class="result-big">
                {ens_display:.2f} SP
                <span class="fib-pill">Fibonacci: {fib_sp} SP</span>
            </div>
            <div class="result-meta">
                {guidance}
                <span class="status-pill" style="background:{pill_bg};color:{pill_fg};">
                    {agree_text} (spread: {spread:.2f} SP)
                </span>
            </div>
            {story_line}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Action bar: Add to Sprint Backlog + Download HTML/PDF-friendly + Download Markdown
    a1, a2, a3 = st.columns(3, gap="medium")
    with a1:
        if st.button("➕ Add to Sprint Backlog", type="primary", width="stretch"):
            if add_to_sprint_backlog(result["entry"]):
                st.success(f"Added **{result['entry']['ID']}** ({fib_sp} SP) to Sprint Backlog!")
            else:
                st.info(f"**{result['entry']['ID']}** is already in your Sprint Backlog.")
    with a2:
        html_report = build_prediction_html_report(
            result["story_title"], input_dict, preds, fib_sp, spread, guidance,
            metadata["selected_features"], result["similar_df"],
        )
        st.download_button(
            "📄 Download Report (HTML / Print PDF)",
            data=html_report.encode("utf-8"),
            file_name=f"{result['entry']['ID'].lower()}_effort_report.html",
            mime="text/html",
            width="stretch",
        )
    with a3:
        md_report = build_prediction_markdown_report(
            result["story_title"], input_dict, preds, fib_sp, spread, guidance,
        )
        st.download_button(
            "📝 Download Summary (Markdown)",
            data=md_report.encode("utf-8"),
            file_name=f"{result['entry']['ID'].lower()}_summary.md",
            mime="text/markdown",
            width="stretch",
        )

    # Edge-case cautions
    if result["ens_raw"] < 1.0:
        st.warning("Raw prediction was below 1.0 SP and clamped to ≥ 0.00 for display.")
    if result["custom_used"]:
        st.warning("Unseen custom value safely encoded as all-zeros via `handle_unknown='ignore'`.")
    if input_dict["Teammembers"] < 2 or input_dict["Teammembers"] > 4 or input_dict["Experience"] > 30:
        st.warning("Personnel input is outside training range (2–4 members, 1–30 months). Treat cautiously.")
    if fib_sp >= 13 or input_dict["Size"] == 5:
        st.warning("Only 5 stories in the training set have ≥ 13 SP — large-story estimates carry higher uncertainty.")

    # Breakdown & chart
    render_section_title("Individual Model Breakdown")
    left, right = st.columns([1.05, 1.35], gap="large")
    with left:
        m1, m2 = st.columns(2)
        m1.markdown(kpi_html("Extra Trees", f"{max(0.0, preds['Extra Trees']):.2f} SP", f"Fib: {nearest_fibonacci(max(0.0, preds['Extra Trees']))} SP", "emerald"), unsafe_allow_html=True)
        m2.markdown(kpi_html("KNN (k=5)", f"{max(0.0, preds['KNN']):.2f} SP", f"Fib: {nearest_fibonacci(max(0.0, preds['KNN']))} SP", "accent"), unsafe_allow_html=True)
        st.write("")
        m3, m4 = st.columns(2)
        m3.markdown(kpi_html("MLP Neural Net", f"{max(0.0, preds['MLP']):.2f} SP", f"Fib: {nearest_fibonacci(max(0.0, preds['MLP']))} SP", "amber"), unsafe_allow_html=True)
        m4.markdown(kpi_html("Voting Ensemble", f"{ens_display:.2f} SP", f"Equal avg • Fib: {fib_sp} SP", "indigo"), unsafe_allow_html=True)

    with right:
        chart_df = pd.DataFrame(
            {
                "Model": ["Extra Trees", "KNN", "MLP", "Voting Ensemble"],
                "Predicted SP": [max(0.0, preds[m]) for m in ["Extra Trees", "KNN", "MLP", "Voting Ensemble"]],
            }
        )
        fig = px.bar(
            chart_df, x="Model", y="Predicted SP", color="Model", text_auto=".2f",
            title="Predicted Story Points by Model", color_discrete_map=MODEL_COLORS,
        )
        fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Story Points")
        fig.update_traces(textposition="outside")
        st.plotly_chart(style_plotly(fig, height=300), width="stretch", config=PLOTLY_CONFIG)

    # Top-5 similar historical user stories from the REAL dataset
    if result["similar_df"] is not None:
        render_section_title("Top 5 Similar Historical User Stories")
        st.caption("Retrieved from the real cleaned Mendeley dataset using Euclidean distance in the active scaled Top-5 MI feature space.")
        st.dataframe(result["similar_df"], width="stretch", hide_index=True)

    with st.expander("View exact 12-feature input sent to the ML pipeline"):
        st.dataframe(pd.DataFrame([input_dict])[ALL_FEATURES], width="stretch", hide_index=True)
