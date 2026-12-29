"""Page 2: Effort Prediction (`ui/pages/predict_effort.py`) — 4-Card Layout with 12 REAL Features."""

import html
import time
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ml.predict import find_similar_stories, predict_effort
from src.preprocessing import ALL_FEATURES
from ui.components import (
    ICONS,
    PLOTLY_CONFIG,
    badge_html,
    render_page_header,
    style_plotly,
)
from ui.sprint_helpers import build_prediction_html_report, build_prediction_markdown_report
from ui.storage import get_setting, save_prediction

DEV_TYPE_LABELS = {
    "M": "Mobile App (M)",
    "Hardware development": "Hardware Development",
    "web": "Web Development",
    "Deep Learning Model": "Deep Learning Model",
    "database": "Database Development",
}


def _guidance(fib_sp: int) -> str:
    return {
        1: "Very small task — quick delivery within a day.",
        2: "Small, straightforward story.",
        3: "Medium, well-sized sprint story.",
        5: "Moderate-to-large — consider breaking into subtasks.",
        8: "Large story — identify dependencies early.",
        13: "Very large — strongly consider splitting.",
        21: "Epic-sized — split before sprint commitment.",
    }.get(fib_sp, "Review scope with the team.")


def _card_head(icon: str, title: str) -> None:
    st.markdown(f'<div class="ae-card-head">{ICONS[icon]}<span>{title}</span></div>', unsafe_allow_html=True)


def render(pipeline, metadata: dict, reports: dict, dark_mode: bool) -> None:
    render_page_header(
        "Effort Prediction",
        "Provide the 12 structured effort drivers used to train the ensemble model. Drivers marked ★ are active in the Top-5 MI selector.",
    )

    use_fib = get_setting("use_fibonacci", "1") == "1"
    hours_per_sp = float(get_setting("hours_per_sp", "6.0"))
    selected_set = set(metadata["selected_features"])
    options = metadata["dropdown_options"]

    def tag(col: str, label: str) -> str:
        return f"★ {label}" if col in selected_set else label

    form_ver = int(st.session_state.get("pred_form_ver", 0))
    with st.form(f"predict_form_v{form_ver}"):
        story_summary = st.text_input(
            "User Story Title / Summary (optional)",
            placeholder="As a student, I want to filter assignments by deadline, so that I submit on time.",
            help="Saved in Prediction History and included in downloadable reports.",
        )

        # Row 1: Team Information + User Story Information
        top_l, top_r = st.columns(2)
        with top_l:
            with st.container(border=True):
                _card_head("users", "Team Information")
                experience = st.number_input(
                    tag("Experience", "Experience (months)"),
                    min_value=0.0, max_value=240.0, value=12.0, step=1.0,
                    help="Average development experience in months (training range: 1–30).",
                )
                team_members = st.number_input(
                    tag("Teammembers", "Number of Team Members"),
                    min_value=1, max_value=50, value=3, step=1,
                    help="Developers assigned to this story (training range: 2–4).",
                )
                ext_hw = st.radio(
                    tag("externalhardware", "External Hardware Required?"),
                    options=["No (0)", "Yes (1)"], horizontal=True,
                    help="Camera, sensor, wearable, or IoT device needed?",
                )
                external_hardware = 1 if "Yes" in ext_hw else 0

        with top_r:
            with st.container(border=True):
                _card_head("file", "User Story Information")
                priority = st.number_input(
                    tag("Priority", "Priority (1 = Highest)"),
                    min_value=1, max_value=20, value=3, step=1,
                    help="Backlog priority order where 1 is highest (training range: 1–13).",
                )
                size = st.select_slider(
                    tag("Size", "Story Size (Zia's 1–5 Scale)"),
                    options=[1, 2, 3, 4, 5], value=3,
                    help="1 = XS / tiny, 3 = M / average, 5 = XL / very large.",
                )
                nof_tasks = st.number_input(
                    tag("Noftasks", "Number of Distinct Tasks"),
                    min_value=1, max_value=20, value=3, step=1,
                    help="Distinct task categories: UI, backend, DB, diagrams (range: 1–7).",
                )

        # Row 2: Technical Complexity + Project Environment
        bot_l, bot_r = st.columns(2)
        with bot_l:
            with st.container(border=True):
                _card_head("cpu", "Technical Complexity")
                complexity = st.select_slider(
                    tag("Complexity", "Complexity (Zia's 1–5 Scale)"),
                    options=[1, 2, 3, 4, 5], value=3,
                    help="Dependencies, research needed, and skill gap (1 = low, 5 = high).",
                )
                platform = st.selectbox(
                    tag("platform", "Platform"),
                    options=options["platform"],
                    index=options["platform"].index("Android Studio") if "Android Studio" in options["platform"] else 0,
                    help="Target IDE or deployment platform.",
                )
                pl = st.selectbox(
                    tag("PL", "Programming Languages"),
                    options=options["PL"],
                    index=options["PL"].index("Java") if "Java" in options["PL"] else 0,
                    help="Primary implementation language.",
                )

        with bot_r:
            with st.container(border=True):
                _card_head("sliders", "Project Environment")
                dev_choices = options["developmenttype"]
                dev_type = st.selectbox(
                    tag("developmenttype", "Development Type"),
                    options=dev_choices,
                    index=dev_choices.index("M") if "M" in dev_choices else 0,
                    format_func=lambda v: DEV_TYPE_LABELS.get(v, v),
                    help="Category of software work.",
                )
                dbms = st.selectbox(
                    tag("dbms", "Database System"),
                    options=options["dbms"],
                    index=options["dbms"].index("Firebase") if "Firebase" in options["dbms"] else 0,
                    help="Database system used (select 'none' if not required).",
                )
                related_tech = st.selectbox(
                    tag("relatedtechnologies", "Related Technologies"),
                    options=options["relatedtechnologies"],
                    index=options["relatedtechnologies"].index("none") if "none" in options["relatedtechnologies"] else 0,
                    help="Specialized technology (AR, AI, IoT, Location, etc.).",
                )

        with st.expander("Optional: test an unseen / custom technology value"):
            u1, u2 = st.columns(2)
            custom_platform = u1.text_input("Custom Platform", placeholder="e.g., WebAssembly")
            custom_tech = u2.text_input("Custom Related Technology", placeholder="e.g., Blockchain")

        # Action bar: right-aligned Reset Form + Predict Effort
        _, btn_reset, btn_submit = st.columns([3.2, 1.0, 1.2])
        reset_clicked = btn_reset.form_submit_button("Reset Form", type="secondary", width="stretch")
        submit_clicked = btn_submit.form_submit_button("Predict Effort", type="primary", width="stretch")

    if reset_clicked:
        st.session_state["pred_form_ver"] = form_ver + 1
        st.session_state.pop("active_prediction", None)
        st.rerun()

    if submit_clicked:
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

        with st.spinner("Running ensemble inference across Extra Trees, KNN & MLP..."):
            time.sleep(0.18)
            try:
                res = predict_effort(pipeline, input_dict, use_fibonacci=use_fib, hours_per_sp=hours_per_sp)
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                return

        similar_df = None
        if "dataset" in reports:
            similar_df = find_similar_stories(pipeline, reports["dataset"], input_dict, top_n=5)

        st.session_state["active_prediction"] = {
            "story_summary": story_summary,
            "input_dict": input_dict,
            "result": res,
            "similar_df": similar_df,
            "custom_used": bool(custom_platform.strip() or custom_tech.strip()),
            "saved_code": None,
        }

    active = st.session_state.get("active_prediction")
    if not active:
        return

    res = active["result"]
    input_dict = active["input_dict"]
    preds = res["predictions"]
    cat = res["category"]
    fib_sp = res["fibonacci_sp"]
    guidance = _guidance(fib_sp)

    # Prediction Results Hero Panel
    st.markdown(
        f"""
        <div class="result-hero">
          <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;">
            <span style="font-size:0.82rem;font-weight:600;color:var(--text-secondary);">PREDICTION RESULTS</span>
            <div style="display:flex;gap:8px;flex-wrap:wrap;">
              {badge_html(f"{cat} Effort", cat)}
              {badge_html("Voting Ensemble", "indigo")}
              {badge_html(f"Range: {res['uncertainty_low']:.2f}–{res['uncertainty_high']:.2f} SP", "neutral")}
            </div>
          </div>
          <div class="result-hero-grid">
            <div>
              <div class="result-hero-lbl">Recommended Story Points</div>
              <div class="result-hero-val">{res['recommended_sp']:.0f} SP</div>
              <div class="result-hero-sub">Raw continuous: {res['ens_display']:.2f} SP · Fib: {fib_sp} SP</div>
            </div>
            <div>
              <div class="result-hero-lbl">Estimated Effort</div>
              <div class="result-hero-val">{res['estimated_hours']:.1f} h</div>
              <div class="result-hero-sub">≈ {res['estimated_days']:.1f} dev-days ({hours_per_sp:.1f} h/SP)</div>
            </div>
            <div>
              <div class="result-hero-lbl">Ensemble Uncertainty (σ)</div>
              <div class="result-hero-val">±{res['uncertainty_std']:.2f} SP</div>
              <div class="result-hero-sub">Spread across ET, KNN &amp; MLP: {res['spread']:.2f} SP</div>
            </div>
          </div>
          <div style="font-size:0.84rem;color:var(--text-secondary);">
            <strong>Sprint Guidance:</strong> {html.escape(guidance)}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Action Buttons: Save, Download HTML/MD, New Prediction
    a1, a2, a3, a4 = st.columns(4)
    with a1:
        if active["saved_code"]:
            st.button(f"Saved ({active['saved_code']})", disabled=True, width="stretch")
        else:
            if st.button("Save Prediction", type="primary", width="stretch"):
                try:
                    code = save_prediction(active["story_summary"], input_dict, res)
                    active["saved_code"] = code
                    st.toast(f"Saved {code} to Prediction History!", icon="✅")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Could not save prediction: {exc}")
    with a2:
        html_rep = build_prediction_html_report(
            active["story_summary"], input_dict, preds, fib_sp, res["spread"],
            guidance, metadata["selected_features"], active["similar_df"],
        )
        st.download_button(
            "Download HTML Report",
            data=html_rep.encode("utf-8"),
            file_name="agile_effort_report.html",
            mime="text/html",
            width="stretch",
        )
    with a3:
        md_rep = build_prediction_markdown_report(
            active["story_summary"], input_dict, preds, fib_sp, res["spread"], guidance,
        )
        st.download_button(
            "Download Markdown",
            data=md_rep.encode("utf-8"),
            file_name="agile_effort_summary.md",
            mime="text/markdown",
            width="stretch",
        )
    with a4:
        if st.button("New Prediction", type="secondary", width="stretch"):
            st.session_state["pred_form_ver"] = form_ver + 1
            st.session_state.pop("active_prediction", None)
            st.rerun()

    # Honest edge-case cautions
    if active["custom_used"]:
        st.warning("Unseen custom value safely encoded as all-zeros via `OneHotEncoder(handle_unknown='ignore')`.")
    if input_dict["Teammembers"] < 2 or input_dict["Teammembers"] > 4 or input_dict["Experience"] > 30:
        st.warning("Personnel input is outside training range (2–4 members, 1–30 months). Treat estimate cautiously.")
    if fib_sp >= 13 or input_dict["Size"] == 5:
        st.warning("Only 5 stories in the training dataset have ≥ 13 SP — large-story estimates carry higher uncertainty.")

    # Visualizations: Radial Gauge + Feature Contributions (real Extra Trees importances!)
    g_col, f_col = st.columns(2)
    with g_col:
        with st.container(border=True):
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=min(res["ens_display"], 21.0),
                    title={"text": "Effort Intensity (Story Points)", "font": {"size": 14}},
                    gauge={
                        "axis": {"range": [0, 21]},
                        "bar": {"color": "#4F46E5"},
                        "steps": [
                            {"range": [0, 3], "color": "rgba(16,185,129,0.22)"},
                            {"range": [3, 8], "color": "rgba(245,158,11,0.22)"},
                            {"range": [8, 21], "color": "rgba(239,68,68,0.20)"},
                        ],
                    },
                )
            )
            st.plotly_chart(style_plotly(fig_gauge, 280, dark_mode), width="stretch", config=PLOTLY_CONFIG)

    with f_col:
        with st.container(border=True):
            imp = res.get("driver_importances", {})
            if imp:
                imp_df = pd.DataFrame(
                    [{"Driver": k, "Importance (%)": round(v * 100, 1)} for k, v in imp.items()]
                ).sort_values("Importance (%)", ascending=True)
                fig_imp = px.bar(
                    imp_df,
                    x="Importance (%)",
                    y="Driver",
                    orientation="h",
                    text="Importance (%)",
                    title="Driver Importances (Extra Trees Estimator)",
                    color_discrete_sequence=["#2563EB"],
                )
                fig_imp.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_imp.update_layout(yaxis_title="")
                st.plotly_chart(style_plotly(fig_imp, 280, dark_mode), width="stretch", config=PLOTLY_CONFIG)
            else:
                st.info("Feature importances unavailable for this estimator.")

    # Similar historical stories (100% real rows)
    if active["similar_df"] is not None:
        with st.container(border=True):
            st.markdown(
                '<div class="ae-card-head">Top 5 Similar Historical Stories</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(active["similar_df"], width="stretch", hide_index=True)

    with st.expander("Input Summary (All 12 Features)"):
        st.dataframe(pd.DataFrame([input_dict])[ALL_FEATURES], width="stretch", hide_index=True)
