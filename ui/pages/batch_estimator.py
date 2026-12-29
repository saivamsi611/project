"""NEW Real-Life Feature: Batch CSV Backlog Estimator (`ui/pages/batch_estimator.py`)."""

import pandas as pd
import plotly.express as px
import streamlit as st

from ml.predict import predict_effort
from src.preprocessing import ALL_FEATURES
from ui.components import PLOTLY_CONFIG, render_kpi_card, render_page_header, style_plotly
from ui.storage import get_setting, save_prediction


def render(pipeline, metadata: dict, reports: dict, dark_mode: bool) -> None:
    render_page_header(
        "Batch CSV Backlog Estimator",
        "Upload a backlog CSV containing multiple user stories to estimate Story Points, effort hours, and sprint capacity in one click.",
    )

    hours_per_sp = float(get_setting("hours_per_sp", "6.0"))
    use_fib = get_setting("use_fibonacci", "1") == "1"

    # Provide a ready-to-use CSV template built from 3 real dataset rows (no fake data)
    template_df = pd.DataFrame()
    if "dataset" in reports:
        sample = reports["dataset"][ALL_FEATURES].head(3).copy()
        sample.insert(0, "Story", ["Login & Auth Flow", "Course Search Filter", "Profile Photo Upload"])
        template_df = sample

    top_l, top_r = st.columns([2.2, 1.0], vertical_alignment="center")
    with top_l:
        uploaded = st.file_uploader(
            "Upload Backlog CSV (must include the 12 effort-driver columns)",
            type=["csv"],
        )
    with top_r:
        if not template_df.empty:
            st.write("")
            st.download_button(
                "Download CSV Template",
                data=template_df.to_csv(index=False).encode("utf-8"),
                file_name="backlog_template.csv",
                mime="text/csv",
                width="stretch",
            )

    if uploaded is None:
        with st.container(border=True):
            st.markdown("**Required CSV Columns (optional `Story` column for titles):**")
            st.code(", ".join(["Story"] + ALL_FEATURES), language="text")
            if not template_df.empty:
                st.caption("Preview of template (3 real sample rows from the cleaned dataset):")
                st.dataframe(template_df, width="stretch", hide_index=True)
        return

    try:
        batch_df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        return

    missing_cols = [c for c in ALL_FEATURES if c not in batch_df.columns]
    if missing_cols:
        st.error(f"Missing required column(s): {', '.join(missing_cols)}")
        return

    if batch_df.empty:
        st.warning("Uploaded CSV has 0 rows.")
        return

    # Run real ensemble prediction row by row
    results_rows = []
    raw_records = []
    with st.spinner(f"Estimating {len(batch_df)} user stories with Voting Ensemble..."):
        for idx, row in batch_df.iterrows():
            story_name = str(row["Story"]) if "Story" in batch_df.columns and pd.notna(row["Story"]) else f"Story {idx + 1}"
            input_dict = {}
            try:
                for col in ALL_FEATURES:
                    val = row[col]
                    if col in ("Teammembers", "Size", "Complexity", "Priority", "Noftasks", "externalhardware"):
                        input_dict[col] = int(round(float(val)))
                    elif col == "Experience":
                        input_dict[col] = float(val)
                    else:
                        input_dict[col] = str(val).strip()
                res = predict_effort(pipeline, input_dict, use_fibonacci=use_fib, hours_per_sp=hours_per_sp)
            except Exception as exc:
                st.error(f"Row {idx + 1} ('{story_name}') failed validation: {exc}")
                return

            results_rows.append(
                {
                    "Story": story_name,
                    "Extra Trees": round(res["predictions"]["Extra Trees"], 2),
                    "KNN": round(res["predictions"]["KNN"], 2),
                    "MLP": round(res["predictions"]["MLP"], 2),
                    "Ensemble SP": round(res["ens_display"], 2),
                    "Fibonacci SP": int(res["fibonacci_sp"]),
                    "Range (SP)": f"{res['uncertainty_low']:.1f}–{res['uncertainty_high']:.1f}",
                    "Category": res["category"],
                    "Est. Hours": round(res["estimated_hours"], 1),
                }
            )
            raw_records.append((story_name, input_dict, res))

    out_df = pd.DataFrame(results_rows)
    total_fib = int(out_df["Fibonacci SP"].sum())
    total_hours = float(out_df["Est. Hours"].sum())
    avg_sp = float(out_df["Ensemble SP"].mean())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Stories Estimated", str(len(out_df)), "From uploaded CSV", "layers")
    with c2:
        render_kpi_card("Total Fibonacci SP", f"{total_fib} SP", f"Continuous: {out_df['Ensemble SP'].sum():.1f} SP", "target")
    with c3:
        render_kpi_card("Total Est. Hours", f"{total_hours:.1f} h", f"At {hours_per_sp:.1f} h/SP", "activity")
    with c4:
        render_kpi_card("Average Effort", f"{avg_sp:.2f} SP", "Mean per story", "cpu")

    st.write("")
    cap_col, status_col = st.columns([1.2, 2.2], vertical_alignment="center")
    with cap_col:
        capacity = st.number_input("Sprint Capacity (SP)", min_value=1, max_value=1000, value=max(21, total_fib), step=1)
    with status_col:
        pct = total_fib / capacity * 100.0
        if pct <= 85:
            st.success(f"**Healthy Sprint Load:** {total_fib} / {capacity} SP ({pct:.0f}% capacity used)")
        elif pct <= 100:
            st.warning(f"**Near Capacity:** {total_fib} / {capacity} SP ({pct:.0f}% capacity used)")
        else:
            st.error(f"**Over Capacity:** {total_fib} / {capacity} SP ({pct:.0f}% — consider deferring or splitting stories)")

    st.dataframe(out_df, width="stretch", hide_index=True)

    fig = px.bar(
        out_df, x="Story", y="Fibonacci SP", color="Category", text="Fibonacci SP",
        title="Batch Backlog Effort Breakdown",
        color_discrete_map={"Low": "#10B981", "Medium": "#F59E0B", "High": "#EF4444"},
    )
    fig.update_traces(textposition="outside")
    st.plotly_chart(style_plotly(fig, 320, dark_mode), width="stretch", config=PLOTLY_CONFIG)

    b1, b2 = st.columns(2)
    with b1:
        merged = pd.concat([batch_df.reset_index(drop=True), out_df.drop(columns=["Story"])], axis=1)
        st.download_button(
            "Download Estimated Backlog (CSV)",
            data=merged.to_csv(index=False).encode("utf-8"),
            file_name="estimated_backlog.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )
    with b2:
        if st.button("Save All to Prediction History (SQLite)", width="stretch"):
            for story_name, inp, res in raw_records:
                save_prediction(story_name, inp, res)
            st.toast(f"Saved {len(raw_records)} predictions to SQLite history!", icon="✅")
            st.success(f"Saved **{len(raw_records)}** stories into Prediction History.")
