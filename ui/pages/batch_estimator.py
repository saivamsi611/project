"""Batch CSV Backlog Estimator (`ui/pages/batch_estimator.py`) with Real Auto-Cleaning."""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from ml.predict import predict_effort
from src.preprocessing import (
    ALL_FEATURES,
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    normalize_text,
    parse_experience,
)
from ui.components import PLOTLY_CONFIG, render_kpi_card, render_page_header, style_plotly
from ui.storage import get_setting, save_prediction


def clean_uploaded_batch_df(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Auto-clean uploaded raw CSV using the exact same preprocessing rules as training:
    - Trims whitespace & embedded newlines in categorical columns (e.g. 'Hardware \\ndevelopment').
    - Maps '0' -> 'none' in relatedtechnologies.
    - Parses Experience range strings (e.g. '[24,36]' -> 30.0, '[12,24]' -> 18.0, '1 to 2' -> 1.5).
    - Coerces numeric/binary columns safely and reports every automatic cleaning action.
    """
    df = raw_df.copy()
    actions: list[str] = []

    # Strip accidental spaces in column headers
    df.columns = [str(c).strip() for c in df.columns]

    # Track & clean Experience ranges
    if "Experience" in df.columns:
        exp_str = df["Experience"].astype(str).str.strip()
        range_count = int(exp_str.str.contains(r"\[|to", case=False, regex=True).sum())
        df["Experience"] = df["Experience"].apply(
            lambda v: np.nan if pd.isna(v) or str(v).strip() == "" else parse_experience(v)
        )
        if range_count > 0:
            actions.append(f"Parsed **{range_count}** `Experience` range string(s) (e.g., `'[24,36]' → 30.0`)")

    # Clean whitespace / embedded newlines in categorical columns
    cleaned_cat_cells = 0
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            before = df[col].fillna("").astype(str)
            after = before.apply(normalize_text)
            cleaned_cat_cells += int((before != after).sum())
            df[col] = after.replace({"": "none"})
    if cleaned_cat_cells > 0:
        actions.append(f"Normalized whitespace/newlines in **{cleaned_cat_cells}** text cell(s)")

    if "relatedtechnologies" in df.columns:
        zero_cnt = int((df["relatedtechnologies"] == "0").sum())
        if zero_cnt > 0:
            df["relatedtechnologies"] = df["relatedtechnologies"].replace({"0": "none"})
            actions.append(f"Mapped **{zero_cnt}** `'0'` value(s) in `relatedtechnologies` → `'none'`")

    # Coerce numeric & binary columns safely
    for col in NUMERIC_FEATURES + BINARY_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_num = int(df[[c for c in NUMERIC_FEATURES + BINARY_FEATURES if c in df.columns]].isna().sum().sum())
    if missing_num > 0:
        actions.append(f"Detected **{missing_num}** missing/non-numeric cell(s) — filled via pipeline imputer")

    return df, actions


def render(pipeline, metadata: dict, reports: dict, dark_mode: bool) -> None:
    render_page_header(
        "Batch CSV Backlog Estimator",
        "Upload any raw or cleaned backlog CSV — auto-cleaning handles whitespace, embedded newlines, and Experience ranges like '[24,36]' automatically.",
    )

    hours_per_sp = float(get_setting("hours_per_sp", "6.0"))
    use_fib = get_setting("use_fibonacci", "1") == "1"

    template_df = pd.DataFrame()
    if "dataset" in reports:
        sample = reports["dataset"][ALL_FEATURES].head(3).copy()
        sample.insert(0, "Story", ["Login & Auth Flow", "Course Search Filter", "Profile Photo Upload"])
        template_df = sample

    top_l, top_r = st.columns([2.2, 1.0], vertical_alignment="center")
    with top_l:
        uploaded = st.file_uploader(
            "Upload Backlog CSV (raw Mendeley CSV or custom backlog with the 12 drivers)",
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
            st.markdown("**Required CSV Columns (optional `Story` and `effort` columns supported):**")
            st.code(", ".join(["Story"] + ALL_FEATURES), language="text")
            if not template_df.empty:
                st.caption("Template preview (3 real sample rows from the cleaned dataset):")
                st.dataframe(template_df, width="stretch", hide_index=True)
        return

    try:
        raw_batch_df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read CSV file: {exc}")
        return

    # Normalize headers before validating required columns
    raw_batch_df.columns = [str(c).strip() for c in raw_batch_df.columns]
    missing_cols = [c for c in ALL_FEATURES if c not in raw_batch_df.columns]
    if missing_cols:
        st.error(f"Missing required column(s): {', '.join(missing_cols)}")
        return

    if raw_batch_df.empty:
        st.warning("Uploaded CSV has 0 rows.")
        return

    # Auto-clean using real preprocessing rules
    try:
        cleaned_batch_df, cleaning_actions = clean_uploaded_batch_df(raw_batch_df)
    except Exception as exc:
        st.error(f"Automatic CSV cleaning failed: {exc}")
        return

    if cleaning_actions:
        st.info("**Auto-Cleaning Applied:** " + " · ".join(cleaning_actions))

    # Drop optional exact duplicates? Keep user's rows intact, just report count cleanly
    dup_count = int(cleaned_batch_df.duplicated().sum())
    if dup_count > 0:
        st.caption(f"Note: Uploaded CSV contains **{dup_count}** exact duplicate row(s). All rows were estimated below.")

    has_actual = TARGET_COLUMN in cleaned_batch_df.columns
    if has_actual:
        actual_series = pd.to_numeric(cleaned_batch_df[TARGET_COLUMN], errors="coerce")

    results_rows = []
    raw_records = []
    with st.spinner(f"Estimating {len(cleaned_batch_df)} user stories with Voting Ensemble..."):
        for idx, row in cleaned_batch_df.iterrows():
            story_name = (
                str(row["Story"])
                if "Story" in cleaned_batch_df.columns and pd.notna(row["Story"])
                else f"Story {idx + 1}"
            )
            input_dict = {}
            try:
                for col in ALL_FEATURES:
                    val = row[col]
                    if col in NUMERIC_FEATURES + BINARY_FEATURES:
                        input_dict[col] = np.nan if pd.isna(val) else float(val)
                    else:
                        input_dict[col] = "none" if pd.isna(val) else str(val)
                res = predict_effort(pipeline, input_dict, use_fibonacci=use_fib, hours_per_sp=hours_per_sp)
            except Exception as exc:
                st.error(f"Row {idx + 1} ('{story_name}') failed prediction: {exc}")
                return

            rec = {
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
            if has_actual and pd.notna(actual_series.iloc[idx]):
                rec["Actual SP"] = float(actual_series.iloc[idx])
                rec["Abs Error"] = round(abs(res["ens_display"] - float(actual_series.iloc[idx])), 2)
            results_rows.append(rec)
            # JSON-safe copy for SQLite storage
            safe_inp = {
                k: (None if isinstance(v, float) and np.isnan(v) else v)
                for k, v in input_dict.items()
            }
            raw_records.append((story_name, safe_inp, res))

    out_df = pd.DataFrame(results_rows)
    total_fib = int(out_df["Fibonacci SP"].sum())
    total_hours = float(out_df["Est. Hours"].sum())
    avg_sp = float(out_df["Ensemble SP"].mean())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Stories Estimated", str(len(out_df)), "Auto-cleaned & predicted", "layers")
    with c2:
        render_kpi_card("Total Fibonacci SP", f"{total_fib} SP", f"Continuous: {out_df['Ensemble SP'].sum():.1f} SP", "target")
    with c3:
        render_kpi_card("Total Est. Hours", f"{total_hours:.1f} h", f"At {hours_per_sp:.1f} h/SP", "activity")
    with c4:
        if "Abs Error" in out_df.columns:
            mae_batch = float(out_df["Abs Error"].mean())
            render_kpi_card("Batch MAE (vs Actual)", f"{mae_batch:.3f} SP", "Real 'effort' col found", "cpu")
        else:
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
        out_df,
        x="Story",
        y="Fibonacci SP",
        color="Category",
        text="Fibonacci SP",
        title="Batch Backlog Effort Breakdown",
        color_discrete_map={"Low": "#10B981", "Medium": "#F59E0B", "High": "#EF4444"},
    )
    fig.update_traces(textposition="outside")
    st.plotly_chart(style_plotly(fig, 320, dark_mode), width="stretch", config=PLOTLY_CONFIG)

    b1, b2 = st.columns(2)
    with b1:
        merged = pd.concat([cleaned_batch_df.reset_index(drop=True), out_df.drop(columns=["Story"])], axis=1)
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
