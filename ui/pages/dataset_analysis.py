"""Page 4: Dataset Analysis (Clean Minimal Layout)."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.preprocessing import BINARY_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COLUMN
from ui.components import GOLD, NAVY, PLOTLY_CONFIG, render_page_header, style_plotly

FEATURE_DESCRIPTIONS = {
    "Teammembers": ("Personnel", "Developers assigned to the story"),
    "Experience": ("Personnel", "Team experience in months (midpoints parsed)"),
    "Size": ("Product", "Relative story size (Zia's 1–5 scale)"),
    "Complexity": ("Product", "Dependencies, research & skill gap (1–5)"),
    "Priority": ("Product", "Importance order (1 = highest)"),
    "Noftasks": ("Product", "Distinct task categories in the story"),
    "externalhardware": ("Product", "External hardware required (0=No, 1=Yes)"),
    "PL": ("Product", "Primary programming language"),
    "developmenttype": ("Product", "Type of development"),
    "platform": ("Product", "IDE or target platform"),
    "relatedtechnologies": ("Product", "Extra tech (AR, AI, IoT, Location, etc.)"),
    "dbms": ("Product", "Database system used (or none)"),
    "effort": ("Target", "Actual effort in Fibonacci Story Points"),
}


def render(reports: dict) -> None:
    render_page_header(
        "Dataset Analysis",
        "Inspect the real Mendeley Agile user-story dataset, data quality, statistics, and visual distributions.",
    )

    if "dataset" not in reports:
        st.error("Cleaned dataset not found. Run `.\\.venv311\\Scripts\\python.exe src\\preprocessing.py` first.")
        return

    df = reports["dataset"]
    raw_df = reports.get("raw_dataset")
    total_missing = int(df.isna().sum().sum())
    raw_dups = int(raw_df.duplicated().sum()) if raw_df is not None else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cleaned Rows", str(df.shape[0]), border=True)
    c2.metric("Columns", str(df.shape[1]), border=True)
    c3.metric("Missing Values", str(total_missing), border=True)
    c4.metric("Duplicates Removed", str(raw_dups), border=True)

    st.write("")
    tab_preview, tab_quality, tab_charts = st.tabs(["Preview & Features", "Missing Values & Stats", "Charts"])

    with tab_preview:
        n_rows = st.slider("Rows to display", min_value=5, max_value=min(50, len(df)), value=10)
        st.dataframe(df.head(n_rows), width="stretch", hide_index=True)

        st.subheader("Feature Information")
        info_rows = []
        for col in df.columns:
            group, desc = FEATURE_DESCRIPTIONS.get(col, ("—", ""))
            unique_cnt = int(df[col].nunique())
            range_txt = (
                f"{df[col].min():.1f} – {df[col].max():.1f}"
                if pd.api.types.is_numeric_dtype(df[col])
                else f"{unique_cnt} categories"
            )
            info_rows.append(
                {
                    "Column": col,
                    "Group": group,
                    "Type": str(df[col].dtype),
                    "Unique": unique_cnt,
                    "Range / Values": range_txt,
                    "Description": desc,
                }
            )
        st.dataframe(pd.DataFrame(info_rows), width="stretch", hide_index=True)

    with tab_quality:
        col_l, col_r = st.columns([0.9, 1.4], gap="large")
        with col_l:
            st.subheader("Missing Values")
            miss_df = pd.DataFrame(
                {
                    "Column": df.columns,
                    "Missing": df.isna().sum().values,
                    "Percent": (df.isna().mean().values * 100).round(2),
                }
            )
            st.dataframe(miss_df, width="stretch", hide_index=True)

        with col_r:
            st.subheader("Descriptive Statistics")
            desc_df = df[NUMERIC_FEATURES + BINARY_FEATURES + [TARGET_COLUMN]].describe().T[
                ["count", "mean", "std", "min", "25%", "50%", "75%", "max"]
            ]
            desc_df = desc_df.rename(columns={"50%": "median"}).reset_index().rename(columns={"index": "Feature"})
            st.dataframe(
                desc_df.style.format({c: "{:.2f}" for c in desc_df.columns if c != "Feature"}),
                width="stretch",
                hide_index=True,
            )

        st.caption(
            "Published Mendeley CSV contains 136 valid rows (4 embedded newlines inside 'Hardware development'). "
            "Whitespace was trimmed, '0' mapped to 'none' in relatedtechnologies, Experience ranges parsed to midpoints, "
            "and 2 exact duplicates removed -> 134 unique rows."
        )

    with tab_charts:
        c_top1, c_top2 = st.columns(2, gap="large")
        with c_top1:
            counts = (
                df[TARGET_COLUMN]
                .value_counts()
                .sort_index()
                .rename_axis("Story Points")
                .reset_index(name="Count")
            )
            counts["Story Points"] = counts["Story Points"].astype(str)
            fig_eff = px.bar(
                counts,
                x="Story Points",
                y="Count",
                text="Count",
                color_discrete_sequence=[NAVY],
                title="Actual Effort Distribution (Story Points)",
            )
            fig_eff.update_traces(textposition="outside")
            st.plotly_chart(style_plotly(fig_eff, height=340), width="stretch", config=PLOTLY_CONFIG)

        with c_top2:
            cat_col = st.selectbox("Categorical driver", options=CATEGORICAL_FEATURES)
            cat_counts = (
                df[cat_col]
                .astype(str)
                .value_counts()
                .sort_values(ascending=True)
                .rename_axis(cat_col)
                .reset_index(name="Count")
            )
            fig_cat = px.bar(
                cat_counts,
                x="Count",
                y=cat_col,
                orientation="h",
                text="Count",
                color_discrete_sequence=[GOLD],
                title=f"Frequency — {cat_col}",
            )
            fig_cat.update_layout(yaxis_title="")
            fig_cat.update_traces(textposition="outside")
            st.plotly_chart(style_plotly(fig_cat, height=300), width="stretch", config=PLOTLY_CONFIG)

        c_bot1, c_bot2 = st.columns(2, gap="large")
        with c_bot1:
            corr_cols = NUMERIC_FEATURES + BINARY_FEATURES + [TARGET_COLUMN]
            corr = df[corr_cols].corr(method="pearson").round(2)
            fig_corr = px.imshow(
                corr,
                text_auto=True,
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Correlation Heatmap",
            )
            st.plotly_chart(style_plotly(fig_corr, height=380), width="stretch", config=PLOTLY_CONFIG)

        with c_bot2:
            drv = st.selectbox("Compare Effort vs. Driver", options=["Size", "Complexity", "Noftasks", "Teammembers"])
            fig_box = px.box(
                df,
                x=drv,
                y=TARGET_COLUMN,
                color_discrete_sequence=[NAVY],
                title=f"Effort (SP) by {drv}",
                labels={TARGET_COLUMN: "Story Points"},
            )
            st.plotly_chart(style_plotly(fig_box, height=340), width="stretch", config=PLOTLY_CONFIG)

