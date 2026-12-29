"""Page 1: Dashboard (`ui/pages/dashboard.py`)."""

import html
import pandas as pd
import plotly.express as px
import streamlit as st

from src.evaluation import FIBONACCI_SCALE
from ui.components import (
    PLOTLY_CONFIG,
    badge_html,
    render_info_banner,
    render_kpi_card,
    style_plotly,
)
from ui.storage import load_predictions_df


def _complexity_bucket(val: int) -> str:
    if val <= 2:
        return "Low"
    if val == 3:
        return "Medium"
    return "High"


def render(metadata: dict, reports: dict, model_metrics: dict | None, dark_mode: bool) -> None:
    # Top header bar: left title/subtitle + right CTA button
    h_left, h_right = st.columns([4, 1.15], vertical_alignment="center")
    with h_left:
        st.markdown(
            '<div class="ae-header" style="margin-bottom:0.4rem;">'
            '<h1 class="ae-title">Welcome to AgileEffort AI</h1>'
            '<p class="ae-subtitle">Predict smarter. Plan better. Deliver faster.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
    with h_right:
        if st.button("+ New Prediction", type="primary", width="stretch"):
            st.query_params["page"] = "predict"
            st.session_state["nav_page"] = "Effort Prediction"
            st.rerun()

    live_df = load_predictions_df()
    hist_df = reports.get("dataset")
    has_live = not live_df.empty

    if not has_live:
        render_info_banner(
            "No live predictions saved yet — displaying real historical dataset overview (134 verified stories). "
            "Run a prediction and save it to populate live team trends."
        )

    # Compute KPI metrics honestly
    if has_live:
        total_preds = len(live_df)
        avg_sp = float(live_df["predicted_sp"].mean())
        avg_exp = float(live_df["team_experience"].mean())
        total_sub = "Saved in SQLite history"
    elif hist_df is not None:
        total_preds = len(hist_df)
        avg_sp = float(hist_df["effort"].mean())
        avg_exp = float(hist_df["Experience"].mean())
        total_sub = "Historical dataset stories"
    else:
        total_preds, avg_sp, avg_exp, total_sub = 0, 0.0, 0.0, "No dataset found"

    if model_metrics and model_metrics.get("models"):
        ens = next(
            (m for m in model_metrics["models"] if m["name"] == "Voting Ensemble"),
            model_metrics["models"][0],
        )
        acc_val = f"R² {ens['r2']:.3f}"
        acc_sub = f"10-fold CV MAE: {ens['mae']:.3f} SP"
    else:
        acc_val = "Pending Training"
        acc_sub = "model_metrics.json absent"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Predictions" if has_live else "Historical Stories", str(total_preds), total_sub, "layers")
    with c2:
        render_kpi_card("Avg. Story Points", f"{avg_sp:.2f} SP", "Mean estimated effort", "target")
    with c3:
        render_kpi_card("Avg. Team Experience", f"{avg_exp:.1f} mo", "Months of Agile/dev exp.", "users")
    with c4:
        render_kpi_card("Model Accuracy", acc_val, acc_sub, "activity")

    st.write("")

    # Charts Row 1 (2-column grid)
    r1_l, r1_r = st.columns(2)
    with r1_l:
        with st.container(border=True):
            if has_live:
                trend = live_df.sort_values("id").copy()
                trend["Index"] = range(1, len(trend) + 1)
                fig_trend = px.area(
                    trend,
                    x="Index",
                    y="predicted_sp",
                    markers=True,
                    title="Prediction Trends (Saved Runs)",
                    labels={"Index": "Prediction #", "predicted_sp": "Story Points"},
                    color_discrete_sequence=["#4F46E5"],
                )
            elif "oof" in reports:
                oof = reports["oof"].copy()
                oof["Story #"] = range(1, len(oof) + 1)
                oof["Rolling Avg (10)"] = oof["Voting Ensemble"].rolling(10, min_periods=1).mean()
                fig_trend = px.area(
                    oof,
                    x="Story #",
                    y="Rolling Avg (10)",
                    title="Ensemble Effort Trend (10-Story Rolling Avg)",
                    labels={"Rolling Avg (10)": "Story Points"},
                    color_discrete_sequence=["#4F46E5"],
                )
            else:
                fig_trend = None
            if fig_trend is not None:
                fig_trend.update_traces(fillcolor="rgba(79,70,229,0.12)", line=dict(width=2.2))
                st.plotly_chart(style_plotly(fig_trend, 290, dark_mode), width="stretch", config=PLOTLY_CONFIG)

    with r1_r:
        with st.container(border=True):
            if has_live:
                counts = live_df["fibonacci_sp"].value_counts().reindex(FIBONACCI_SCALE, fill_value=0)
                dist_title = "Story Point Distribution (Live Predictions)"
            elif hist_df is not None:
                counts = hist_df["effort"].value_counts().reindex(FIBONACCI_SCALE, fill_value=0)
                dist_title = "Story Point Distribution (Dataset)"
            else:
                counts = None
            if counts is not None:
                dist_df = pd.DataFrame({"Bucket": [str(x) for x in counts.index], "Count": counts.values})
                fig_dist = px.bar(
                    dist_df,
                    x="Bucket",
                    y="Count",
                    text="Count",
                    title=dist_title,
                    labels={"Bucket": "Fibonacci Story Points", "Count": "Stories"},
                    color_discrete_sequence=["#2563EB"],
                )
                fig_dist.update_traces(textposition="outside", marker_line_width=0)
                st.plotly_chart(style_plotly(fig_dist, 290, dark_mode), width="stretch", config=PLOTLY_CONFIG)

    st.write("")

    # Charts Row 2 (1:2 split)
    r2_l, r2_r = st.columns([1, 2])
    with r2_l:
        with st.container(border=True):
            if has_live:
                comp_counts = live_df["complexity_label"].value_counts()
            elif hist_df is not None:
                comp_counts = hist_df["Complexity"].apply(_complexity_bucket).value_counts()
            else:
                comp_counts = pd.Series(dtype=int)

            if not comp_counts.empty:
                ordered = comp_counts.reindex(["Low", "Medium", "High"], fill_value=0).reset_index()
                ordered.columns = ["Complexity", "Count"]
                fig_donut = px.pie(
                    ordered,
                    names="Complexity",
                    values="Count",
                    hole=0.62,
                    title="Complexity Distribution",
                    color="Complexity",
                    color_discrete_map={"Low": "#10B981", "Medium": "#F59E0B", "High": "#EF4444"},
                )
                fig_donut.update_traces(textinfo="percent", hovertemplate="%{label}: %{value} stories<extra></extra>")
                st.plotly_chart(style_plotly(fig_donut, 285, dark_mode), width="stretch", config=PLOTLY_CONFIG)

    with r2_r:
        with st.container(border=True):
            st.markdown(
                '<div class="ae-card-head" style="margin-bottom:6px;">Recent Predictions</div>',
                unsafe_allow_html=True,
            )
            if has_live:
                rows_html = "".join(
                    f"<tr>"
                    f"<td class='tabular'><strong>{html.escape(str(r.prediction_code))}</strong></td>"
                    f"<td>{html.escape(str(r.story_summary)[:34])}</td>"
                    f"<td>{badge_html(str(r.complexity_label), str(r.complexity_label))}</td>"
                    f"<td class='tabular'>{int(r.fibonacci_sp)} SP</td>"
                    f"<td class='tabular'>{float(r.estimated_hours):.1f} h</td>"
                    f"</tr>"
                    for r in live_df.head(6).itertuples()
                )
                st.markdown(
                    "<table class='ae-table'><thead><tr>"
                    "<th>ID</th><th>Story</th><th>Complexity</th><th>Predicted SP</th><th>Effort</th>"
                    f"</tr></thead><tbody>{rows_html}</tbody></table>",
                    unsafe_allow_html=True,
                )
            elif hist_df is not None:
                sample = hist_df.head(6)
                rows_html = "".join(
                    f"<tr>"
                    f"<td class='tabular'><strong>DS-{idx + 1:03d}</strong></td>"
                    f"<td>{html.escape(str(r.platform))} · {html.escape(str(r.PL))}</td>"
                    f"<td>{badge_html(_complexity_bucket(int(r.Complexity)), _complexity_bucket(int(r.Complexity)))}</td>"
                    f"<td class='tabular'>{int(r.effort)} SP</td>"
                    f"<td class='tabular'>{int(r.effort) * 6.0:.1f} h</td>"
                    f"</tr>"
                    for idx, r in enumerate(sample.itertuples())
                )
                st.markdown(
                    "<table class='ae-table'><thead><tr>"
                    "<th>ID</th><th>Historical Story</th><th>Complexity</th><th>Actual SP</th><th>Est. Hours*</th>"
                    f"</tr></thead><tbody>{rows_html}</tbody></table>"
                    "<div style='font-size:0.72rem;color:var(--text-muted);margin-top:8px;'>"
                    "*Reference dataset rows shown until you save a live prediction. Hours use calibrated 6 h/SP default.</div>",
                    unsafe_allow_html=True,
                )
