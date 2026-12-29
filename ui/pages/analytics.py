"""Page 4: Analytics (`ui/pages/analytics.py`) — 2x2 Responsive Plotly Grid."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.evaluation import FIBONACCI_SCALE
from ui.components import MODEL_COLORS, PLOTLY_CONFIG, render_kpi_card, render_page_header, style_plotly
from ui.storage import load_predictions_df


def render(reports: dict, model_metrics: dict | None, dark_mode: bool) -> None:
    render_page_header(
        "Analytics",
        "Visual breakdown of Story Point distributions, complexity impact, cumulative trends, and real model evaluation scores.",
    )

    live_df = load_predictions_df()
    hist_df = reports.get("dataset")
    src_label = "Live saved predictions" if not live_df.empty else "Historical dataset (134 stories)"

    if not live_df.empty:
        total_n = len(live_df)
        total_sp = float(live_df["fibonacci_sp"].sum())
        avg_sp = float(live_df["predicted_sp"].mean())
        logged = live_df.dropna(subset=["actual_sp"])
        live_mae = f"{(logged['predicted_sp'] - logged['actual_sp']).abs().mean():.2f} SP" if not logged.empty else "—"
    elif hist_df is not None:
        total_n = len(hist_df)
        total_sp = float(hist_df["effort"].sum())
        avg_sp = float(hist_df["effort"].mean())
        live_mae = "Log actuals"
    else:
        st.warning("No dataset or prediction records found.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Records Analyzed", str(total_n), src_label, "layers")
    with c2:
        render_kpi_card("Total Story Points", f"{total_sp:.0f} SP", "Cumulative effort", "target")
    with c3:
        render_kpi_card("Average Effort", f"{avg_sp:.2f} SP", "Mean per story", "activity")
    with c4:
        render_kpi_card("Team Feedback MAE", live_mae, "Live actual vs predicted", "cpu")

    st.write("")
    r1_l, r1_r = st.columns(2)
    with r1_l:
        with st.container(border=True):
            series = live_df["fibonacci_sp"] if not live_df.empty else hist_df["effort"]
            cnt = series.value_counts().reindex(FIBONACCI_SCALE, fill_value=0)
            ddf = pd.DataFrame({"Story Points": [str(x) for x in cnt.index], "Count": cnt.values})
            fig1 = px.bar(
                ddf, x="Story Points", y="Count", text="Count",
                title="1. Story Point Distribution", color_discrete_sequence=["#2563EB"],
            )
            fig1.update_traces(textposition="outside")
            st.plotly_chart(style_plotly(fig1, 310, dark_mode), width="stretch", config=PLOTLY_CONFIG)

    with r1_r:
        with st.container(border=True):
            if not live_df.empty:
                fig2 = px.box(
                    live_df, x="complexity_label", y="predicted_sp", color="complexity_label",
                    title="2. Complexity vs. Estimated Effort",
                    labels={"complexity_label": "Complexity", "predicted_sp": "Predicted SP"},
                    color_discrete_map={"Low": "#10B981", "Medium": "#F59E0B", "High": "#EF4444"},
                )
            else:
                fig2 = px.box(
                    hist_df, x="Complexity", y="effort",
                    title="2. Complexity (1–5) vs. Actual Effort",
                    labels={"effort": "Story Points"},
                    color_discrete_sequence=["#4F46E5"],
                )
            fig2.update_layout(showlegend=False)
            st.plotly_chart(style_plotly(fig2, 310, dark_mode), width="stretch", config=PLOTLY_CONFIG)

    st.write("")
    r2_l, r2_r = st.columns(2)
    with r2_l:
        with st.container(border=True):
            if not live_df.empty:
                cum = live_df.sort_values("id").copy()
                cum["Story #"] = range(1, len(cum) + 1)
                cum["Cumulative SP"] = cum["fibonacci_sp"].cumsum()
            else:
                cum = hist_df.copy()
                cum["Story #"] = range(1, len(cum) + 1)
                cum["Cumulative SP"] = cum["effort"].cumsum()
            fig3 = px.area(
                cum, x="Story #", y="Cumulative SP",
                title="3. Cumulative Effort Trend",
                color_discrete_sequence=["#10B981"],
            )
            fig3.update_traces(fillcolor="rgba(16,185,129,0.12)", line=dict(width=2.2))
            st.plotly_chart(style_plotly(fig3, 310, dark_mode), width="stretch", config=PLOTLY_CONFIG)

    with r2_r:
        with st.container(border=True):
            if not model_metrics or not model_metrics.get("models"):
                st.info("`models/model_metrics.json` not found — run training to populate model comparison.")
            else:
                mdf = pd.DataFrame(model_metrics["models"])
                melted = mdf.melt(
                    id_vars="name", value_vars=["mae", "rmse", "r2"],
                    var_name="Metric", value_name="Score",
                )
                melted["Metric"] = melted["Metric"].map({"mae": "MAE (↓)", "rmse": "RMSE (↓)", "r2": "R² (↑)"})
                fig4 = px.bar(
                    melted, x="Metric", y="Score", color="name", barmode="group", text_auto=".3f",
                    title="4. Model Performance Comparison (10-Fold CV)",
                    color_discrete_map=MODEL_COLORS,
                )
                fig4.update_layout(legend_title="", xaxis_title="")
                fig4.update_traces(textposition="outside")
                st.plotly_chart(style_plotly(fig4, 310, dark_mode), width="stretch", config=PLOTLY_CONFIG)
