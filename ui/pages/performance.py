"""Page 3: Model Performance (Clean Minimal Layout — Real 10-Fold CV Metrics Only)."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ui.components import MODEL_COLORS, PLOTLY_CONFIG, render_page_header, style_plotly

DISPLAY_NAME_MAP = {
    "Extra Trees": "Extra Trees Regressor",
    "KNN": "K-Nearest Neighbors Regressor",
    "MLP": "Multi-Layer Perceptron Regressor",
    "Voting Ensemble": "Voting Regressor (Ensemble)",
}


def render(metadata: dict, reports: dict) -> None:
    render_page_header(
        "Model Performance",
        "Real metrics calculated via leak-free 10-fold cross-validation on our trained models (lower error is better).",
    )

    if "metrics" not in reports:
        st.error("Evaluation CSV not found. Run `.\\.venv311\\Scripts\\python.exe src\\ensemble.py` first.")
        return

    metrics_df = reports["metrics"].copy()
    ens_match = metrics_df[metrics_df["model"] == "Voting Ensemble"]
    if ens_match.empty:
        st.error("Voting Ensemble metrics are missing from the CSV.")
        return
    ens_row = ens_match.iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ensemble MAE", f"{ens_row['mae_mean']:.3f}", f"± {ens_row['mae_std']:.3f}", delta_color="off", border=True)
    c2.metric("Ensemble MSE", f"{ens_row['mse_mean']:.3f}", f"± {ens_row['mse_std']:.3f}", delta_color="off", border=True)
    c3.metric("Ensemble RMSE", f"{ens_row['rmse_mean']:.3f}", f"± {ens_row['rmse_std']:.3f}", delta_color="off", border=True)
    if "oof" in reports:
        oof = reports["oof"]
        exact_pct = float(np.mean(np.rint(oof["Voting Ensemble"]) == oof["actual_effort"]) * 100)
        c4.metric("Exact Rounded Match", f"{exact_pct:.1f}%", border=True)
    else:
        c4.metric("Validation", "10-Fold CV", border=True)

    st.write("")
    tab_cmp, tab_scatter, tab_mi = st.tabs(["Comparison", "Actual vs. Predicted", "Feature Selection (MI)"])

    with tab_cmp:
        table_df = metrics_df[
            ["model", "mae_mean", "mae_std", "mse_mean", "mse_std", "rmse_mean", "rmse_std", "oof_mae", "oof_rmse"]
        ].copy()
        table_df["model"] = table_df["model"].map(lambda m: DISPLAY_NAME_MAP.get(m, m))
        table_df = table_df.rename(
            columns={
                "model": "Model",
                "mae_mean": "MAE Mean",
                "mae_std": "MAE Std",
                "mse_mean": "MSE Mean",
                "mse_std": "MSE Std",
                "rmse_mean": "RMSE Mean",
                "rmse_std": "RMSE Std",
                "oof_mae": "OOF MAE",
                "oof_rmse": "OOF RMSE",
            }
        )
        st.dataframe(
            table_df.style.format({c: "{:.3f}" for c in table_df.columns if c != "Model"}),
            width="stretch",
            hide_index=True,
        )

        melted = metrics_df.melt(
            id_vars="model",
            value_vars=["mae_mean", "mse_mean", "rmse_mean"],
            var_name="Metric",
            value_name="Error",
        )
        melted["Metric"] = melted["Metric"].map({"mae_mean": "MAE", "mse_mean": "MSE", "rmse_mean": "RMSE"})
        fig_bars = px.bar(
            melted,
            x="Metric",
            y="Error",
            color="model",
            barmode="group",
            text_auto=".3f",
            title="MAE, MSE & RMSE Comparison (10-Fold CV)",
            color_discrete_map=MODEL_COLORS,
        )
        fig_bars.update_layout(legend_title="", xaxis_title="")
        fig_bars.update_traces(textposition="outside")
        st.plotly_chart(style_plotly(fig_bars, height=390), width="stretch", config=PLOTLY_CONFIG)

        st.caption(
            "Note: On 134 deduplicated records, the equal-weight Voting Ensemble beats KNN across all metrics, "
            "cuts Extra Trees MSE by 27.4%, and has the lowest fold-to-fold MSE/RMSE variance. "
            "MLP alone is slightly lower on mean MAE (0.769 vs. 0.783) because KNN pulls down rare 21-SP stories."
        )

    with tab_scatter:
        if "oof" not in reports:
            st.warning("Out-of-fold predictions CSV not found.")
        else:
            oof_df = reports["oof"]
            chosen = st.selectbox(
                "Model to inspect",
                options=["Voting Ensemble", "MLP", "Extra Trees", "KNN"],
                format_func=lambda m: DISPLAY_NAME_MAP.get(m, m),
            )
            max_axis = float(max(oof_df["actual_effort"].max(), oof_df[chosen].max())) + 1.0
            fig_sc = px.scatter(
                oof_df,
                x="actual_effort",
                y=chosen,
                opacity=0.82,
                color_discrete_sequence=[MODEL_COLORS[chosen]],
                labels={"actual_effort": "Actual Story Points", chosen: f"Predicted SP ({chosen})"},
                title=f"{DISPLAY_NAME_MAP.get(chosen, chosen)} — Out-of-Fold Actual vs. Predicted (n = {len(oof_df)})",
            )
            fig_sc.update_traces(marker=dict(size=9, line=dict(width=1, color="white")))
            fig_sc.add_trace(
                go.Scatter(
                    x=[0, max_axis],
                    y=[0, max_axis],
                    mode="lines",
                    name="Ideal (y = x)",
                    line=dict(color="#0A1F44", dash="dash", width=1.5),
                )
            )
            st.plotly_chart(style_plotly(fig_sc, height=410), width="stretch", config=PLOTLY_CONFIG)

    with tab_mi:
        col_l, col_r = st.columns(2, gap="large")
        with col_l:
            if "ksweep" in reports:
                ks = reports["ksweep"]
                fig_k = px.line(
                    ks,
                    x="k",
                    y="mae",
                    color="model",
                    markers=True,
                    color_discrete_map=MODEL_COLORS,
                    title="MAE vs. Top-K MI Drivers (K = 3..12)",
                    labels={"k": "Number of Drivers (K)", "mae": "MAE", "model": ""},
                )
                fig_k.update_xaxes(dtick=1)
                fig_k.add_vline(x=5, line_dash="dot", line_color="#0A1F44", annotation_text="Best K=5")
                st.plotly_chart(style_plotly(fig_k, height=360), width="stretch", config=PLOTLY_CONFIG)
        with col_r:
            mi_items = sorted(metadata["mi_scores_full_fit"].items(), key=lambda x: x[1])
            mi_df = pd.DataFrame(mi_items, columns=["Driver", "MI Score"])
            mi_df["Selected"] = mi_df["Driver"].apply(
                lambda d: "Top-5 Selected" if d in metadata["selected_features"] else "Not Selected"
            )
            fig_mi = px.bar(
                mi_df,
                x="MI Score",
                y="Driver",
                color="Selected",
                orientation="h",
                title="Mutual Information Ranking (Full-Data Fit)",
                color_discrete_map={"Top-5 Selected": "#C9A227", "Not Selected": "#CBD5E1"},
            )
            fig_mi.update_layout(legend_title="", yaxis_title="")
            st.plotly_chart(style_plotly(fig_mi, height=360), width="stretch", config=PLOTLY_CONFIG)

