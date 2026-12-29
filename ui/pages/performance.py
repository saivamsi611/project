"""Page 4: Model Performance — Individual, Equal vs. Weighted Ensemble & MI Charts."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ui.components import MODEL_COLORS, PLOTLY_CONFIG, render_kpi, render_page_header, render_section_title, style_plotly

DISPLAY_NAME_MAP = {
    "Extra Trees": "Extra Trees Regressor",
    "KNN": "K-Nearest Neighbors Regressor",
    "MLP": "Multi-Layer Perceptron Regressor",
    "Voting Ensemble": "Voting Regressor (Ensemble)",
}


def render(metadata: dict, reports: dict) -> None:
    render_page_header(
        "Model Performance",
        "Genuine 10-fold CV metrics across individual models, equal-weight Voting Ensemble, and weighted ensemble experiments.",
    )

    if "metrics" not in reports:
        st.error("Evaluation CSV not found. Run `.\\.venv311\\Scripts\\python.exe src\\ensemble.py` first.")
        return

    metrics_df = reports["metrics"].copy()
    ens_row = metrics_df[metrics_df["model"] == "Voting Ensemble"].iloc[0]

    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        render_kpi("Ensemble MAE", f"{ens_row['mae_mean']:.3f}", f"± {ens_row['mae_std']:.3f} SP", "indigo")
    with c2:
        render_kpi("Ensemble MSE", f"{ens_row['mse_mean']:.3f}", f"Lowest std: ± {ens_row['mse_std']:.3f}", "accent")
    with c3:
        render_kpi("Ensemble RMSE", f"{ens_row['rmse_mean']:.3f}", f"Lowest std: ± {ens_row['rmse_std']:.3f}", "emerald")
    with c4:
        if "oof" in reports:
            oof = reports["oof"]
            exact_pct = float(np.mean(np.rint(oof["Voting Ensemble"]) == oof["actual_effort"]) * 100)
            render_kpi("Exact Rounded Match", f"{exact_pct:.1f}%", f"n = {len(oof)} OOF stories", "amber")
        else:
            render_kpi("Validation", "10-Fold CV", "Leak-free", "amber")

    st.write("")
    tab_cmp, tab_weighted, tab_scatter, tab_mi = st.tabs(
        ["📊 Model Comparison", "⚖️ Equal vs. Weighted Ensemble", "🎯 Actual vs. Predicted", "🧠 Feature Selection (MI)"]
    )

    with tab_cmp:
        render_section_title("MAE, MSE & RMSE (10-Fold CV, K = 5)")
        table_df = metrics_df[
            ["model", "mae_mean", "mae_std", "mse_mean", "mse_std", "rmse_mean", "rmse_std", "oof_mae", "oof_rmse"]
        ].copy()
        table_df["model"] = table_df["model"].map(lambda m: DISPLAY_NAME_MAP.get(m, m))
        table_df = table_df.rename(
            columns={
                "model": "Model", "mae_mean": "MAE Mean", "mae_std": "MAE Std",
                "mse_mean": "MSE Mean", "mse_std": "MSE Std",
                "rmse_mean": "RMSE Mean", "rmse_std": "RMSE Std",
                "oof_mae": "OOF MAE", "oof_rmse": "OOF RMSE",
            }
        )
        st.dataframe(
            table_df.style.format({c: "{:.3f}" for c in table_df.columns if c != "Model"}),
            width="stretch", hide_index=True,
        )

        melted = metrics_df.melt(
            id_vars="model", value_vars=["mae_mean", "mse_mean", "rmse_mean"],
            var_name="Metric", value_name="Error",
        )
        melted["Metric"] = melted["Metric"].map({"mae_mean": "MAE", "mse_mean": "MSE", "rmse_mean": "RMSE"})
        fig_bars = px.bar(
            melted, x="Metric", y="Error", color="model", barmode="group", text_auto=".3f",
            title="10-Fold CV Error Comparison (Lower Is Better)", color_discrete_map=MODEL_COLORS,
        )
        fig_bars.update_layout(legend_title="", xaxis_title="")
        fig_bars.update_traces(textposition="outside")
        st.plotly_chart(style_plotly(fig_bars, height=390), width="stretch", config=PLOTLY_CONFIG)

    with tab_weighted:
        render_section_title("Equal-Weight vs. Weighted Voting Regressor (Real 10-Fold CV)")
        if "weighted_metrics" not in reports:
            st.info(
                "Run `.\\.venv311\\Scripts\\python.exe -m src.weighted_ensemble` to generate the "
                "genuine Equal vs. Weighted Voting comparison."
            )
        else:
            w_df = reports["weighted_metrics"].copy()
            selected_strategies = st.multiselect(
                "Strategies to compare",
                options=w_df["strategy"].tolist(),
                default=w_df["strategy"].tolist(),
            )
            filtered = w_df[w_df["strategy"].isin(selected_strategies)] if selected_strategies else w_df

            show_cols = ["strategy", "mae_mean", "mae_std", "mse_mean", "rmse_mean", "oof_mae", "oof_rmse"]
            w_show = filtered[show_cols].rename(
                columns={
                    "strategy": "Ensemble Strategy", "mae_mean": "MAE Mean", "mae_std": "MAE Std",
                    "mse_mean": "MSE Mean", "rmse_mean": "RMSE Mean",
                    "oof_mae": "OOF MAE", "oof_rmse": "OOF RMSE",
                }
            )
            st.dataframe(
                w_show.style.format({c: "{:.3f}" for c in w_show.columns if c != "Ensemble Strategy"}),
                width="stretch", hide_index=True,
            )

            wmelt = filtered.melt(
                id_vars="strategy", value_vars=["mae_mean", "mse_mean", "rmse_mean"],
                var_name="Metric", value_name="Error",
            )
            wmelt["Metric"] = wmelt["Metric"].map({"mae_mean": "MAE", "mse_mean": "MSE", "rmse_mean": "RMSE"})
            fig_w = px.bar(
                wmelt, x="Metric", y="Error", color="strategy", barmode="group", text_auto=".3f",
                title="Equal vs. Weighted Voting Ensemble (Lower Is Better)", color_discrete_map=MODEL_COLORS,
            )
            fig_w.update_layout(legend_title="", xaxis_title="")
            fig_w.update_traces(textposition="outside")
            st.plotly_chart(style_plotly(fig_w, height=390), width="stretch", config=PLOTLY_CONFIG)

            st.markdown(
                """
                <div class="soft-note">
                    <strong>How Adaptive In-Fold Weighting works:</strong> Inside every outer CV training fold,
                    an internal 5-fold CV computes inverse-RMSE² weights strictly on the training split (zero leakage!),
                    automatically giving lower weight to weaker estimators like KNN on rare large stories.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with tab_scatter:
        if "oof" in reports:
            oof_df = reports["oof"]
            chosen = st.selectbox(
                "Model to inspect",
                options=["Voting Ensemble", "MLP", "Extra Trees", "KNN"],
                format_func=lambda m: DISPLAY_NAME_MAP.get(m, m),
            )
            max_axis = float(max(oof_df["actual_effort"].max(), oof_df[chosen].max())) + 1.0
            fig_sc = px.scatter(
                oof_df, x="actual_effort", y=chosen, opacity=0.82,
                color_discrete_sequence=[MODEL_COLORS[chosen]],
                labels={"actual_effort": "Actual Story Points", chosen: f"Predicted SP ({chosen})"},
                title=f"{DISPLAY_NAME_MAP.get(chosen, chosen)} — Out-of-Fold Actual vs. Predicted (n = {len(oof_df)})",
            )
            fig_sc.update_traces(marker=dict(size=9, line=dict(width=1, color="white")))
            fig_sc.add_trace(
                go.Scatter(
                    x=[0, max_axis], y=[0, max_axis], mode="lines", name="Ideal (y = x)",
                    line=dict(color="#0F172A", dash="dash", width=1.6),
                )
            )
            st.plotly_chart(style_plotly(fig_sc, height=410), width="stretch", config=PLOTLY_CONFIG)

    with tab_mi:
        col_l, col_r = st.columns(2, gap="large")
        with col_l:
            if "ksweep" in reports:
                ks = reports["ksweep"]
                fig_k = px.line(
                    ks, x="k", y="mae", color="model", markers=True,
                    color_discrete_map=MODEL_COLORS,
                    title="MAE vs. Top-K MI Drivers (K = 3..12)",
                    labels={"k": "Number of Drivers (K)", "mae": "MAE", "model": ""},
                )
                fig_k.update_xaxes(dtick=1)
                fig_k.add_vline(x=5, line_dash="dot", line_color="#0F172A", annotation_text="Best K=5")
                st.plotly_chart(style_plotly(fig_k, height=360), width="stretch", config=PLOTLY_CONFIG)
        with col_r:
            mi_items = sorted(metadata["mi_scores_full_fit"].items(), key=lambda x: x[1])
            mi_df = pd.DataFrame(mi_items, columns=["Driver", "MI Score"])
            mi_df["Selected"] = mi_df["Driver"].apply(
                lambda d: "Top-5 Selected" if d in metadata["selected_features"] else "Not Selected"
            )
            fig_mi = px.bar(
                mi_df, x="MI Score", y="Driver", color="Selected", orientation="h",
                title="Mutual Information Ranking (Full-Data Fit)",
                color_discrete_map={"Top-5 Selected": "#2563EB", "Not Selected": "#CBD5E1"},
            )
            fig_mi.update_layout(legend_title="", yaxis_title="")
            st.plotly_chart(style_plotly(fig_mi, height=360), width="stretch", config=PLOTLY_CONFIG)
