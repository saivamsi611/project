"""Page 5: Model Information (`ui/pages/model_info.py`) — Real Trained Algorithms & Metrics."""

import pandas as pd
import plotly.express as px
import streamlit as st

from ui.components import MODEL_COLORS, PLOTLY_CONFIG, render_architecture_flow, render_page_header, style_plotly

ALGO_DESCRIPTIONS = {
    "Extra Trees": {
        "title": "Extra Trees Regressor",
        "role": "Randomized decision-tree ensemble capturing non-linear interactions.",
        "params": "n_estimators=200, random_state=42",
    },
    "KNN": {
        "title": "K-Nearest Neighbors Regressor",
        "role": "Instance-based model averaging the 5 closest scaled historical stories.",
        "params": "n_neighbors=5 (Euclidean distance)",
    },
    "MLP": {
        "title": "Multi-Layer Perceptron Regressor",
        "role": "Feed-forward neural network learning smooth feature combinations.",
        "params": "hidden_layer_sizes=(64, 32), max_iter=2000",
    },
    "Voting Ensemble": {
        "title": "Voting Regressor (Ensemble)",
        "role": "Combines Extra Trees, KNN, and MLP predictions for lower variance.",
        "params": "Equal-weight average: (ET + KNN + MLP) / 3",
    },
}


def render(metadata: dict, model_metrics: dict | None, reports: dict, dark_mode: bool) -> None:
    render_page_header(
        "Model Information",
        "Architecture, hyperparameters, dataset schema, and genuine 10-fold CV metrics loaded strictly from `models/model_metrics.json`.",
    )

    render_architecture_flow()
    st.write("")

    metrics_by_name = {}
    if model_metrics and model_metrics.get("models"):
        metrics_by_name = {m["name"]: m for m in model_metrics["models"]}

    order = ["Extra Trees", "KNN", "MLP", "Voting Ensemble"]
    r1, r2 = st.columns(2)
    r3, r4 = st.columns(2)
    for col, key in zip([r1, r2, r3, r4], order):
        info = ALGO_DESCRIPTIONS[key]
        m = metrics_by_name.get(key)
        with col:
            with st.container(border=True):
                st.markdown(f"**{info['title']}**")
                st.caption(info["role"])
                st.code(info["params"], language="text")
                if m:
                    m1, m2, m3 = st.columns(3)
                    m1.metric("MAE", f"{m['mae']:.3f}")
                    m2.metric("RMSE", f"{m['rmse']:.3f}")
                    m3.metric("R²", f"{m['r2']:.3f}")
                else:
                    st.info("Not yet evaluated — run training.")
        if col in (r1, r2):
            pass

    st.write("")
    if metrics_by_name:
        with st.container(border=True):
            mdf = pd.DataFrame(model_metrics["models"])
            melted = mdf.melt(id_vars="name", value_vars=["mae", "mse", "rmse"], var_name="Metric", value_name="Error")
            melted["Metric"] = melted["Metric"].str.upper()
            fig = px.bar(
                melted, x="Metric", y="Error", color="name", barmode="group", text_auto=".3f",
                title="Real 10-Fold Cross-Validation Error Comparison (Lower Is Better)",
                color_discrete_map=MODEL_COLORS,
            )
            fig.update_layout(legend_title="", xaxis_title="")
            fig.update_traces(textposition="outside")
            st.plotly_chart(style_plotly(fig, 340, dark_mode), width="stretch", config=PLOTLY_CONFIG)

    if model_metrics and model_metrics.get("weighted_comparison"):
        with st.container(border=True):
            st.markdown("**Bonus Experiment: Equal vs. Weighted Voting Regressor (10-Fold CV)**")
            wdf = pd.DataFrame(model_metrics["weighted_comparison"])[
                ["strategy", "mae_mean", "mae_std", "mse_mean", "rmse_mean", "oof_mae", "oof_rmse"]
            ].rename(
                columns={
                    "strategy": "Strategy", "mae_mean": "MAE Mean", "mae_std": "MAE Std",
                    "mse_mean": "MSE Mean", "rmse_mean": "RMSE Mean",
                    "oof_mae": "OOF MAE", "oof_rmse": "OOF RMSE",
                }
            )
            st.dataframe(
                wdf.style.format({c: "{:.3f}" for c in wdf.columns if c != "Strategy"}),
                width="stretch", hide_index=True,
            )

    with st.container(border=True):
        st.markdown("**Active Pipeline Metadata & Dataset Schema**")
        st.write(
            f"Cleaned training rows: **{metadata.get('training_rows', 134)}** · "
            f"Input drivers: **12** · Top MI selected (**K={metadata.get('k_selected', 5)}**): "
            + ", ".join(f"`{f}`" for f in metadata.get("selected_features", []))
        )
        if "dataset" in reports:
            df = reports["dataset"]
            schema_df = pd.DataFrame(
                [{"Column": c, "Dtype": str(df[c].dtype), "Unique Values": int(df[c].nunique()), "Missing": int(df[c].isna().sum())} for c in df.columns]
            )
            st.dataframe(schema_df, width="stretch", hide_index=True)
