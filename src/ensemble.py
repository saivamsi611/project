"""
Phase 7: Ensemble Voting Regressor
Combines Extra Trees (ET), K-Nearest Neighbors (KNN), and Multi-Layer Perceptron (MLP)
using an equal-weight VotingRegressor (EE = Effort / 3, matching Fig. 3 of Alsaadi & Saeedi, 2024).

Evaluates all three individual models and the ensemble under the exact same
leak-free 10-fold cross-validation protocol (preprocessing + MI inside every fold).
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, VotingRegressor
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline

try:
    from src.evaluation import (
        df_to_markdown,
        evaluate_pipeline_cv,
        plot_actual_vs_predicted,
        plot_model_comparison_bars,
    )
    from src.feature_selection import DriverMISelector
    from src.preprocessing import load_cleaned_dataset, split_features_target
    from src.train_models import BEST_K, RANDOM_STATE, build_individual_pipelines
except ImportError:
    from evaluation import (
        df_to_markdown,
        evaluate_pipeline_cv,
        plot_actual_vs_predicted,
        plot_model_comparison_bars,
    )
    from feature_selection import DriverMISelector
    from preprocessing import load_cleaned_dataset, split_features_target
    from train_models import BEST_K, RANDOM_STATE, build_individual_pipelines

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"


def build_ensemble_pipeline(k: int = BEST_K, random_state: int = RANDOM_STATE) -> Pipeline:
    """Build the leak-free DriverMISelector(k) + equal-weight VotingRegressor(ET, KNN, MLP)."""
    voting = VotingRegressor(
        estimators=[
            ("et", ExtraTreesRegressor(n_estimators=200, random_state=random_state)),
            ("knn", KNeighborsRegressor(n_neighbors=5)),
            ("mlp", MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=2000, random_state=random_state)),
        ]
    )
    return Pipeline(
        steps=[
            ("selector", DriverMISelector(k=k, random_state=random_state)),
            ("model", voting),
        ]
    )


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_cleaned_dataset()
    X, y = split_features_target(df)
    cv = KFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)

    pipelines = build_individual_pipelines(k=BEST_K, random_state=RANDOM_STATE)
    pipelines["Voting Ensemble"] = build_ensemble_pipeline(k=BEST_K, random_state=RANDOM_STATE)

    rows = []
    oof_preds = {}
    for name, pipe in pipelines.items():
        summary, oof = evaluate_pipeline_cv(pipe, X, y, cv)
        oof_preds[name] = oof
        rows.append({"model": name, **summary})

    results_df = pd.DataFrame(rows).sort_values("mae_mean").reset_index(drop=True)
    metrics_csv = REPORTS_DIR / "ensemble_comparison_metrics.csv"
    results_df.to_csv(metrics_csv, index=False)

    # Save out-of-fold predictions for interactive Plotly charts in Streamlit
    oof_df = pd.DataFrame({"actual_effort": y.to_numpy()})
    for name, preds in oof_preds.items():
        oof_df[name] = preds
    oof_csv = REPORTS_DIR / "ensemble_oof_predictions.csv"
    oof_df.to_csv(oof_csv, index=False)

    pred_plot = REPORTS_DIR / "ensemble_predictions.png"
    bar_plot = REPORTS_DIR / "ensemble_comparison_bars.png"
    plot_actual_vs_predicted(
        y.to_numpy(),
        oof_preds,
        pred_plot,
        title="Individual Models vs. Ensemble Voting Regressor (K=5, 10-Fold CV)",
    )
    plot_model_comparison_bars(
        results_df,
        bar_plot,
        title="Individual Models vs. Ensemble — 10-Fold CV Error Comparison (Lower Is Better)",
    )

    # Honest comparison text generated strictly from real computed metrics
    ens_row = results_df[results_df["model"] == "Voting Ensemble"].iloc[0]
    best_mae_row = results_df.sort_values("mae_mean").iloc[0]
    best_rmse_row = results_df.sort_values("rmse_mean").iloc[0]

    # Also compute error distribution (% underestimated, within 0.5 SP, overestimated)
    rounded_ens = np.rint(oof_preds["Voting Ensemble"])
    y_arr = y.to_numpy(dtype=float)
    pct_exact = float(np.mean(rounded_ens == y_arr) * 100)
    pct_under = float(np.mean(rounded_ens < y_arr) * 100)
    pct_over = float(np.mean(rounded_ens > y_arr) * 100)

    md_lines = [
        "# Phase 7: Ensemble Voting Regressor Evaluation Report",
        "",
        f"**Dataset:** `dataset/processed/cleaned_effort_dataset.csv` (`{len(df)}` unique user stories)  ",
        f"**Feature Selection:** Leak-free `DriverMISelector(k={BEST_K})` inside every CV training fold  ",
        "**Ensemble Strategy:** Equal-weight `VotingRegressor` combining Extra Trees, KNN, and MLP (`EE = (ET + KNN + MLP) / 3`)  ",
        "**Cross-Validation:** `KFold(n_splits=10, shuffle=True, random_state=42)`",
        "",
        "## 1. Our Genuine 10-Fold CV Results (Individual vs. Ensemble)",
        "",
        df_to_markdown(
            results_df[["model", "mae_mean", "mae_std", "mse_mean", "mse_std", "rmse_mean", "rmse_std", "oof_mae", "oof_rmse"]]
        ),
        "",
        "## 2. Key Honest Observations",
        "",
        f"- **Lowest Mean MAE:** `{best_mae_row['model']}` (`{best_mae_row['mae_mean']:.3f}` ± `{best_mae_row['mae_std']:.3f}`)",
        f"- **Lowest Mean RMSE:** `{best_rmse_row['model']}` (`{best_rmse_row['rmse_mean']:.3f}` ± `{best_rmse_row['rmse_std']:.3f}`)",
        f"- **Voting Ensemble:** MAE = `{ens_row['mae_mean']:.3f}` (± `{ens_row['mae_std']:.3f}`), MSE = `{ens_row['mse_mean']:.3f}` (± `{ens_row['mse_std']:.3f}`), RMSE = `{ens_row['rmse_mean']:.3f}` (± `{ens_row['rmse_std']:.3f}`)",
        f"- **Rounded Voting Ensemble Error Breakdown (OOF, n={len(y_arr)}):** Exact match = `{pct_exact:.1f}%`, Underestimated = `{pct_under:.1f}%`, Overestimated = `{pct_over:.1f}%`.",
        "",
        "## 3. Published Reference Benchmark (For Context Only — Different Setup)",
        "",
        "> **Do not confuse with our results above.** Alsaadi & Saeedi (2024) reported in Table 7 on their 140-story experimental setup (without our StandardScaler + strict in-fold MI pipeline):",
        "> - ET: MAE `0.79`, MSE `1.84`, RMSE `1.34`",
        "> - MLP: MAE `0.87`, MSE `1.86`, RMSE `1.35`",
        "> - KNN: MAE `0.93`, MSE `2.85`, RMSE `1.67`",
        "> - Voting Ensemble (ET, KNN, MLP): MAE `0.78`, MSE `1.62`, RMSE `1.15`",
        "",
        "Differences arise from genuine methodological differences: `134` deduplicated records vs. `140` described in the paper, strict in-fold `DriverMISelector` + `StandardScaler` preventing data leakage, exact random fold splits, and library hyperparameters/versions.",
        "",
        "## 4. Saved Outputs",
        "",
        "- `reports/ensemble_comparison_metrics.csv`",
        "- `reports/ensemble_oof_predictions.csv`",
        "- `reports/ensemble_predictions.png`",
        "- `reports/ensemble_comparison_bars.png`",
    ]
    report_md = REPORTS_DIR / "ensemble_report.md"
    report_md.write_text("\n".join(md_lines), encoding="utf-8")

    print("=" * 76)
    print("PHASE 7 — ENSEMBLE VS. INDIVIDUAL MODELS (10-FOLD CV, K=5, LEAK-FREE)")
    print("=" * 76)
    print(results_df[["model", "mae_mean", "mse_mean", "rmse_mean", "oof_mae", "oof_rmse"]].round(3).to_string(index=False))
    print(f"\nRounded Ensemble OOF breakdown: exact={pct_exact:.1f}%, under={pct_under:.1f}%, over={pct_over:.1f}%")
    print(f"\nSaved metrics : {metrics_csv}")
    print(f"Saved OOF CSV : {oof_csv}")
    print(f"Saved report  : {report_md}")
    print(f"Saved plots   : {pred_plot}, {bar_plot}")


if __name__ == "__main__":
    main()
