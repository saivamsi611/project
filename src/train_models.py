"""
Phase 6: Individual Machine Learning Models
Trains and evaluates the three base regressors from Alsaadi & Saeedi (2024):
1. Extra Trees Regressor (ET)
2. K-Nearest Neighbors Regressor (KNN)
3. Multi-Layer Perceptron Regressor (MLP)

Uses leak-free 10-fold CV with DriverMISelector(k=5) fitted strictly inside each fold.
"""

from pathlib import Path
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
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
except ImportError:
    from evaluation import (
        df_to_markdown,
        evaluate_pipeline_cv,
        plot_actual_vs_predicted,
        plot_model_comparison_bars,
    )
    from feature_selection import DriverMISelector
    from preprocessing import load_cleaned_dataset, split_features_target

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
BEST_K = 5
RANDOM_STATE = 42


def build_individual_pipelines(k: int = BEST_K, random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Construct leak-free Pipelines pairing DriverMISelector(k) with each regressor."""
    return {
        "Extra Trees": Pipeline(
            steps=[
                ("selector", DriverMISelector(k=k, random_state=random_state)),
                ("model", ExtraTreesRegressor(n_estimators=200, random_state=random_state)),
            ]
        ),
        "KNN": Pipeline(
            steps=[
                ("selector", DriverMISelector(k=k, random_state=random_state)),
                ("model", KNeighborsRegressor(n_neighbors=5)),
            ]
        ),
        "MLP": Pipeline(
            steps=[
                ("selector", DriverMISelector(k=k, random_state=random_state)),
                ("model", MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=2000, random_state=random_state)),
            ]
        ),
    }


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_cleaned_dataset()
    X, y = split_features_target(df)
    cv = KFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)

    rows = []
    oof_preds = {}
    for name, pipe in build_individual_pipelines().items():
        summary, oof = evaluate_pipeline_cv(pipe, X, y, cv)
        oof_preds[name] = oof
        rows.append({"model": name, **summary})

    results_df = pd.DataFrame(rows).sort_values("mae_mean").reset_index(drop=True)
    csv_path = REPORTS_DIR / "individual_models_metrics.csv"
    results_df.to_csv(csv_path, index=False)

    pred_plot_path = REPORTS_DIR / "individual_models_predictions.png"
    bar_plot_path = REPORTS_DIR / "individual_models_comparison.png"
    plot_actual_vs_predicted(
        y.to_numpy(),
        oof_preds,
        pred_plot_path,
        title="Individual Models — Out-of-Fold Actual vs. Predicted Effort (K=5, 10-Fold CV)",
    )
    plot_model_comparison_bars(
        results_df,
        bar_plot_path,
        title="Individual Models — 10-Fold CV Error Comparison (K=5, Lower Is Better)",
    )

    md_lines = [
        "# Phase 6: Individual ML Models Evaluation Report",
        "",
        f"**Dataset:** `dataset/processed/cleaned_effort_dataset.csv` (`{len(df)}` unique user stories)  ",
        f"**Feature Selection:** Leak-free `DriverMISelector(k={BEST_K})` inside every fold  ",
        "**Cross-Validation:** `KFold(n_splits=10, shuffle=True, random_state=42)`",
        "",
        "## 1. Performance Summary (Our Genuine 10-Fold CV Results)",
        "",
        df_to_markdown(
            results_df[["model", "mae_mean", "mae_std", "mse_mean", "mse_std", "rmse_mean", "rmse_std", "oof_mae", "oof_rmse"]]
        ),
        "",
        "## 2. Interpretation",
        "",
        "- **Extra Trees (ET):** Ensemble of randomized decision trees; handles non-linear feature interactions well on small datasets.",
        "- **KNN:** Predicts effort by averaging the 5 closest historical stories in scaled feature space; sensitive to rare high-effort stories (`13`, `21` SP).",
        "- **MLP:** Feed-forward neural network (`64 → 32` hidden units) operating on standardized features + One-Hot categories.",
        "",
        "## 3. Saved Artifacts",
        "",
        "- `reports/individual_models_metrics.csv`",
        "- `reports/individual_models_predictions.png`",
        "- `reports/individual_models_comparison.png`",
    ]
    report_path = REPORTS_DIR / "individual_models_report.md"
    report_path.write_text("\n".join(md_lines), encoding="utf-8")

    print("=" * 72)
    print("PHASE 6 — INDIVIDUAL MODELS (10-FOLD CV, K=5, LEAK-FREE)")
    print("=" * 72)
    print(results_df[["model", "mae_mean", "mse_mean", "rmse_mean", "oof_mae", "oof_rmse"]].round(3).to_string(index=False))
    print(f"\nSaved metrics : {csv_path}")
    print(f"Saved report  : {report_path}")
    print(f"Saved plots   : {pred_plot_path}, {bar_plot_path}")


if __name__ == "__main__":
    main()
