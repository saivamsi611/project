"""
Phase 5: Feature Selection Using Mutual Information (MI)
Implements a leak-free, Joblib-compatible `DriverMISelector` that:
1. Computes Ross's mixed discrete/continuous Mutual Information scores using
   Scikit-learn's `mutual_info_regression` (ONLY on each CV training fold!).
2. Ranks all 12 effort drivers and selects the top K drivers.
3. Applies One-Hot Encoding and scaling ONLY to those selected K drivers.

Also runs a 10-fold CV sweep for K = 3..12 across Extra Trees, KNN, and MLP
to inspect how MAE, MSE, and RMSE change with K (just like Alsaadi & Saeedi, 2024).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

# Allow running both as `python src/feature_selection.py` and `from src.feature_selection import ...`
try:
    from src.preprocessing import (
        ALL_FEATURES,
        BINARY_FEATURES,
        NUMERIC_FEATURES,
        build_preprocessor,
        load_cleaned_dataset,
        split_features_target,
    )
except ImportError:
    from preprocessing import (
        ALL_FEATURES,
        BINARY_FEATURES,
        NUMERIC_FEATURES,
        build_preprocessor,
        load_cleaned_dataset,
        split_features_target,
    )

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"
MI_PLOT_PATH = REPORTS_DIR / "feature_selection_mi.png"
KSWEEP_PLOT_PATH = REPORTS_DIR / "feature_selection_k_sweep.png"
KSWEEP_CSV_PATH = REPORTS_DIR / "k_sweep_results.csv"
REPORT_MD_PATH = REPORTS_DIR / "feature_selection_report.md"


class DriverMISelector(BaseEstimator, TransformerMixin):
    """
    Leak-free driver-level Mutual Information selector + preprocessor.
    Always fit inside a CV fold / Pipeline so test-fold labels never leak into MI scores!
    """

    def __init__(self, k: int = 5, random_state: int = 42, n_neighbors: int = 3) -> None:
        self.k = k
        self.random_state = random_state
        self.n_neighbors = n_neighbors

    def fit(self, X: pd.DataFrame, y: pd.Series):
        X_df = X[ALL_FEATURES].copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=ALL_FEATURES)
        y_arr = np.asarray(y, dtype=float)

        # Build a temporary mixed discrete/continuous matrix strictly for MI scoring
        X_mi = pd.DataFrame(index=X_df.index)
        discrete_mask = []

        for col in ALL_FEATURES:
            if col in NUMERIC_FEATURES:
                imputer = SimpleImputer(strategy="median")
                X_mi[col] = imputer.fit_transform(X_df[[col]]).ravel()
                # Treat low-cardinality integers (Team members, Size, Complexity, Priority, Noftasks) as discrete
                discrete_mask.append(col != "Experience")
            elif col in BINARY_FEATURES:
                imputer = SimpleImputer(strategy="most_frequent")
                X_mi[col] = imputer.fit_transform(X_df[[col]]).ravel()
                discrete_mask.append(True)
            else:
                imputer = SimpleImputer(strategy="most_frequent")
                filled = imputer.fit_transform(X_df[[col]]).astype(str)
                enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
                X_mi[col] = enc.fit_transform(filled).ravel()
                discrete_mask.append(True)

        scores = mutual_info_regression(
            X_mi.to_numpy(dtype=float),
            y_arr,
            discrete_features=np.array(discrete_mask, dtype=bool),
            n_neighbors=self.n_neighbors,
            random_state=self.random_state,
        )

        self.mi_scores_ = pd.Series(scores, index=ALL_FEATURES).sort_values(ascending=False)
        k_clamped = max(1, min(self.k, len(ALL_FEATURES)))
        self.selected_features_ = self.mi_scores_.index[:k_clamped].tolist()
        self.preprocessor_ = build_preprocessor(self.selected_features_)
        self.preprocessor_.fit(X_df[self.selected_features_])
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X_df = X[ALL_FEATURES] if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=ALL_FEATURES)
        return self.preprocessor_.transform(X_df[self.selected_features_])

    def get_feature_names_out(self, input_features=None):
        return self.preprocessor_.get_feature_names_out()


def get_base_models(random_state: int = 42) -> dict[str, object]:
    """Return the three algorithms studied in Alsaadi & Saeedi (2024)."""
    return {
        "Extra Trees": ExtraTreesRegressor(n_estimators=200, random_state=random_state),
        "KNN": KNeighborsRegressor(n_neighbors=5),
        "MLP": MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=2000, random_state=random_state),
    }


def compute_cv_mi_summary(X: pd.DataFrame, y: pd.Series, cv: KFold, random_state: int = 42) -> pd.DataFrame:
    """Compute MI scores across every CV training fold (mean, std, top-5 selection frequency)."""
    fold_scores = []
    top5_counts = pd.Series(0, index=ALL_FEATURES, dtype=int)

    for train_idx, _ in cv.split(X):
        selector = DriverMISelector(k=5, random_state=random_state)
        selector.fit(X.iloc[train_idx], y.iloc[train_idx])
        fold_scores.append(selector.mi_scores_)
        for feat in selector.selected_features_:
            top5_counts[feat] += 1

    scores_df = pd.DataFrame(fold_scores)
    summary = pd.DataFrame(
        {
            "mean_mi": scores_df.mean(),
            "std_mi": scores_df.std(),
            "top5_freq": top5_counts,
        }
    ).sort_values(by="mean_mi", ascending=False)
    return summary


def run_k_sweep(X: pd.DataFrame, y: pd.Series, cv: KFold, random_state: int = 42) -> pd.DataFrame:
    """Evaluate K = 3..12 drivers for ET, KNN, and MLP using leak-free 10-fold CV."""
    rows = []
    scoring = {
        "mae": "neg_mean_absolute_error",
        "mse": "neg_mean_squared_error",
        "rmse": "neg_root_mean_squared_error",
    }

    for k in range(3, len(ALL_FEATURES) + 1):
        for model_name, model in get_base_models(random_state).items():
            pipe = Pipeline(
                steps=[
                    ("selector", DriverMISelector(k=k, random_state=random_state)),
                    ("model", model),
                ]
            )
            cv_res = cross_validate(pipe, X, y, cv=cv, scoring=scoring, n_jobs=1)
            rows.append(
                {
                    "model": model_name,
                    "k": k,
                    "mae": float(-cv_res["test_mae"].mean()),
                    "mse": float(-cv_res["test_mse"].mean()),
                    "rmse": float(-cv_res["test_rmse"].mean()),
                }
            )
    return pd.DataFrame(rows)


def plot_mi_ranking(mi_summary: pd.DataFrame) -> None:
    ordered = mi_summary.sort_values("mean_mi", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(
        ordered.index,
        ordered["mean_mi"],
        xerr=ordered["std_mi"],
        capsize=3,
        color="#0284c7",
        edgecolor="#0c4a6e",
        alpha=0.9,
    )
    ax.set_title("Mutual Information Scores Across 10 CV Training Folds (Mean ± Std)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mutual Information Score with Actual Effort")
    for idx, (val, std) in enumerate(zip(ordered["mean_mi"], ordered["std_mi"])):
        ax.text(val + std + 0.01, idx, f"{val:.3f}", va="center", fontsize=8.5)
    ax.set_xlim(0, (ordered["mean_mi"] + ordered["std_mi"]).max() * 1.18)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(MI_PLOT_PATH, dpi=150)
    plt.close(fig)


def plot_k_sweep(sweep_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = {"Extra Trees": "#16a34a", "KNN": "#2563eb", "MLP": "#ea580c"}
    markers = {"Extra Trees": "o", "KNN": "s", "MLP": "^"}

    for ax, metric, title in [
        (axes[0], "mae", "10-Fold CV MAE vs. Number of Selected Drivers (K)"),
        (axes[1], "rmse", "10-Fold CV RMSE vs. Number of Selected Drivers (K)"),
    ]:
        for model_name in ["Extra Trees", "KNN", "MLP"]:
            sub = sweep_df[sweep_df["model"] == model_name].sort_values("k")
            ax.plot(
                sub["k"],
                sub[metric],
                label=model_name,
                color=colors[model_name],
                marker=markers[model_name],
                linewidth=2,
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Number of Top MI Effort Drivers (K)")
        ax.set_ylabel(metric.upper())
        ax.set_xticks(range(3, 13))
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    fig.suptitle("Leak-Free Feature Selection Sweep (Lower Error Is Better)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(KSWEEP_PLOT_PATH, dpi=150)
    plt.close(fig)


def df_to_md(df: pd.DataFrame, index_name: str | None = None) -> str:
    temp = df.copy()
    if index_name is not None:
        temp.insert(0, index_name, temp.index)
    headers = [str(c) for c in temp.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in temp.itertuples(index=False, name=None):
        vals = [f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def write_report(mi_summary: pd.DataFrame, sweep_df: pd.DataFrame) -> int:
    # Determine overall best K by lowest mean normalized rank (MAE & RMSE averaged across the 3 models)
    avg_by_k = sweep_df.groupby("k")[["mae", "mse", "rmse"]].mean()
    best_k = int(avg_by_k["mae"].idxmin())

    mae_pivot = sweep_df.pivot(index="model", columns="k", values="mae")
    mse_pivot = sweep_df.pivot(index="model", columns="k", values="mse")
    rmse_pivot = sweep_df.pivot(index="model", columns="k", values="rmse")

    lines = [
        "# Phase 5: Feature Selection Report (Mutual Information)",
        "",
        "**Validation Protocol:** Leak-free **10-fold CV** (`KFold(n_splits=10, shuffle=True, random_state=42)`).  ",
        "In **every** fold, `DriverMISelector` computes Ross's mixed discrete/continuous Mutual Information, selects the top `K` effort drivers, and fits scaling + One-Hot Encoding **strictly on the training fold**.",
        "",
        "## 1. Mutual Information Ranking Across 10 Training Folds",
        "",
        df_to_md(mi_summary, index_name="Effort Driver"),
        "",
        "*(Note: `top5_freq` counts how many of the 10 training folds ranked that driver inside the top 5.)*",
        "",
        "## 2. 10-Fold CV MAE by K Features",
        "",
        df_to_md(mae_pivot, index_name="Model"),
        "",
        "## 3. 10-Fold CV MSE by K Features",
        "",
        df_to_md(mse_pivot, index_name="Model"),
        "",
        "## 4. 10-Fold CV RMSE by K Features",
        "",
        df_to_md(rmse_pivot, index_name="Model"),
        "",
        "## 5. Average Error Across the 3 Models by K",
        "",
        df_to_md(avg_by_k, index_name="K"),
        "",
        f"## 6. Recommended `K` for Modeling: **`K = {best_k}`**",
        "",
        f"- Selected strictly from **our own leak-free 10-fold CV results** (lowest average MAE across ET, KNN, and MLP: `{avg_by_k.loc[best_k, 'mae']:.3f}`, average RMSE: `{avg_by_k.loc[best_k, 'rmse']:.3f}`).",
        "- For comparison only, Alsaadi & Saeedi (2024) reported selecting `K = 5` (*Size, Complexity, relatedtechnologies, externalhardware, Experience*) on their original setup.",
        "",
        "## 7. Saved Outputs",
        "",
        "- `reports/feature_selection_mi.png` — MI ranking bar chart (mean ± std across 10 folds)",
        "- `reports/feature_selection_k_sweep.png` — MAE & RMSE vs. `K` chart",
        "- `reports/k_sweep_results.csv` — full numeric results table",
    ]
    REPORT_MD_PATH.write_text("\n".join(lines), encoding="utf-8")
    return best_k


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_cleaned_dataset()
    X, y = split_features_target(df)
    cv = KFold(n_splits=10, shuffle=True, random_state=42)

    print("Computing leak-free Mutual Information summary across 10 folds...")
    mi_summary = compute_cv_mi_summary(X, y, cv)
    print(mi_summary.round(3).to_string())

    print("\nRunning K = 3..12 sweep across Extra Trees, KNN, and MLP (10-fold CV)...")
    sweep_df = run_k_sweep(X, y, cv)
    sweep_df.to_csv(KSWEEP_CSV_PATH, index=False)

    plot_mi_ranking(mi_summary)
    plot_k_sweep(sweep_df)
    best_k = write_report(mi_summary, sweep_df)

    print("\nFEATURE SELECTION COMPLETE!")
    print(f"Best K (lowest mean MAE across ET/KNN/MLP): K = {best_k}")
    print("\nAverage metrics by K:")
    print(sweep_df.groupby("k")[["mae", "mse", "rmse"]].mean().round(3).to_string())
    print(f"\nReport saved to : {REPORT_MD_PATH}")
    print(f"CSV saved to    : {KSWEEP_CSV_PATH}")
    print(f"Plots saved to  : {MI_PLOT_PATH}, {KSWEEP_PLOT_PATH}")


if __name__ == "__main__":
    main()
