"""
Shared Evaluation Utilities (Phase 6 & Phase 7)
Provides MAE, MSE, RMSE calculation, leak-free K-fold out-of-fold evaluation,
nearest-Fibonacci mapping (for Scrum sprint usability), and plotting helpers.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold

FIBONACCI_SCALE = [1, 2, 3, 5, 8, 13, 21]


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, MSE, and RMSE (lower is better for all three)."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    mse = float(mean_squared_error(y_t, y_p))
    return {
        "mae": float(mean_absolute_error(y_t, y_p)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
    }


def nearest_fibonacci(value: float) -> int:
    """Snap a continuous predicted effort value to the nearest Scrum Fibonacci Story Point."""
    return min(FIBONACCI_SCALE, key=lambda sp: abs(sp - value))


def evaluate_pipeline_cv(
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv: KFold,
) -> Tuple[Dict[str, float], np.ndarray]:
    """
    Run leak-free K-fold cross-validation by cloning and fitting `pipeline`
    ONLY on each training fold. Returns fold-averaged metrics (+ std) and
    pooled out-of-fold (OOF) predictions aligned with X/y.
    """
    y_arr = np.asarray(y, dtype=float)
    oof_preds = np.zeros(len(y_arr), dtype=float)
    fold_maes: List[float] = []
    fold_mses: List[float] = []
    fold_rmses: List[float] = []

    for train_idx, test_idx in cv.split(X):
        model_clone = clone(pipeline)
        model_clone.fit(X.iloc[train_idx], y_arr[train_idx])
        preds = model_clone.predict(X.iloc[test_idx])
        oof_preds[test_idx] = preds

        m = regression_metrics(y_arr[test_idx], preds)
        fold_maes.append(m["mae"])
        fold_mses.append(m["mse"])
        fold_rmses.append(m["rmse"])

    pooled = regression_metrics(y_arr, oof_preds)
    summary = {
        "mae_mean": float(np.mean(fold_maes)),
        "mae_std": float(np.std(fold_maes)),
        "mse_mean": float(np.mean(fold_mses)),
        "mse_std": float(np.std(fold_mses)),
        "rmse_mean": float(np.mean(fold_rmses)),
        "rmse_std": float(np.std(fold_rmses)),
        "oof_mae": pooled["mae"],
        "oof_mse": pooled["mse"],
        "oof_rmse": pooled["rmse"],
    }
    return summary, oof_preds


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    oof_dict: Dict[str, np.ndarray],
    save_path: Path,
    title: str,
) -> None:
    """Create side-by-side Actual vs. Predicted scatter plots with ideal y=x line."""
    n = len(oof_dict)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.8))
    if n == 1:
        axes = [axes]

    y_arr = np.asarray(y_true, dtype=float)
    max_val = max(float(y_arr.max()), max(float(np.max(p)) for p in oof_dict.values())) + 1.0

    colors = ["#16a34a", "#2563eb", "#ea580c", "#7c3aed"]
    for idx, (name, preds) in enumerate(oof_dict.items()):
        ax = axes[idx]
        m = regression_metrics(y_arr, preds)
        ax.scatter(y_arr, preds, color=colors[idx % len(colors)], alpha=0.72, edgecolors="white", s=55)
        ax.plot([0, max_val], [0, max_val], linestyle="--", color="#111827", linewidth=1.3, label="Ideal (y = x)")
        ax.set_title(f"{name}\nMAE={m['mae']:.3f} | RMSE={m['rmse']:.3f}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Actual Story Points")
        ax.set_ylabel("Predicted Story Points")
        ax.set_xlim(0, max_val)
        ax.set_ylim(0, max_val)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_model_comparison_bars(
    metrics_df: pd.DataFrame,
    save_path: Path,
    title: str = "Model Comparison (10-Fold CV, Lower Is Better)",
) -> None:
    """Plot grouped bar chart comparing MAE, MSE, and RMSE across models."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    palette = ["#16a34a", "#2563eb", "#ea580c", "#7c3aed"]

    for ax, col, label in [
        (axes[0], "mae_mean", "MAE (Mean)"),
        (axes[1], "mse_mean", "MSE (Mean)"),
        (axes[2], "rmse_mean", "RMSE (Mean)"),
    ]:
        models = metrics_df["model"].tolist()
        vals = metrics_df[col].tolist()
        bars = ax.bar(models, vals, color=palette[: len(models)], edgecolor="#1f2937")
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(vals) * 0.02,
                f"{v:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_title(label, fontsize=11, fontweight="bold")
        ax.set_ylabel(label)
        ax.set_ylim(0, max(vals) * 1.2)
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def df_to_markdown(df: pd.DataFrame) -> str:
    """Dependency-free DataFrame-to-Markdown table helper."""
    headers = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in df.itertuples(index=False, name=None):
        vals = [f"{v:.3f}" if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)
