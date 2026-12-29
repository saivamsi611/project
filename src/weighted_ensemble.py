"""
Bonus Genuine Experiment: Equal vs. Weighted Voting Regressor
Compares:
1. Equal-weight Voting Regressor (ET=1, KNN=1, MLP=1) — matches Alsaadi & Saeedi (2024)
2. Weighted Voting Regressor (ET=2, KNN=1, MLP=3) — downweights KNN on rare large stories
3. Nested In-Fold Weighted Voting Regressor — learns inverse-RMSE weights strictly inside
   each training fold (zero data leakage!)

Outputs:
- reports/weighted_vs_equal_metrics.csv
- reports/weighted_vs_equal_oof.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import ExtraTreesRegressor, VotingRegressor
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline

try:
    from src.evaluation import evaluate_pipeline_cv
    from src.feature_selection import DriverMISelector
    from src.preprocessing import load_cleaned_dataset, split_features_target
    from src.train_models import BEST_K, RANDOM_STATE
except ImportError:
    from evaluation import evaluate_pipeline_cv
    from feature_selection import DriverMISelector
    from preprocessing import load_cleaned_dataset, split_features_target
    from train_models import BEST_K, RANDOM_STATE

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "reports"


def _base_estimators(random_state: int = RANDOM_STATE):
    return [
        ("et", ExtraTreesRegressor(n_estimators=200, random_state=random_state)),
        ("knn", KNeighborsRegressor(n_neighbors=5)),
        ("mlp", MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=2000, random_state=random_state)),
    ]


class InFoldWeightedVotingRegressor(BaseEstimator, RegressorMixin):
    """
    Leak-free adaptive Voting Regressor:
    Inside `fit(X, y)`, runs an internal 5-fold CV strictly on the training split
    to compute inverse-RMSE weights for ET, KNN, and MLP, then fits all three on (X, y).
    """

    def __init__(self, random_state: int = RANDOM_STATE, inner_splits: int = 5) -> None:
        self.random_state = random_state
        self.inner_splits = inner_splits

    def fit(self, X, y):
        y_arr = np.asarray(y, dtype=float)
        inner_cv = KFold(n_splits=self.inner_splits, shuffle=True, random_state=self.random_state)
        base_defs = _base_estimators(self.random_state)

        rmses = []
        for _, est in base_defs:
            oof = np.zeros(len(y_arr), dtype=float)
            for tr, va in inner_cv.split(X):
                m = clone(est)
                m.fit(X[tr], y_arr[tr])
                oof[va] = m.predict(X[va])
            rmse = float(np.sqrt(np.mean((y_arr - oof) ** 2)))
            rmses.append(max(rmse, 1e-6))

        inv_sq = np.array([1.0 / (r ** 2) for r in rmses], dtype=float)
        self.weights_ = inv_sq / inv_sq.sum()
        self.estimators_ = []
        for name, est in base_defs:
            fitted = clone(est).fit(X, y_arr)
            self.estimators_.append((name, fitted))
        return self

    def predict(self, X):
        preds = np.column_stack([est.predict(X) for _, est in self.estimators_])
        return preds @ self.weights_


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_cleaned_dataset()
    X, y = split_features_target(df)
    cv = KFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)

    experiments = {
        "Equal Voting (1, 1, 1)": Pipeline(
            steps=[
                ("selector", DriverMISelector(k=BEST_K, random_state=RANDOM_STATE)),
                ("model", VotingRegressor(estimators=_base_estimators(RANDOM_STATE))),
            ]
        ),
        "Weighted Voting (ET=2, KNN=1, MLP=3)": Pipeline(
            steps=[
                ("selector", DriverMISelector(k=BEST_K, random_state=RANDOM_STATE)),
                ("model", VotingRegressor(estimators=_base_estimators(RANDOM_STATE), weights=[2, 1, 3])),
            ]
        ),
        "Adaptive In-Fold Weighted Voting": Pipeline(
            steps=[
                ("selector", DriverMISelector(k=BEST_K, random_state=RANDOM_STATE)),
                ("model", InFoldWeightedVotingRegressor(random_state=RANDOM_STATE, inner_splits=5)),
            ]
        ),
    }

    rows = []
    oof_df = pd.DataFrame({"actual_effort": y.to_numpy()})
    for name, pipe in experiments.items():
        summary, oof = evaluate_pipeline_cv(pipe, X, y, cv)
        rows.append({"strategy": name, **summary})
        oof_df[name] = oof

    # Also record the adaptive weights learned on the full training data (transparency)
    adaptive_pipe = clone(experiments["Adaptive In-Fold Weighted Voting"])
    adaptive_pipe.fit(X, y)
    w = adaptive_pipe.named_steps["model"].weights_
    print(f"Adaptive full-data learned weights (ET, KNN, MLP): {[round(float(x), 3) for x in w]}")

    res_df = pd.DataFrame(rows).sort_values("mae_mean").reset_index(drop=True)
    metrics_path = REPORTS_DIR / "weighted_vs_equal_metrics.csv"
    oof_path = REPORTS_DIR / "weighted_vs_equal_oof.csv"
    res_df.to_csv(metrics_path, index=False)
    oof_df.to_csv(oof_path, index=False)

    print("=" * 78)
    print("EQUAL VS. WEIGHTED VOTING ENSEMBLE (LEAK-FREE 10-FOLD CV, K=5)")
    print("=" * 78)
    print(
        res_df[["strategy", "mae_mean", "mae_std", "mse_mean", "rmse_mean", "oof_mae", "oof_rmse"]]
        .round(3)
        .to_string(index=False)
    )
    print(f"\nSaved: {metrics_path}")
    print(f"Saved: {oof_path}")


if __name__ == "__main__":
    main()
