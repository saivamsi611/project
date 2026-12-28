"""
Data & Model Loading Layer (Separate from UI Rendering)
Loads the real Joblib ensemble pipeline, metadata JSON, genuine CSV reports,
and untouched/cleaned datasets — never creates dummy data or fake results.

Cross-version safeguard:
If the saved .joblib artifact was pickled under a different scikit-learn minor
version (e.g., Python 3.13/3.14 cloud runtimes removing internal classes such
as `_RemainderColsList`), this module deterministically rebuilds and fits the
exact same pipeline from `dataset/processed/cleaned_effort_dataset.csv`.
"""

import json
import sys
from pathlib import Path
from typing import Dict, Tuple
import joblib
import pandas as pd
import sklearn
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ensemble import build_ensemble_pipeline
from src.preprocessing import (
    ALL_FEATURES,
    load_cleaned_dataset,
    split_features_target,
)
from src.train_models import BEST_K, RANDOM_STATE

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
RAW_CSV = PROJECT_ROOT / "dataset" / "raw" / "Effort estimation_dataset.csv"
CLEANED_CSV = PROJECT_ROOT / "dataset" / "processed" / "cleaned_effort_dataset.csv"
PIPELINE_PATH = MODELS_DIR / "effort_ensemble_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
METRICS_CSV = REPORTS_DIR / "ensemble_comparison_metrics.csv"
OOF_CSV = REPORTS_DIR / "ensemble_oof_predictions.csv"
KSWEEP_CSV = REPORTS_DIR / "k_sweep_results.csv"


def _fit_pipeline_from_cleaned_data(metadata: dict) -> Tuple[object, dict]:
    """Deterministically refit the exact same ensemble pipeline using the cleaned CSV."""
    df = load_cleaned_dataset(CLEANED_CSV)
    X, y = split_features_target(df)
    pipeline = build_ensemble_pipeline(k=BEST_K, random_state=RANDOM_STATE)
    pipeline.fit(X, y)

    selector = pipeline.named_steps["selector"]
    updated_meta = dict(metadata)
    updated_meta["training_rows"] = int(len(df))
    updated_meta["k_selected"] = int(BEST_K)
    updated_meta["selected_features"] = list(selector.selected_features_)
    updated_meta["mi_scores_full_fit"] = {
        k: round(float(v), 4) for k, v in selector.mi_scores_.items()
    }
    updated_meta["sklearn_version"] = sklearn.__version__
    updated_meta["loaded_via"] = "rebuilt_from_cleaned_csv"
    return pipeline, updated_meta


@st.cache_resource
def load_model_bundle() -> Tuple[object, dict]:
    """Load the saved Joblib pipeline once per session (with cross-version fallback)."""
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Model metadata not found at `{METADATA_PATH}`. "
            "Run `.\\.venv311\\Scripts\\python.exe -m src.save_model` first."
        )
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    if PIPELINE_PATH.exists():
        try:
            pipeline = joblib.load(PIPELINE_PATH)
            metadata["loaded_via"] = "joblib"
            return pipeline, metadata
        except Exception:
            # Handle cross-version scikit-learn unpickling incompatibilities cleanly
            return _fit_pipeline_from_cleaned_data(metadata)

    return _fit_pipeline_from_cleaned_data(metadata)


@st.cache_data
def load_reports_data() -> Dict[str, pd.DataFrame]:
    """Load genuine dataset and evaluation CSV files if available."""
    data: Dict[str, pd.DataFrame] = {}
    if METRICS_CSV.exists():
        data["metrics"] = pd.read_csv(METRICS_CSV)
    if OOF_CSV.exists():
        data["oof"] = pd.read_csv(OOF_CSV)
    if KSWEEP_CSV.exists():
        data["ksweep"] = pd.read_csv(KSWEEP_CSV)
    if CLEANED_CSV.exists():
        data["dataset"] = pd.read_csv(CLEANED_CSV)
    if RAW_CSV.exists():
        data["raw_dataset"] = pd.read_csv(RAW_CSV)
    return data


def predict_story_effort(pipeline, input_row: pd.DataFrame) -> Dict[str, float]:
    """Run all three base regressors and the equal-weight Voting Regressor."""
    selector = pipeline.named_steps["selector"]
    voting = pipeline.named_steps["model"]
    X_trans = selector.transform(input_row[ALL_FEATURES])

    et_pred = float(voting.named_estimators_["et"].predict(X_trans)[0])
    knn_pred = float(voting.named_estimators_["knn"].predict(X_trans)[0])
    mlp_pred = float(voting.named_estimators_["mlp"].predict(X_trans)[0])
    ens_pred = float(pipeline.predict(input_row[ALL_FEATURES])[0])

    return {
        "Extra Trees": et_pred,
        "KNN": knn_pred,
        "MLP": mlp_pred,
        "Voting Ensemble": ens_pred,
    }


def sprint_effort_label(fib_sp: int) -> str:
    """Plain-English Sprint Planning guidance for Fibonacci Story Points."""
    return {
        1: "Very small, quick task",
        2: "Small, straightforward feature",
        3: "Medium, typical sprint story",
        5: "Moderate-to-large — consider breaking into subtasks",
        8: "Large story — check dependencies early",
        13: "Very large — consider splitting the story",
        21: "Epic-sized — split before committing to a sprint",
    }.get(fib_sp, "Review story scope with the team")
