"""
ML Inference Module (`ml/predict.py`)
Loads the real Joblib pipeline (with cross-version scikit-learn fallback for
cloud runtimes), runs inference, computes genuine ensemble uncertainty from
base estimator variance, extracts real Extra Trees driver importances, and
supports live retraining on the cleaned dataset.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple
import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ensemble import build_ensemble_pipeline
from src.evaluation import nearest_fibonacci
from src.preprocessing import ALL_FEATURES, load_cleaned_dataset, split_features_target
from src.train_models import BEST_K, RANDOM_STATE

MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
DATA_RAW = PROJECT_ROOT / "dataset" / "raw" / "Effort estimation_dataset.csv"
DATA_CLEANED = PROJECT_ROOT / "dataset" / "processed" / "cleaned_effort_dataset.csv"

PIPELINE_PATH = MODELS_DIR / "effort_ensemble_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
METRICS_JSON_PATH = MODELS_DIR / "model_metrics.json"
OOF_CSV_PATH = REPORTS_DIR / "ensemble_oof_predictions.csv"
KSWEEP_CSV_PATH = REPORTS_DIR / "k_sweep_results.csv"


def _fit_pipeline_from_cleaned_data(metadata: dict) -> Tuple[Any, dict]:
    """Deterministically rebuild the exact same ensemble pipeline from cleaned CSV."""
    df = load_cleaned_dataset(DATA_CLEANED)
    X, y = split_features_target(df)
    pipeline = build_ensemble_pipeline(k=BEST_K, random_state=RANDOM_STATE)
    pipeline.fit(X, y)

    selector = pipeline.named_steps["selector"]
    updated = dict(metadata)
    updated["training_rows"] = int(len(df))
    updated["k_selected"] = int(BEST_K)
    updated["selected_features"] = list(selector.selected_features_)
    updated["mi_scores_full_fit"] = {k: round(float(v), 4) for k, v in selector.mi_scores_.items()}
    updated["sklearn_version"] = sklearn.__version__
    updated["loaded_via"] = "rebuilt_from_cleaned_csv"
    return pipeline, updated


@st.cache_resource
def load_model_bundle() -> Tuple[Any, dict]:
    """Load the saved Joblib pipeline once per session (with cross-version fallback)."""
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata file missing at `{METADATA_PATH}`. Run `python -m src.save_model` first."
        )
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    if PIPELINE_PATH.exists() and metadata.get("sklearn_version") == sklearn.__version__:
        try:
            pipeline = joblib.load(PIPELINE_PATH)
            metadata["loaded_via"] = "joblib"
            return pipeline, metadata
        except Exception:
            return _fit_pipeline_from_cleaned_data(metadata)

    # Avoid cross-version unpickling warnings/errors (e.g., sklearn 1.6.1 -> 1.10.0 on cloud)
    return _fit_pipeline_from_cleaned_data(metadata)


def load_model_metrics() -> dict | None:
    """Load genuine CV metrics from `models/model_metrics.json` if present."""
    if not METRICS_JSON_PATH.exists():
        return None
    try:
        return json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


@st.cache_data
def load_datasets_and_reports() -> Dict[str, Any]:
    """Load real cleaned/raw CSV datasets and evaluation CSVs."""
    bundle: Dict[str, Any] = {}
    if DATA_CLEANED.exists():
        bundle["dataset"] = pd.read_csv(DATA_CLEANED)
    if DATA_RAW.exists():
        bundle["raw_dataset"] = pd.read_csv(DATA_RAW)
    if OOF_CSV_PATH.exists():
        bundle["oof"] = pd.read_csv(OOF_CSV_PATH)
    if KSWEEP_CSV_PATH.exists():
        bundle["ksweep"] = pd.read_csv(KSWEEP_CSV_PATH)
    return bundle


def _aggregate_driver_importances(pipeline) -> Dict[str, float]:
    """
    Aggregate genuine Extra Trees feature importances from one-hot encoded
    columns back to their parent effort driver names.
    """
    selector = pipeline.named_steps["selector"]
    voting = pipeline.named_steps["model"]
    et = voting.named_estimators_["et"]

    if not hasattr(et, "feature_importances_"):
        return {}

    encoded_names = list(selector.get_feature_names_out())
    raw_imp = et.feature_importances_
    selected_drivers = list(selector.selected_features_)

    grouped: Dict[str, float] = {d: 0.0 for d in selected_drivers}
    for enc_name, score in zip(encoded_names, raw_imp):
        matched = None
        for drv in selected_drivers:
            if enc_name == drv or enc_name.startswith(f"{drv}_"):
                matched = drv
                break
        if matched is not None:
            grouped[matched] += float(score)

    total = sum(grouped.values())
    if total > 0:
        grouped = {k: v / total for k, v in grouped.items()}
    return dict(sorted(grouped.items(), key=lambda kv: kv[1], reverse=True))


def predict_effort(
    pipeline,
    input_dict: dict,
    use_fibonacci: bool = True,
    hours_per_sp: float = 6.0,
) -> Dict[str, Any]:
    """
    Run inference across Extra Trees, KNN, MLP, and the Voting Ensemble.
    Returns genuine continuous/Fibonacci SP, hours estimate, uncertainty range
    (from variance across base estimators), effort category, and driver importances.
    """
    input_row = pd.DataFrame([input_dict])[ALL_FEATURES]
    selector = pipeline.named_steps["selector"]
    voting = pipeline.named_steps["model"]
    X_trans = selector.transform(input_row)

    et_pred = float(voting.named_estimators_["et"].predict(X_trans)[0])
    knn_pred = float(voting.named_estimators_["knn"].predict(X_trans)[0])
    mlp_pred = float(voting.named_estimators_["mlp"].predict(X_trans)[0])
    ens_raw = float(pipeline.predict(input_row)[0])

    if not np.isfinite(ens_raw):
        raise ValueError("Model returned a non-finite prediction.")

    base_vals = np.array([max(0.0, et_pred), max(0.0, knn_pred), max(0.0, mlp_pred)], dtype=float)
    ens_display = max(0.0, ens_raw)
    fib_sp = nearest_fibonacci(ens_display)
    recommended_sp = float(fib_sp) if use_fibonacci else round(ens_display, 2)

    low_sp = float(np.min(base_vals))
    high_sp = float(np.max(base_vals))
    std_sp = float(np.std(base_vals))

    if fib_sp <= 2:
        category = "Low"
    elif fib_sp <= 5:
        category = "Medium"
    else:
        category = "High"

    return {
        "predictions": {
            "Extra Trees": max(0.0, et_pred),
            "KNN": max(0.0, knn_pred),
            "MLP": max(0.0, mlp_pred),
            "Voting Ensemble": ens_display,
        },
        "ens_raw": ens_raw,
        "ens_display": ens_display,
        "fibonacci_sp": fib_sp,
        "recommended_sp": recommended_sp,
        "estimated_hours": round(recommended_sp * float(hours_per_sp), 1),
        "estimated_days": round((recommended_sp * float(hours_per_sp)) / 6.0, 1),
        "uncertainty_low": low_sp,
        "uncertainty_high": high_sp,
        "uncertainty_std": std_sp,
        "spread": high_sp - low_sp,
        "category": category,
        "driver_importances": _aggregate_driver_importances(pipeline),
    }


def find_similar_stories(
    pipeline,
    cleaned_df: pd.DataFrame,
    input_dict: dict,
    top_n: int = 5,
) -> pd.DataFrame:
    """Retrieve top-N closest genuine historical stories in scaled MI feature space."""
    input_row = pd.DataFrame([input_dict])[ALL_FEATURES]
    selector = pipeline.named_steps["selector"]
    X_hist = selector.transform(cleaned_df[ALL_FEATURES])
    X_query = selector.transform(input_row)
    dists = np.linalg.norm(X_hist - X_query, axis=1)
    idx = np.argsort(dists)[:top_n]
    out = cleaned_df.iloc[idx].copy().reset_index(drop=True)
    out.insert(0, "Similarity", (100.0 / (1.0 + dists[idx])).round(1).astype(str) + "%")
    cols = [
        c for c in ["Similarity", "Size", "Complexity", "platform", "relatedtechnologies", "PL", "Teammembers", "Experience", "effort"]
        if c in out.columns
    ]
    return out[cols].rename(columns={"effort": "Actual SP"})


def retrain_and_save_pipeline() -> dict:
    """Retrain the ensemble pipeline on the current cleaned dataset and save with Joblib."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_cleaned_dataset(DATA_CLEANED)
    X, y = split_features_target(df)
    pipeline = build_ensemble_pipeline(k=BEST_K, random_state=RANDOM_STATE)
    pipeline.fit(X, y)
    joblib.dump(pipeline, PIPELINE_PATH)

    selector = pipeline.named_steps["selector"]
    meta = json.loads(METADATA_PATH.read_text(encoding="utf-8")) if METADATA_PATH.exists() else {}
    meta.update(
        {
            "training_rows": int(len(df)),
            "k_selected": int(BEST_K),
            "selected_features": list(selector.selected_features_),
            "mi_scores_full_fit": {k: round(float(v), 4) for k, v in selector.mi_scores_.items()},
            "sklearn_version": sklearn.__version__,
        }
    )
    METADATA_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    load_model_bundle.clear()
    return meta
