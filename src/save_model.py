"""
Phase 8: Model Saving & Reload Verification
Fits the final leak-free Ensemble Voting Regressor pipeline on all 134 cleaned
user stories, saves it with Joblib (plus JSON metadata for Streamlit), and runs
automated reload & edge-case checks.

Run from project root using:
    .\.venv311\Scripts\python.exe -m src.save_model
"""

import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn

# Ensure `src.*` imports always use the exact same module path when pickled by Joblib
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ensemble import build_ensemble_pipeline
from src.evaluation import nearest_fibonacci
from src.preprocessing import (
    ALL_FEATURES,
    NUMERIC_FEATURES,
    get_feature_dropdown_options,
    load_cleaned_dataset,
    split_features_target,
)
from src.train_models import BEST_K, RANDOM_STATE

MODELS_DIR = PROJECT_ROOT / "models"
PIPELINE_PATH = MODELS_DIR / "effort_ensemble_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"


def predict_with_breakdown(pipeline, sample_df: pd.DataFrame) -> dict[str, float]:
    """Return individual model predictions (ET, KNN, MLP) and Voting Ensemble output."""
    selector = pipeline.named_steps["selector"]
    voting = pipeline.named_steps["model"]
    X_transformed = selector.transform(sample_df[ALL_FEATURES])

    et_pred = float(voting.named_estimators_["et"].predict(X_transformed)[0])
    knn_pred = float(voting.named_estimators_["knn"].predict(X_transformed)[0])
    mlp_pred = float(voting.named_estimators_["mlp"].predict(X_transformed)[0])
    ens_pred = float(pipeline.predict(sample_df[ALL_FEATURES])[0])

    # Clamp negative neural-network extrapolation safely only for display check if needed
    return {
        "Extra Trees": et_pred,
        "KNN": knn_pred,
        "MLP": mlp_pred,
        "Voting Ensemble": ens_pred,
    }


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_cleaned_dataset()
    X, y = split_features_target(df)

    # 1. Fit full leak-free pipeline (DriverMISelector + VotingRegressor)
    pipeline = build_ensemble_pipeline(k=BEST_K, random_state=RANDOM_STATE)
    pipeline.fit(X, y)

    selector = pipeline.named_steps["selector"]
    selected_features = list(selector.selected_features_)
    mi_scores = {k: round(float(v), 4) for k, v in selector.mi_scores_.items()}

    # 2. Save pipeline with Joblib + metadata JSON for Streamlit UI
    joblib.dump(pipeline, PIPELINE_PATH)

    numeric_ranges = {
        col: {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "median": float(df[col].median()),
        }
        for col in NUMERIC_FEATURES
    }
    metadata = {
        "model_file": PIPELINE_PATH.name,
        "training_rows": int(len(df)),
        "k_selected": int(BEST_K),
        "selected_features": selected_features,
        "mi_scores_full_fit": mi_scores,
        "dropdown_options": get_feature_dropdown_options(df),
        "numeric_ranges": numeric_ranges,
        "sklearn_version": sklearn.__version__,
        "random_state": int(RANDOM_STATE),
        "all_features": ALL_FEATURES,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # 3. Verify reloading from disk
    reloaded = joblib.load(PIPELINE_PATH)
    sample = X.iloc[[0]].copy()
    pred_mem = float(pipeline.predict(sample)[0])
    pred_disk = float(reloaded.predict(sample)[0])
    assert np.isclose(pred_mem, pred_disk, atol=1e-9), "Reloaded prediction mismatch!"

    breakdown = predict_with_breakdown(reloaded, sample)
    avg_of_3 = np.mean([breakdown["Extra Trees"], breakdown["KNN"], breakdown["MLP"]])
    assert np.isclose(avg_of_3, breakdown["Voting Ensemble"], atol=1e-9), "Ensemble average mismatch!"

    # 4. Edge-case check: unseen categories must NOT crash prediction
    unseen_sample = sample.copy()
    unseen_sample["PL"] = "Rust"
    unseen_sample["platform"] = "WebAssembly"
    unseen_sample["relatedtechnologies"] = "Blockchain"
    unseen_sample["dbms"] = "MongoDB"
    unseen_pred = float(reloaded.predict(unseen_sample)[0])
    assert np.isfinite(unseen_pred), "Unseen category produced non-finite prediction!"

    print("=" * 68)
    print("PHASE 8 — MODEL SAVED & VERIFIED")
    print("=" * 68)
    print(f"Saved pipeline : {PIPELINE_PATH} ({PIPELINE_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"Saved metadata : {METADATA_PATH}")
    print(f"Top {BEST_K} MI drivers (full-data fit): {selected_features}")
    print("\nCHECK 1 — Reload match (sample row 0, actual effort =", int(y.iloc[0]), "SP):")
    print(f"  In-memory : {pred_mem:.6f} | Reloaded : {pred_disk:.6f} [PASS]")
    print("\nCHECK 2 — Individual vs. Ensemble breakdown:")
    for model_name, val in breakdown.items():
        print(f"  - {model_name:16s}: {val:.3f} SP (nearest Fib: {nearest_fibonacci(val)})")
    print(f"  Average of 3 = {avg_of_3:.6f} == Ensemble {breakdown['Voting Ensemble']:.6f} [PASS]")
    print("\nCHECK 3 — Unseen categories (Rust / WebAssembly / Blockchain / MongoDB):")
    print(f"  Predicted effort : {unseen_pred:.3f} SP (no crash!) [PASS]")


if __name__ == "__main__":
    main()
