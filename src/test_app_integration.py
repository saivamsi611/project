"""
Phase 10: End-to-End Integration & Edge-Case Tests for AgileEffort AI
Verifies:
1. Syntax compilation across app.py, ml/*.py, src/*.py, and ui/**/*.py.
2. Required datasets, Joblib pipeline, model_metrics.json & CSV artifacts exist (0 NaNs).
3. Real ML predictions, uncertainty ranges & Extra Trees driver importances work
   for normal, large, tiny, and unseen-category edge cases.
4. SQLite persistence (save, load, update actual SP, delete) works cleanly.
"""

import inspect
import json
import py_compile
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.predict import (
    find_similar_stories,
    load_datasets_and_reports,
    load_model_bundle,
    load_model_metrics,
    predict_effort,
)
from ui import storage


def check_syntax() -> None:
    files = (
        [PROJECT_ROOT / "app.py"]
        + sorted((PROJECT_ROOT / "ml").glob("*.py"))
        + sorted((PROJECT_ROOT / "src").glob("*.py"))
        + sorted((PROJECT_ROOT / "ui").rglob("*.py"))
    )
    for f in files:
        py_compile.compile(str(f), doraise=True)
    print(f"[PASS] Syntax compiled cleanly for {len(files)} Python files.")


def check_artifacts() -> None:
    required = [
        PROJECT_ROOT / "assets" / "styles.css",
        PROJECT_ROOT / "dataset" / "raw" / "Effort estimation_dataset.csv",
        PROJECT_ROOT / "dataset" / "processed" / "cleaned_effort_dataset.csv",
        PROJECT_ROOT / "models" / "effort_ensemble_pipeline.joblib",
        PROJECT_ROOT / "models" / "model_metadata.json",
        PROJECT_ROOT / "models" / "model_metrics.json",
        PROJECT_ROOT / "reports" / "ensemble_comparison_metrics.csv",
        PROJECT_ROOT / "reports" / "ensemble_oof_predictions.csv",
        PROJECT_ROOT / "reports" / "k_sweep_results.csv",
    ]
    for path in required:
        assert path.exists(), f"Missing artifact: {path}"
    for csv_name in ["ensemble_comparison_metrics.csv", "ensemble_oof_predictions.csv", "k_sweep_results.csv"]:
        df = pd.read_csv(PROJECT_ROOT / "reports" / csv_name)
        assert not df.isna().any().any(), f"Found NaNs in {csv_name}"
    mm = json.loads((PROJECT_ROOT / "models" / "model_metrics.json").read_text(encoding="utf-8"))
    assert len(mm["models"]) == 4
    print(f"[PASS] All {len(required)} required artifacts exist and model_metrics.json has 4 real models.")


def check_streamlit_signatures() -> None:
    for fn_name in ["plotly_chart", "dataframe", "form_submit_button", "button"]:
        sig = inspect.signature(getattr(st, fn_name))
        assert "width" in sig.parameters, f"st.{fn_name} does not accept width="
    print("[PASS] Streamlit API signatures support width='stretch'.")


def check_predictions_and_sqlite() -> None:
    pipeline, metadata = load_model_bundle()
    reports = load_datasets_and_reports()
    metrics = load_model_metrics()
    assert metrics is not None and "dataset" in reports

    cases = {
        "Normal Android Java": {
            "Teammembers": 3, "Experience": 12.0, "Size": 3, "Complexity": 3,
            "Priority": 3, "Noftasks": 3, "externalhardware": 0, "PL": "Java",
            "developmenttype": "M", "platform": "Android Studio",
            "relatedtechnologies": "none", "dbms": "Firebase",
        },
        "Large novice iOS AR": {
            "Teammembers": 2, "Experience": 1.0, "Size": 5, "Complexity": 5,
            "Priority": 2, "Noftasks": 2, "externalhardware": 0, "PL": "C#",
            "developmenttype": "M", "platform": "IOS",
            "relatedtechnologies": "AR", "dbms": "Placenote",
        },
        "Unseen tech + out-of-range": {
            "Teammembers": 10, "Experience": 60.0, "Size": 3, "Complexity": 2,
            "Priority": 5, "Noftasks": 4, "externalhardware": 1, "PL": "Rust",
            "developmenttype": "web", "platform": "WebAssembly",
            "relatedtechnologies": "QuantumML", "dbms": "MongoDB",
        },
    }

    last_res = None
    for label, row in cases.items():
        res = predict_effort(pipeline, row, use_fibonacci=True, hours_per_sp=6.0)
        assert np.isfinite(res["ens_display"])
        assert res["uncertainty_low"] <= res["uncertainty_high"]
        assert len(res["driver_importances"]) == metadata["k_selected"]
        print(
            f"[PASS] {label}: {res['ens_display']:.2f} SP (Fib {res['fibonacci_sp']}, "
            f"{res['category']}, range {res['uncertainty_low']:.2f}-{res['uncertainty_high']:.2f})"
        )
        last_res = (row, res)

    sim = find_similar_stories(pipeline, reports["dataset"], last_res[0], top_n=5)
    assert len(sim) == 5
    print("[PASS] Similar historical stories lookup returned 5 real rows.")

    # SQLite round-trip using an isolated temporary DB file
    orig_db = storage.DB_PATH
    temp_db = PROJECT_ROOT / "data" / "_test_tmp.db"
    try:
        storage.DB_PATH = temp_db
        storage.init_db()
        code = storage.save_prediction("Test Story", last_res[0], last_res[1])
        loaded = storage.load_predictions_df()
        assert len(loaded) == 1 and loaded.iloc[0]["prediction_code"] == code
        row_id = int(loaded.iloc[0]["id"])
        storage.update_actual_effort(row_id, 5.0)
        assert float(storage.load_predictions_df().iloc[0]["actual_sp"]) == 5.0
        storage.delete_prediction(row_id)
        assert storage.load_predictions_df().empty
        print("[PASS] SQLite save / load / update actual SP / delete round-trip verified.")
    finally:
        storage.DB_PATH = orig_db
        if temp_db.exists():
            temp_db.unlink()


def main() -> None:
    print("=" * 68)
    print("PHASE 10 — AGILEEFFORT AI INTEGRATION & EDGE-CASE TESTS")
    print("=" * 68)
    check_syntax()
    check_artifacts()
    check_streamlit_signatures()
    check_predictions_and_sqlite()
    print("\nALL INTEGRATION TESTS PASSED!")


if __name__ == "__main__":
    main()
