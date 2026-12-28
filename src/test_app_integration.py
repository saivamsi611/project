"""
Phase 10: End-to-End Integration & Edge-Case Tests
Verifies:
1. Syntax compilation of app.py and all src/*.py modules.
2. Saved model & report artifacts exist with zero NaN metrics.
3. Exact prediction pipeline works for normal stories, large stories,
   unseen custom categories, and out-of-range numeric inputs.
4. All Plotly/Streamlit data loaders & helper functions succeed cleanly.
"""

import inspect
import logging
import py_compile
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

# Silence harmless Streamlit "missing ScriptRunContext" messages during headless import tests
logging.getLogger("streamlit").setLevel(logging.ERROR)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as effort_app
from src.evaluation import nearest_fibonacci
from src.preprocessing import ALL_FEATURES


def check_syntax() -> None:
    files = (
        [PROJECT_ROOT / "app.py"]
        + sorted((PROJECT_ROOT / "src").glob("*.py"))
        + sorted((PROJECT_ROOT / "ui").rglob("*.py"))
    )
    for f in files:
        py_compile.compile(str(f), doraise=True)
    print(f"[PASS] Syntax compiled cleanly for {len(files)} Python files (including modular ui/).")


def check_artifacts() -> None:
    required = [
        PROJECT_ROOT / "dataset" / "raw" / "Effort estimation_dataset.csv",
        PROJECT_ROOT / "dataset" / "processed" / "cleaned_effort_dataset.csv",
        PROJECT_ROOT / "models" / "effort_ensemble_pipeline.joblib",
        PROJECT_ROOT / "models" / "model_metadata.json",
        PROJECT_ROOT / "reports" / "ensemble_comparison_metrics.csv",
        PROJECT_ROOT / "reports" / "ensemble_oof_predictions.csv",
        PROJECT_ROOT / "reports" / "k_sweep_results.csv",
    ]
    for path in required:
        assert path.exists(), f"Missing artifact: {path}"
    for csv_name in [
        "ensemble_comparison_metrics.csv",
        "ensemble_oof_predictions.csv",
        "k_sweep_results.csv",
    ]:
        df = pd.read_csv(PROJECT_ROOT / "reports" / csv_name)
        assert not df.isna().any().any(), f"Found NaNs in {csv_name}"
    print(f"[PASS] All {len(required)} required artifacts exist and metric CSVs contain 0 NaNs.")


def check_streamlit_signatures() -> None:
    for fn_name in ["plotly_chart", "dataframe", "form_submit_button"]:
        sig = inspect.signature(getattr(st, fn_name))
        assert "width" in sig.parameters, f"st.{fn_name} does not accept width="
    print("[PASS] Streamlit API signatures match app.py (`width='stretch'` supported).")


def check_predictions_and_edge_cases() -> None:
    pipeline, metadata = effort_app.load_model_bundle()
    reports = effort_app.load_reports_data()
    assert set(["metrics", "oof", "ksweep", "dataset"]).issubset(reports.keys())

    cases = {
        "Normal Android Java story": {
            "Teammembers": 3, "Experience": 12.0, "Size": 3, "Complexity": 3,
            "Priority": 3, "Noftasks": 3, "externalhardware": 0, "PL": "Java",
            "developmenttype": "M", "platform": "Android Studio",
            "relatedtechnologies": "none", "dbms": "Firebase",
        },
        "Large novice iOS AR story": {
            "Teammembers": 2, "Experience": 1.0, "Size": 5, "Complexity": 5,
            "Priority": 2, "Noftasks": 2, "externalhardware": 0, "PL": "C#",
            "developmenttype": "M", "platform": "IOS",
            "relatedtechnologies": "AR", "dbms": "Placenote",
        },
        "Tiny web story": {
            "Teammembers": 4, "Experience": 24.0, "Size": 1, "Complexity": 1,
            "Priority": 1, "Noftasks": 1, "externalhardware": 0, "PL": "html",
            "developmenttype": "web", "platform": ".net",
            "relatedtechnologies": "none", "dbms": "SQL",
        },
        "Unseen categories + out-of-range personnel": {
            "Teammembers": 10, "Experience": 60.0, "Size": 3, "Complexity": 2,
            "Priority": 5, "Noftasks": 4, "externalhardware": 1, "PL": "Rust",
            "developmenttype": "web", "platform": "WebAssembly",
            "relatedtechnologies": "QuantumML", "dbms": "MongoDB",
        },
    }

    for label, row in cases.items():
        df = pd.DataFrame([row])[ALL_FEATURES]
        preds = effort_app.predict_story_effort(pipeline, df)
        for name, val in preds.items():
            assert np.isfinite(val), f"Non-finite output for {label} / {name}: {val}"
        avg3 = np.mean([preds["Extra Trees"], preds["KNN"], preds["MLP"]])
        assert np.isclose(avg3, preds["Voting Ensemble"], atol=1e-9)
        fib = nearest_fibonacci(max(0.0, preds["Voting Ensemble"]))
        print(
            f"[PASS] {label}: ET={preds['Extra Trees']:.2f}, KNN={preds['KNN']:.2f}, "
            f"MLP={preds['MLP']:.2f} => Ensemble={preds['Voting Ensemble']:.2f} SP (Fib: {fib})"
        )

    assert len(metadata["selected_features"]) == metadata["k_selected"]
    print("[PASS] Metadata selected_features matches k_selected.")


def main() -> None:
    print("=" * 68)
    print("PHASE 10 — END-TO-END INTEGRATION & EDGE-CASE TESTS")
    print("=" * 68)
    check_syntax()
    check_artifacts()
    check_streamlit_signatures()
    check_predictions_and_edge_cases()
    print("\nALL INTEGRATION TESTS PASSED!")


if __name__ == "__main__":
    main()
