# Ensemble Effort Estimation for Novice Agile Teams Using Machine Learning

A B.Tech final-year project that predicts Agile user-story development effort (**Story Points**) using a leak-free Machine Learning ensemble combining **Extra Trees**, **K-Nearest Neighbors (KNN)**, and **Multi-Layer Perceptron (MLP)** in an equal-weight **Voting Regressor**, deployed through an interactive **Streamlit** web application.

**Primary Reference:** Bashaer Alsaadi & Kawther Saeedi (2024), *"Ensemble Effort Estimation for Novice Agile Teams"*, *Information and Software Technology*, Vol. 170, 107447. DOI: `10.1016/j.infsof.2024.107447`.  
**Dataset Source:** Alsaadi & Saeedi (2024), *User_stories_dataset (Effort estimation)*, Mendeley Data V1. DOI: `10.17632/v42jh4nfzh.1`.

---

## Project Structure

```text
Effort_Estimation_Project/
├── dataset/
│   ├── raw/
│   │   └── Effort estimation_dataset.csv      # Untouched original Mendeley CSV (136 rows)
│   └── processed/
│       └── cleaned_effort_dataset.csv         # Cleaned & deduplicated CSV (134 rows)
├── models/
│   ├── effort_ensemble_pipeline.joblib        # Saved DriverMISelector(k=5) + VotingRegressor
│   └── model_metadata.json                    # Selected features, MI scores, dropdown options
├── notebooks/                                 # Optional space for exploratory notebooks
├── reports/
│   ├── eda/                                   # 6 Matplotlib EDA charts (PNG)
│   ├── phase1_project_documentation.md
│   ├── eda_report.md
│   ├── feature_selection_report.md
│   ├── feature_selection_mi.png
│   ├── feature_selection_k_sweep.png
│   ├── k_sweep_results.csv
│   ├── individual_models_report.md
│   ├── individual_models_metrics.csv
│   ├── individual_models_predictions.png
│   ├── individual_models_comparison.png
│   ├── ensemble_report.md
│   ├── ensemble_comparison_metrics.csv
│   ├── ensemble_oof_predictions.csv
│   ├── ensemble_predictions.png
│   ├── ensemble_comparison_bars.png
│   ├── final_project_report_draft.md
│   └── ppt_demo_viva_guide.md
├── src/
│   ├── data_audit.py                          # Phase 2: Initial dataset audit
│   ├── eda.py                                 # Phase 3: EDA stats, charts & report
│   ├── preprocessing.py                       # Phase 4: Cleaning + ColumnTransformer builders
│   ├── feature_selection.py                   # Phase 5: Leak-free DriverMISelector & K sweep
│   ├── evaluation.py                          # Shared MAE/MSE/RMSE & CV helpers
│   ├── train_models.py                        # Phase 6: Individual ET, KNN, MLP evaluation
│   ├── ensemble.py                            # Phase 7: VotingRegressor evaluation
│   ├── save_model.py                          # Phase 8: Fit, save Joblib & verify reload
│   └── test_app_integration.py                # Phase 10: Integration & edge-case tests
├── app.py                                     # Phase 9: Streamlit web application
├── requirements.txt
└── README.md
```

---

## Setup & Installation (Windows PowerShell)

> **Python version note:** Use **Python 3.11** (`.venv311`) with `scikit-learn==1.6.1`. On Windows 11 with Smart App Control, newer `Python 3.14` `scikit-learn` wheels may be blocked by Application Control policies.

```powershell
# 1. Navigate to project directory
Set-Location "d:\project\Effort_Estimation_Project"

# 2. Create virtual environment with Python 3.11 (if setting up fresh)
& "C:\Users\LENOVO\AppData\Local\Programs\Python\Python311\python.exe" -m venv .venv311

# 3. Install dependencies
.\.venv311\Scripts\python.exe -m pip install -r requirements.txt
```

---

## Running the Complete Pipeline

```powershell
# Phase 2: Audit raw dataset
.\.venv311\Scripts\python.exe src\data_audit.py

# Phase 3: Exploratory Data Analysis (charts + report)
.\.venv311\Scripts\python.exe src\eda.py

# Phase 4: Static cleaning + preprocessing smoke test
.\.venv311\Scripts\python.exe src\preprocessing.py

# Phase 5: Mutual Information feature selection sweep (K = 3..12)
.\.venv311\Scripts\python.exe src\feature_selection.py

# Phase 6: Individual models (Extra Trees, KNN, MLP)
.\.venv311\Scripts\python.exe src\train_models.py

# Phase 7: Ensemble Voting Regressor comparison
.\.venv311\Scripts\python.exe src\ensemble.py

# Phase 8: Fit final pipeline, save Joblib artifact & verify reload
.\.venv311\Scripts\python.exe -m src.save_model

# Phase 10: Run automated integration & edge-case tests
.\.venv311\Scripts\python.exe -m src.test_app_integration

# Phase 9: Launch the Streamlit web application (use `python.exe -m streamlit` for Windows Application Control compatibility)
.\.venv311\Scripts\python.exe -m streamlit run app.py
```

---

## Key Results Summary (Leak-Free 10-Fold CV, `K = 5`, `n = 134`)

| Model | MAE (Mean ± Std) | MSE (Mean ± Std) | RMSE (Mean ± Std) | Pooled OOF MAE | Pooled OOF RMSE |
|---|---:|---:|---:|---:|---:|
| **MLP** | `0.769 ± 0.258` | `1.880 ± 1.820` | `1.234 ± 0.598` | `0.768` | `1.368` |
| **Extra Trees** | `0.780 ± 0.383` | `2.762 ± 3.519` | `1.448 ± 0.816` | `0.779` | `1.654` |
| **Voting Ensemble (ET + KNN + MLP)** | `0.783 ± 0.312` | `2.005 ± 1.632` | `1.284 ± 0.597` | `0.781` | `1.411` |
| **KNN** | `0.979 ± 0.387` | `3.632 ± 3.007` | `1.700 ± 0.861` | `0.981` | `1.909` |

- Rounded **Voting Ensemble** out-of-fold accuracy: **`59.0%` exact Story Point match** (`24.6%` underestimated, `16.4%` overestimated).
- Voting Ensemble achieved the **lowest fold-to-fold variance** (MSE std `1.632`, RMSE std `0.597`) across all four models.
- *Dataset note:* Alsaadi & Saeedi (2024) mention 140 user stories in the paper text; the published Mendeley CSV contains **136** valid rows, and removing **2 exact duplicate rows** yields **134** unique user stories used in modeling.

---

## Technology Stack

- **Language:** Python 3.11
- **Data Processing:** Pandas (`3.1.2`), NumPy (`2.4.6`)
- **Machine Learning:** Scikit-learn (`1.6.1`)
- **Model Storage:** Joblib (`1.6.0`)
- **Visualization:** Matplotlib (`3.11.2`), Plotly (`7.3.0`)
- **Web Interface:** Streamlit (`1.69.0`)
