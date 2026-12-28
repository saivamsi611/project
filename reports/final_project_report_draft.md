# Ensemble Effort Estimation for Novice Agile Teams Using Machine Learning

**B.Tech Final-Year Project Report Draft**  
**Submission Deadline:** 20 February 2027  
**Student Name / Roll No.:** *[Insert Your Name & Roll Number]*  
**Department / College:** *[Insert Department & College Name]*  
**Project Guide:** *[Insert Guide Name]*

> **Note:** Replace bracketed placeholders (`*[...]*`) with your personal/college details and insert your live Streamlit screenshots in Section 13 before final PDF export. Every numerical metric in this report comes strictly from our executed experiments.

---

## Abstract

Software development effort estimation (SDEE) is critical for sprint planning and resource allocation in Agile software development. Novice Agile teams frequently struggle to estimate user-story effort accurately because they lack historical project data and calibrated judgment. Following the methodology of Alsaadi and Saeedi (2024), this project builds an end-to-end, leak-free Machine Learning web application that predicts Agile user-story effort in **Fibonacci Story Points** from **12 structured effort drivers**. Using the published Mendeley dataset (`136` valid user-story records; `134` unique records after removing `2` exact duplicates), the system performs Exploratory Data Analysis (EDA), text/range normalization, scaling, One-Hot Encoding, and **Mutual Information (MI)** feature selection strictly inside **10-fold cross-validation** folds. Three diverse regressors—**Extra Trees (ET)**, **K-Nearest Neighbors (KNN)**, and **Multi-Layer Perceptron (MLP)**—are trained and combined using an equal-weight **Voting Regressor**. At the optimal subset size (`K = 5`), our leak-free 10-fold cross-validation yielded **MAE = `0.783 ± 0.312`**, **MSE = `2.005 ± 1.632`**, and **RMSE = `1.284 ± 0.597`** for the Voting Ensemble (exact rounded Story Point match on **`59.0%`** of stories), substantially outperforming KNN and cutting Extra Trees' MSE by **`27.4%`**, while achieving the lowest fold-to-fold error variance across all models. The complete pipeline is persisted using **Joblib** and deployed via an interactive **Streamlit** web dashboard featuring all 12 inputs, individual-versus-ensemble predictions, nearest Fibonacci recommendations, edge-case warnings, and interactive Plotly performance visualizations.

---

## 1. Introduction

Delivering software on schedule and within budget depends heavily on realistic project planning. Unlike traditional Waterfall development—where effort is estimated once for the entire project—Agile frameworks such as **Scrum** deliver value incrementally across fixed-length **sprints**, each containing a set of **user stories**. Consequently, effort estimation in Agile must happen at the **user-story level**, typically expressed as relative **Story Points** on the **Fibonacci scale** (`1, 2, 3, 5, 8, 13, 21`).

Experienced teams rely on past sprints and methods like Planning Poker to calibrate estimates. However, **novice Agile teams** (such as student capstone groups or newly formed industry teams) lack prior experience and frequently overestimate or underestimate user stories. Overestimation wastes developer capacity; underestimation causes missed sprint goals, rushing, and poor software quality. Data-driven Machine Learning models learn objective relationships between user-story attributes (**effort drivers**) and historical actual effort, providing reliable baseline estimates to guide sprint planning.

---

## 2. Literature Survey

1. **Choetkiertikul et al. (2018):** Proposed deep learning (LSTM + Recurrent Highway Network) to predict Story Points from text titles and descriptions across more than 23,000 open-source issues. While powerful for large unstructured backlogs, deep NLP models require large datasets unavailable to small novice teams.
2. **Malgonde & Chari (2019):** Developed an ensemble model combining seven algorithms on 503 user stories from university IT projects using structured drivers (priority, subtasks, size, sprint, developer experience), showing ensemble benefits over single models.
3. **Alsaadi & Saeedi (2022):** Conducted a systematic literature review of data-driven effort estimation for Agile user stories, highlighting scarcity of structured public datasets, diverse effort drivers, and the growing role of ensemble ML.
4. **Alsaadi & Saeedi (2024) *(Primary Reference)*:** Published *Ensemble Effort Estimation for Novice Agile Teams* in *Information and Software Technology* (Vol. 170, 107447). Introduced 12 effort drivers (9 from prior studies + 3 context-specific: related technologies, external hardware, database system), collected user stories from 17 undergraduate Scrum projects, applied One-Hot Encoding and Ross's (2014) Mutual Information feature selection, tested six individual regressors, and combined the top three (**ET, KNN, MLP**) into an equal-weight Voting Regressor. Also ran a human-vs-model experiment confirming improved estimation accuracy and developer confidence.

---

## 3. Problem Statement

Novice Agile software development teams lack calibrated experience and historical baselines when assigning Story Points to user stories during sprint planning. Subjective human estimation leads to high variance, inconsistent resource allocation, and frequent underestimation or overestimation. There is a need for an accessible, reproducible, data-driven web application that predicts user-story effort from structured effort drivers using an ensemble Machine Learning pipeline free from data leakage.

---

## 4. Objectives

1. Study and replicate the core methodology and 12 effort drivers of Alsaadi & Saeedi (2024).
2. Audit, clean, and analyze the official Mendeley user-story dataset without fabricating data.
3. Build a leak-free Scikit-learn preprocessing and **Mutual Information** feature selection pipeline.
4. Implement and evaluate **Extra Trees**, **K-Nearest Neighbors**, and **Multi-Layer Perceptron** regressors using **10-fold CV** and **MAE, MSE, RMSE**.
5. Combine the three regressors into an equal-weight **Voting Regressor** and honestly compare ensemble vs. individual performance.
6. Persist the fitted pipeline using **Joblib** and verify reload integrity and unseen-category handling.
7. Develop and test an interactive **Streamlit** web application suitable for sprint planning and live demonstration.

---

## 5. Existing System vs. Proposed System

| Aspect | Existing System (Manual / Single-Model) | Proposed System (ML Ensemble Web App) |
|---|---|---|
| **Basis of Estimation** | Subjective human intuition / informal discussion | Data-driven patterns from historical user stories |
| **Consistency for Novices** | Low — high bias and variance | High — reproducible objective baseline |
| **Algorithm Diversity** | None or single regressor with blind spots | 3 diverse families (**ET + KNN + MLP**) via Voting Regressor |
| **Feature Selection** | Informal judgment | Leak-free **Mutual Information** ranking inside CV |
| **Validation** | Unmeasured until sprint ends | 10-fold CV with MAE, MSE, RMSE & variance |
| **Deployment** | Ad-hoc spreadsheets | Interactive **Streamlit** web dashboard with Plotly charts |

---

## 6. System Architecture

```mermaid
flowchart TD
    A["Raw Dataset\n(Mendeley CSV: 136 Valid Rows, 12 Drivers + effort)"] --> B["Audit & Cleaning\n(Whitespace, Experience Ranges,\n2 Exact Duplicates Removed -> 134 Rows)"]
    B --> C["Exploratory Data Analysis\n(Matplotlib: 6 Charts + eda_report.md)"]
    B --> D["Leak-Free Pipeline\n(Inside Each 10-Fold CV Split)"]
    D --> E["DriverMISelector (K = 5)\n(Ross Mixed MI + Median/Mode Impute\n+ StandardScaler + OneHotEncoder)"]
    E --> F1["Extra Trees Regressor"]
    E --> F2["KNN Regressor (k=5)"]
    E --> F3["MLP Regressor (64, 32)"]
    F1 --> G["Voting Regressor\n(Equal-Weight Average: EE = Effort / 3)"]
    F2 --> G
    F3 --> G
    G --> H["10-Fold CV Evaluation\n(MAE, MSE, RMSE + OOF Scatter)"]
    G --> I["Joblib Persistence\n(models/effort_ensemble_pipeline.joblib)"]
    I --> J["Streamlit Web App (app.py)\n(12 Inputs, Breakdown, Charts, Warnings)"]
```

---

## 7. Methodology

This project follows the structured five-phase workflow adapted from Alsaadi & Saeedi (2024):
1. **Data Collection & Verification:** Retrieved the authors' official Mendeley Data dataset (`10.17632/v42jh4nfzh.1`) and audited schema, missingness, duplicates, and target values.
2. **Data Preprocessing:** Cleaned string formatting/embedded newlines, mapped `'0'` to `'none'` in `relatedtechnologies`, converted `Experience` range strings to numeric midpoints, removed `2` exact duplicates, and constructed a Scikit-learn `ColumnTransformer` applying `StandardScaler` to numeric drivers and `OneHotEncoder(handle_unknown="ignore")` to categorical drivers **strictly inside training folds**.
3. **Feature Selection:** Implemented `DriverMISelector` using Ross's (2014) mixed discrete/continuous Mutual Information estimator (`sklearn.feature_selection.mutual_info_regression`). Swept `K = 3..12` drivers across all three models inside leak-free 10-fold CV.
4. **Ensemble Modeling:** Trained **ET**, **KNN**, and **MLP** individually and combined them in an equal-weight `VotingRegressor`.
5. **Evaluation & Deployment:** Evaluated using `KFold(n_splits=10, shuffle=True, random_state=42)` with MAE, MSE, and RMSE, saved the full pipeline with Joblib, verified reloading and edge cases, and deployed via Streamlit.

### Documented Methodological Enhancements vs. Reference Paper
1. **Feature Scaling:** Added `StandardScaler` on numeric features because KNN (Euclidean distance) and MLP (gradient-based neural network) are highly sensitive to differing feature scales (`Experience` up to `30` vs. `Size` `1–5`).
2. **Strict Data-Leakage Prevention:** All imputation, scaling, One-Hot Encoding, and Mutual Information scoring are fitted strictly on each CV training fold—never on the full dataset before splitting.
3. **Safe Unseen-Category Handling:** Configured `handle_unknown="ignore"` in `OneHotEncoder` so rare 1-row categories (`Swift`, `Google Colab`, `web`, `database`, `Deep Learning Model`, `Gamification`) or custom user inputs never crash inference.

---

## 8. Dataset Description

- **Source:** Mendeley Data V1 (`10.17632/v42jh4nfzh.1`), published alongside Alsaadi & Saeedi (2024).
- **Row Count Transparency:** The paper text mentions **140** user stories from 17 undergraduate Scrum projects (2018–2021). Raw auditing revealed `141` text lines (`1` header + **`136` actual CSV rows** + `4` embedded newlines inside `'Hardware \ndevelopment'`). Removing **`2` exact duplicate rows** (identical even in `Priority`: raw rows `63 & 65`, `102 & 106`) produced **`134` unique records** used for modeling. No rows were fabricated.
- **Missing Values:** `0` across all 13 columns.
- **Target Variable (`effort`):** Fibonacci Story Points (`1, 2, 3, 5, 8, 13, 21`). On the 136 published rows: Mean = `3.70`, Median = `3.00`, Std = `3.40`, Skewness = `3.32` (`1`: `21`, `2`: `33`, `3`: `44`, `5`: `23`, `8`: `10`, `13`: `2`, `21`: `3`).
- **The 12 Effort Drivers:**
  1. `Teammembers` (int, `2–4`)
  2. `Experience` (months, parsed midpoints `1.0–30.0`; `'1 to 2'` → `1.5`, `'[12,24]'` → `18.0`, `'[24,36]'` → `30.0`)
  3. `Size` (Zia's 1–5 ordinal scale)
  4. `Complexity` (Zia's 1–5 ordinal scale)
  5. `Priority` (int, `1–13`, `1` = highest)
  6. `Noftasks` (int, `1–7`)
  7. `externalhardware` (binary, `0/1`)
  8. `PL` (5 categories: `C#`, `Java`, `Python`, `Swift`, `html`)
  9. `developmenttype` (5 categories: `M`, `Hardware development`, `web`, `Deep Learning Model`, `database`)
  10. `platform` (6 categories: `Android Studio`, `IOS`, `.net`, `Unity`, `Python`, `Google Colab`)
  11. `relatedtechnologies` (9 categories: `none`, `AR`, `Location`, `AI`, `IoT`, `Computer vision`, `Voice recognition`, `LBT`, `Gamification`; `'LBT'` kept separate without unverified relabeling)
  12. `dbms` (6 categories: `Firebase`, `SQL`, `none`, `Vuforia`, `Unity`, `Placenote`)

---

## 9. Algorithms Used

- **Mutual Information (MI):** Non-parametric dependency score capturing both linear and non-linear relationships between effort drivers and `effort`. `MI = 0` indicates independence.
- **Extra Trees Regressor (ET):** An ensemble of randomized decision trees (`n_estimators=200`) choosing random split thresholds across the training sample to reduce variance and handle non-linear interactions robustly.
- **K-Nearest Neighbors Regressor (KNN):** Non-parametric instance-based regressor (`n_neighbors=5`) predicting the average `effort` of the 5 closest historical stories in scaled feature space.
- **Multi-Layer Perceptron Regressor (MLP):** Feed-forward neural network (`hidden_layer_sizes=(64, 32)`, `max_iter=2000`) learning smooth non-linear mappings from scaled numeric and One-Hot encoded categorical inputs.
- **Voting Regressor:** Equal-weight meta-estimator averaging the predictions of ET, KNN, and MLP: `EE = (ET + KNN + MLP) / 3`.

---

## 10. Implementation Summary

All modules live inside `Effort_Estimation_Project/`:
- `src/data_audit.py` — Read-only raw CSV inspection (shape, types, missingness, duplicates, unique values, target distribution).
- `src/eda.py` — Generates 6 Matplotlib figures (`reports/eda/`) and `reports/eda_report.md`.
- `src/preprocessing.py` — Produces `dataset/processed/cleaned_effort_dataset.csv` and exposes `build_preprocessor()`.
- `src/feature_selection.py` — Implements Joblib-compatible `DriverMISelector` and executes the `K = 3..12` leak-free 10-fold CV sweep.
- `src/evaluation.py` — Shared MAE, MSE, RMSE, `nearest_fibonacci()`, out-of-fold evaluation, and plotting helpers.
- `src/train_models.py` — Evaluates ET, KNN, and MLP individually at `K = 5`.
- `src/ensemble.py` — Evaluates equal-weight Voting Regressor alongside the 3 individual models and exports OOF predictions.
- `src/save_model.py` — Fits final pipeline on all 134 records, persists `models/effort_ensemble_pipeline.joblib` and `models/model_metadata.json`, and runs 3 reload/edge-case assertions.
- `app.py` — 4-page Streamlit web application (`Home`, `Predict Effort`, `Model Performance`, `About Project`) with Plotly visualizations.
- `src/test_app_integration.py` — Automated verification of syntax, artifacts, Streamlit API compatibility, normal/large/tiny/unseen/out-of-range predictions.

**Environment:** Windows 11, Python `3.11.1` (`.venv311`), `scikit-learn 1.6.1`, `pandas 3.1.2`, `numpy 2.4.6`, `matplotlib 3.11.2`, `plotly 7.3.0`, `joblib 1.6.0`, `streamlit 1.69.0`. *(Python 3.11 was chosen over Python 3.14 because Windows Application Control blocked compiled DLLs in the newly released `scikit-learn 1.10.0` `cp314` wheel.)*

---

## 11. Results and Discussion

### 11.1 Key EDA Findings
- Strongest linear Pearson correlations with `effort` (`n = 136`): `Size` (**`+0.693`**), `Complexity` (**`+0.661`**), `externalhardware` (**`+0.233`**), and `Experience` (**`-0.204`**). `Size` and `Complexity` correlate with each other at `+0.86`.
- All 5 high-effort stories (`effort >= 13`) had `Size = 5`; all 3 stories of `21` SP belonged to a novice 2-member team with `1` month of experience.
- Strong target skewness (`3.32`): `72.1%` of stories are `1–3` SP, whereas only `3.7%` are `13–21` SP.

### 11.2 Mutual Information Feature Selection (`K = 3..12`, Leak-Free 10-Fold CV)
Average metrics across ET, KNN, and MLP identified **`K = 5`** as the best subset on all three error measures:
- `K = 3`: MAE `0.901`, MSE `4.225`, RMSE `1.653`
- `K = 4`: MAE `0.864`, MSE `3.018`, RMSE `1.504`
- **`K = 5` (Best):** **MAE `0.843`, MSE `2.758`, RMSE `1.460`**
- `K = 6..12`: MAE `0.889–0.961`, MSE `3.326–3.713`, RMSE `1.592–1.708`

Drivers consistently ranked Top-5 in **`10/10` CV training folds**: `Size` (`0.740 ± 0.053`), `Complexity` (`0.715 ± 0.047`), `relatedtechnologies` (`0.302 ± 0.079`), and `platform` (`0.138 ± 0.034`). The fifth slot varied closely across folds (`PL`, `Priority`, `dbms`, `externalhardware`, `Experience`); on the full 134-row final fit (`model_metadata.json`), the top 5 selected drivers were `['Size', 'Complexity', 'relatedtechnologies', 'platform', 'Teammembers']`.

### 11.3 Individual Models vs. Voting Ensemble (Our Genuine 10-Fold CV Results)

| Model | MAE (Mean ± Std) | MSE (Mean ± Std) | RMSE (Mean ± Std) | Pooled OOF MAE | Pooled OOF RMSE |
|---|---:|---:|---:|---:|---:|
| **MLP** | `0.769 ± 0.258` | `1.880 ± 1.820` | `1.234 ± 0.598` | `0.768` | `1.368` |
| **Extra Trees** | `0.780 ± 0.383` | `2.762 ± 3.519` | `1.448 ± 0.816` | `0.779` | `1.654` |
| **Voting Ensemble (ET + KNN + MLP)** | `0.783 ± 0.312` | `2.005 ± 1.632` | `1.284 ± 0.597` | `0.781` | `1.411` |
| **KNN** | `0.979 ± 0.387` | `3.632 ± 3.007` | `1.700 ± 0.861` | `0.981` | `1.909` |

**Discussion:**
- The equal-weight **Voting Ensemble** dramatically improved upon **KNN** (`MAE 0.979 → 0.783`, `RMSE 1.700 → 1.284`) and reduced **Extra Trees' MSE by `27.4%`** (`2.762 → 2.005`).
- Remarkably, the Voting Ensemble achieved the **lowest fold-to-fold error variance** (`MSE std = 1.632`, `RMSE std = 0.597`) across all four models—demonstrating the stabilizing benefit of ensemble averaging.
- **MLP** alone achieved slightly lower mean MAE (`0.769`) and RMSE (`1.234`) than the equal-weight ensemble (`0.783` / `1.284`) because KNN caps predictions on the 3 rare `21`-SP stories around `~12` SP, pulling down an equal `1/3` average.
- Rounding Voting Ensemble OOF predictions to the nearest integer yielded **`59.0%` exact matches** (`24.6%` underestimated, `16.4%` overestimated).

### 11.4 Reference Paper Benchmark (Context Only)
For comparison, Alsaadi & Saeedi (2024), Table 7, reported on their original setup: ET (`0.79 / 1.84 / 1.34`), MLP (`0.87 / 1.86 / 1.35`), KNN (`0.93 / 2.85 / 1.67`), and Voting Ensemble (`0.78 / 1.62 / 1.15`). Differences reflect genuine experimental variation (`134` deduplicated records vs. `140` described in the paper, strict in-fold MI selection, added `StandardScaler`, fold splits, and library versions).

### 11.5 Integration & Edge-Case Testing Results
All automated tests in `src/test_app_integration.py` passed (`exit code 0`):
- Normal Android Java story (`Size=3, Complexity=3`): `ET=2.92, KNN=3.00, MLP=2.92` → **`2.94 SP` (Fib: `3`)**
- Large novice iOS AR story (`Size=5, Complexity=5, Exp=1, Team=2`): `ET=21.00, KNN=15.20, MLP=21.37` → **`19.19 SP` (Fib: `21`)**
- Tiny web story (`Size=1, Complexity=1`): `ET=1.00, KNN=1.20, MLP=0.34` → **`0.85 SP` (Fib: `1`)**
- Unseen categories + out-of-range (`Rust`, `WebAssembly`, `QuantumML`, `MongoDB`, `Team=10, Exp=60`): `ET=2.87, KNN=3.00, MLP=9.58` → **`5.15 SP` (Fib: `5`)** — zero crashes, caution banner displayed.

---

## 12. Visual Figures (Available in `reports/`)

- `reports/eda/01_effort_distribution.png` — Effort distribution
- `reports/eda/02_numerical_histograms.png` — Numerical driver histograms
- `reports/eda/03_categorical_bar_charts.png` — Categorical driver bar charts
- `reports/eda/04_outliers_boxplots.png` — IQR outlier boxplots
- `reports/eda/05_correlation_heatmap.png` — Pearson correlation heatmap
- `reports/eda/06_effort_by_drivers.png` — Effort vs. Size, Complexity, Noftasks
- `reports/feature_selection_mi.png` — 10-fold CV MI scores
- `reports/feature_selection_k_sweep.png` — `K = 3..12` MAE & RMSE sweep
- `reports/ensemble_predictions.png` — Actual vs. Predicted scatter (4 models)
- `reports/ensemble_comparison_bars.png` — MAE, MSE, RMSE comparison bar chart

---

## 13. Screenshots Checklist (Capture From Live Streamlit App)

Run `.\.venv311\Scripts\python.exe -m streamlit run app.py` and insert screenshots here:
1. *[Screenshot 1: Home Page Dashboard]*
2. *[Screenshot 2: Predict Effort Form (12 Effort Drivers + Top-5 MI badges)]*
3. *[Screenshot 3: Prediction Result — Normal Story (`~3 SP`) with Bar Chart]*
4. *[Screenshot 4: Edge-Case Warning — Unseen Category or Large Story (`Size = 5`)]*
5. *[Screenshot 5: Model Performance Page (Plotly Comparison & Scatter Plot)]*
6. *[Screenshot 6: About Project Page]*

---

## 14. Conclusion

This project successfully designed, implemented, evaluated, and deployed an end-to-end **Ensemble Effort Estimation** web application tailored for novice Agile teams following Alsaadi & Saeedi (2024). By enforcing leak-free preprocessing and Mutual Information feature selection inside 10-fold cross-validation, the project produced trustworthy, reproducible metrics and achieved stable Story Point estimates (`MAE = 0.783 ± 0.312`, lowest fold-to-fold MSE/RMSE variance). The deployed Streamlit dashboard transforms these ML models into a practical sprint-planning assistant with transparent individual-model breakdowns and clear caution indicators for edge cases.

---

## 15. Future Enhancements

1. **Weighted / Stacking Ensemble:** Assign higher weights to MLP and Extra Trees (or evaluate a meta-learner) to prevent KNN from diluting predictions on rare large stories.
2. **Expanded & Balanced Dataset:** Collect more user stories—especially `13` and `21` SP stories and modern web/cloud/AI projects—to improve generalization.
3. **Hybrid Structured + NLP Models:** Combine structured effort drivers with embeddings from user-story text descriptions (e.g., sentence transformers).
4. **Agile Tool Integration:** Connect with Jira, Trello, or GitHub Projects APIs to import backlog items and write back estimated Story Points automatically.
5. **Prediction Uncertainty Intervals:** Quantify estimation confidence ranges (e.g., quantile regression or bootstrap intervals) alongside point estimates.

---

## 16. References

1. Alsaadi, B., & Saeedi, K. (2024). Ensemble effort estimation for novice agile teams. *Information and Software Technology*, 170, 107447. `https://doi.org/10.1016/j.infsof.2024.107447`
2. Alsaadi, B., & Saeedi, K. (2024). *User_stories_dataset (Effort estimation)*. Mendeley Data, V1. `https://doi.org/10.17632/v42jh4nfzh.1`
3. Alsaadi, B., & Saeedi, K. (2022). Data-driven effort estimation techniques of agile user stories: a systematic literature review. *Artificial Intelligence Review*, 55(7), 5485–5516.
4. Ross, B. C. (2014). Mutual information between discrete and continuous data sets. *PLoS ONE*, 9(2), e87357.
5. Choetkiertikul, M., et al. (2018). A deep learning model for estimating story points. *IEEE Transactions on Software Engineering*, 45(7), 637–656.
6. Malgonde, O., & Chari, K. (2019). An ensemble-based model for predicting agile software development effort. *Empirical Software Engineering*, 24, 1017–1055.
7. Ziauddin, S. K. T., & Zia, S. (2012). An effort estimation model for agile software development. *Advances in Computer Science and its Applications*, 2(1), 314–324.
8. Schwaber, K., & Sutherland, J. (2020). *The Scrum Guide*. ScrumGuides.org.
