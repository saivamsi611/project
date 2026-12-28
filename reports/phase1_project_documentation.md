# Phase 1: Project Documentation Draft

**Project Title:** Ensemble Effort Estimation for Novice Agile Teams Using Machine Learning  
**Degree:** B.Tech Final-Year Project  
**Submission Deadline:** 20 February 2027  
**Primary Reference Paper:** Bashaer Alsaadi and Kawther Saeedi (2024), *"Ensemble Effort Estimation for Novice Agile Teams"*, *Information and Software Technology*, Vol. 170, 107447. DOI: `10.1016/j.infsof.2024.107447`  
**Reference Dataset:** Alsaadi & Saeedi (2024), *User_stories_dataset (Effort estimation)*, Mendeley Data V1. DOI: `10.17632/v42jh4nfzh.1` (140 Agile user stories, 12 effort drivers, target `effort` in Fibonacci Story Points)

---

## 1. Background Concepts

- **Agile & Scrum:** An iterative software development approach that delivers working software in fixed-length cycles called **sprints**.
- **User Story:** A concise requirement written from the end-user perspective (*"As a `<user>`, I want `<goal>`, so that `<benefit>`"*). Good user stories are **atomic** (one feature), **unique** (no duplicates), and **complete**.
- **Story Points (SP):** A relative measure of development effort using the **Fibonacci sequence** (`1, 2, 3, 5, 8, 13, 21`). Higher values represent larger effort and uncertainty.
- **Software Development Effort Estimation (SDEE):** Estimating the effort needed to build a software item. In Agile, estimation happens at the **user-story level** rather than the whole-project level.

---

## 2. Problem Statement

Novice Agile software development teams lack historical experience and calibrated reference benchmarks when estimating user-story effort during sprint planning. Relying purely on subjective human judgment (e.g., informal discussion or Planning Poker) often produces inconsistent, overestimated, or underestimated Story Points—leading to poor sprint planning, misallocated developer resources, missed deadlines, or low-quality delivery.

There is a need for an accessible, data-driven effort estimation tool that learns from structured historical user-story records and provides consistent, interpretable Story Point estimates to support novice Agile teams.

---

## 3. Objectives

1. Study the methodology, effort drivers, and evaluation protocol proposed by Alsaadi & Saeedi (2024).
2. Inspect, clean, and preprocess the 140-story Agile dataset (`Effort estimation_dataset.csv`) without data leakage.
3. Perform Exploratory Data Analysis (EDA) to understand feature distributions, relationships, data quality issues, and Story Point imbalance.
4. Apply **Mutual Information** feature selection to identify the most informative effort drivers.
5. Implement, train, and evaluate three individual regression models:
   - **Extra Trees Regressor (ET)**
   - **K-Nearest Neighbors Regressor (KNN)**
   - **Multi-Layer Perceptron Regressor (MLP)**
6. Combine the three models into an equal-weight **Ensemble Voting Regressor** and evaluate both individual and ensemble models using **K-fold cross-validation** with **MAE, MSE, and RMSE**.
7. Save the trained, leak-free pipeline using **Joblib** and deploy it through an interactive **Streamlit** web application where novice teams can enter the 12 effort drivers and view predicted effort alongside model comparisons and performance visualizations.
8. Validate predictions, edge cases, and error handling before final submission.

---

## 4. Scope and Limitations

### In Scope
- User-story-level effort estimation using the 12 structured effort drivers.
- Regression predicting continuous Story Point estimates (with optional nearest Fibonacci display for sprint usability).
- Leak-free Scikit-learn pipeline (preprocessing + Mutual Information + regression models).
- Web-based Streamlit dashboard for interactive estimation and model evaluation charts.

### Limitations / Out of Scope
- The original dataset has **140 user stories** from **17 undergraduate Scrum projects**, mostly small-to-medium effort stories (`1–5` SP), with very few large stories (`13` or `21` SP). Predictions on extreme/unseen technologies or large enterprise projects should be interpreted cautiously.
- Does **not** analyze free-text user-story descriptions (NLP/LLM-based estimation is noted as future work).
- Does **not** directly integrate with Jira, Trello, or GitHub APIs in this version.

---

## 5. Existing System vs. Proposed System

| Aspect | Existing System (Manual / Single-Model) | Proposed System (ML Ensemble Web App) |
|---|---|---|
| **Estimation Basis** | Subjective team discussion / gut feel (expert judgment) | Data-driven patterns learned from 140 historical user stories |
| **Suitability for Novice Teams** | Low — high variance and bias due to limited experience | High — provides objective baseline estimates and consistency |
| **Model Diversity** | N/A (or relies on a single algorithm with specific biases) | Combines 3 diverse algorithms (ET + KNN + MLP) via Voting Regressor |
| **Feature Selection** | Informal intuition | Objective **Mutual Information** ranking inside CV |
| **Validation** | Often unmeasured until sprint end | K-fold cross-validation with MAE, MSE, and RMSE |
| **Accessibility** | Spreadsheets / ad-hoc notes | User-friendly **Streamlit** web dashboard with charts |

---

## 6. System Architecture and Workflow

```mermaid
flowchart TD
    A["Raw Dataset\n(140 User Stories, 12 Drivers + effort)"] --> B["EDA & Data Quality Audit\n(Pandas, Matplotlib, Plotly)"]
    B --> C["Preprocessing (Inside CV Fold)\n(Clean strings/ranges, Impute,\nOne-Hot Encode, Scale)"]
    C --> D["Feature Selection (Inside CV Fold)\n(Mutual Information)"]
    D --> E1["Extra Trees Regressor"]
    D --> E2["KNN Regressor"]
    D --> E3["MLP Regressor"]
    E1 --> F["Ensemble Voting Regressor\n(Equal-Weight Average)"]
    E2 --> F
    E3 --> F
    F --> G["K-Fold CV Evaluation\n(MAE, MSE, RMSE)"]
    F --> H["Save Pipeline\n(Joblib: models/)"]
    H --> I["Streamlit Web App (app.py)\n(12 Inputs -> Prediction + Comparison + Charts)"]
```

---

## 7. Planned Methodological Enhancements (Clearly Documented vs. Paper)

1. **Feature Scaling for Distance/Neural Models:** In addition to One-Hot Encoding (used in the paper), we will apply scaling (e.g., `StandardScaler`) where appropriate—critical because **KNN** (distance-based) and **MLP** (gradient-based neural network) are sensitive to feature magnitude differences (e.g., `Experience` up to `30+` vs. `Size` `1–5` or binary `0/1`).
2. **Strict Data-Leakage Prevention:** All preprocessing, encoding, scaling, and Mutual Information feature selection will be fitted **inside each K-fold cross-validation training split** (using Scikit-learn `Pipeline` / `ColumnTransformer`) rather than on the full dataset before splitting.
3. **Genuine Local Evaluation:** The paper reports MAE `0.78`, MSE `1.62`, RMSE `1.15` for its ensemble experiment. In our final report, those numbers will be cited strictly as **published reference benchmarks**, while all results sections and charts will display only **our own executed CV results**.
