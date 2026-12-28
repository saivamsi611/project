# Phase 11: PPT Outline, Live Demo Script & Viva Q&A Guide

---

## Part 1: Slide-by-Slide PPT Outline (14 Slides — Ideal for 10–12 Min Defense)

| Slide | Title | Key Bullet Points / Visual to Include |
|---|---|---|
| **1** | **Title Slide** | Project title, your name/roll no., guide name, department, date |
| **2** | **Motivation & Problem** | Why novice Agile teams mis-estimate Story Points → poor sprint planning, wasted resources, missed deadlines |
| **3** | **Background: Agile & SDEE** | Scrum sprints, user stories (WHO/WHAT/WHY), Fibonacci Story Points (`1–21`), Expert vs. Data-Driven SDEE |
| **4** | **Reference Paper & Gap** | Alsaadi & Saeedi (2024), *IST* Vol. 170; 12 effort drivers; our enhancements (scaling + leak-free in-fold CV + Streamlit app) |
| **5** | **Project Objectives** | 5 crisp bullets: audit dataset, EDA, MI selection, ET/KNN/MLP + Voting Ensemble, Streamlit deployment |
| **6** | **System Architecture** | Insert Mermaid / clean diagram from `phase1_project_documentation.md` |
| **7** | **Dataset & Data Quality** | Mendeley CSV: `136` rows (`134` after 2 exact duplicates), 0 NaNs, `Experience` range parsing, whitespace/newline cleanup; embed `01_effort_distribution.png` |
| **8** | **EDA Insights** | Strongest correlations (`Size` `+0.693`, `Complexity` `+0.661`, `Experience` `-0.204`), skewness `3.32`; embed `05_correlation_heatmap.png` |
| **9** | **Preprocessing & MI Selection** | Leak-free `ColumnTransformer` + `DriverMISelector` (`K = 3..12`, best `K = 5`); embed `feature_selection_mi.png` & `feature_selection_k_sweep.png` |
| **10** | **Models & Voting Ensemble** | Short cards: **Extra Trees** (trees), **KNN** (neighbors), **MLP** (neural net) → **Equal-Weight Voting Regressor** (`EE = Effort / 3`) |
| **11** | **Results & Discussion** | Genuine 10-fold CV table + embed `ensemble_comparison_bars.png` & `ensemble_predictions.png`; highlight **lowest variance** (`MSE std 1.632`) + honest note vs. MLP & KNN |
| **12** | **Live Web App Demo** | Screenshots of `Home`, `Predict Effort`, `Model Performance` (or switch to live browser!) |
| **13** | **Integration Tests & Limitations** | Normal/large/tiny/unseen edge cases passed (`0` crashes); limitations (small right-skewed dataset, no NLP yet) |
| **14** | **Conclusion & Future Work** | Summary + Weighted Ensemble, larger dataset, NLP/LLM hybrid, Jira/GitHub integration |

---

## Part 2: 5-Minute Live Demo Script

1. **Launch command (have it running *before* examiners enter!):**
   ```powershell
   Set-Location "d:\project\Effort_Estimation_Project"
   .\.venv311\Scripts\python.exe -m streamlit run app.py
   ```
2. **Minute 1 — Home Page:** Explain the problem in 2 sentences, point to KPI strip (`134` cleaned stories, `12` drivers, `K=5`, `MAE 0.783 SP`).
3. **Minute 2 — Normal Story Prediction:** Go to **Predict Effort**, leave defaults (`Size=3, Complexity=3, Java, Android Studio, Firebase`), click **Predict Effort**. Show `~2.94 SP` (Fib `3`), strong agreement across ET, KNN, and MLP!
4. **Minute 3 — Large Novice Story:** Change `Teammembers=2`, `Experience=1`, `Size=5`, `Complexity=5`, `platform=IOS`, `PL=C#`, `relatedtechnologies=AR`, `dbms=Placenote`. Show **high predicted effort** (`~19 SP`, Fib `21`) AND the automatic high-uncertainty warning banner!
5. **Minute 4 — Unseen Category Robustness:** Open the custom-value expander, type `WebAssembly` / `QuantumML`, click **Predict Effort**. Show it handles unseen tech cleanly without crashing (`handle_unknown="ignore"` + caution message!).
6. **Minute 5 — Model Performance & About:** Open **Model Performance**, switch the scatter plot dropdown from **Voting Ensemble** to **KNN** to show examiners visually why KNN under-predicts rare `21`-SP stories! Finish on **About Project** highlighting dataset transparency and leak-free CV.

---

## Part 3: Top 15 B.Tech Viva Questions & Crisp Answers

1. **Why do Agile teams use Story Points instead of hours?**  
   Story Points measure **relative** effort, complexity, and uncertainty using the Fibonacci scale (`1, 2, 3, 5, 8, 13, 21`). Hours vary wildly per developer, while relative sizing stays consistent across sprints.

2. **Why did your CSV have 136 rows (134 cleaned) when the paper mentions 140?**  
   The raw text file had 141 lines because `'Hardware \ndevelopment'` contains an embedded newline inside 4 quoted CSV cells, leaving **136 valid rows** in the published Mendeley CSV. Removing **2 exact duplicate rows** (identical even in `Priority`) left **134 unique stories**, matching the paper's unique-story rule. We report this transparently and never fabricate rows.

3. **How did you handle `Experience` values like `"[24,36]"` and `"1 to 2"`?**  
   We parsed range strings to their numeric midpoints (`'1 to 2'` → `1.5`, `'[12,24]'` → `18.0`, `'[24,36]'` → `30.0` months). Notice `30.0` matches the paper’s reported maximum `Experience` of `30` months in Table 2.

4. **Why did you use One-Hot Encoding instead of Label Encoding for model input?**  
   Categories like `PL` (`Java`, `C#`, `Python`) and `dbms` (`Firebase`, `SQL`) are **nominal** with no natural order. Label Encoding would invent fake numeric ordering (e.g., `Swift > Java`). One-Hot Encoding avoids that bias. *(Ordinal integer encoding was used only temporarily inside `DriverMISelector` for Ross's mixed discrete MI scoring!)*

5. **Why did you add `StandardScaler` when the paper didn’t emphasize it?**  
   **KNN** uses Euclidean distance and **MLP** uses gradient descent—without scaling, a large-range feature like `Experience` (`1–30`) dominates a small feature like `Size` (`1–5`) or binary `externalhardware` (`0/1`). Scaling improved MLP substantially (`MAE 0.769`, `RMSE 1.234`).

6. **What is data leakage, and how did you prevent it?**  
   Data leakage happens when test-set information influences training (e.g., fitting a scaler or feature selector on the whole dataset *before* splitting). We wrapped `DriverMISelector` (MI + imputation + `StandardScaler` + `OneHotEncoder`) inside a Scikit-learn `Pipeline` so everything fits **strictly inside each CV training fold**.

7. **Why Mutual Information instead of Pearson correlation?**  
   Pearson correlation only captures **linear** relationships between numeric columns. Mutual Information captures **both linear and non-linear** dependency and works with discrete/categorical effort drivers too (e.g., it caught `platform` = `0.138`!).

8. **Why did your top-5 MI features differ slightly from the paper?**  
   Four drivers (`Size`, `Complexity`, `relatedtechnologies`, `platform`) appeared in `10/10` CV folds. Because our dataset is `134` deduplicated rows evaluated with leak-free in-fold MI, the 5th slot rotated among tightly spaced drivers (`PL`, `Priority`, `dbms`, `externalhardware`, `Experience`, `Teammembers`). On the full 134-row fit, `Teammembers` ranked 5th.

9. **Why did MLP alone beat your equal-weight Voting Ensemble slightly (`0.769` vs `0.783` MAE)?**  
   Because **KNN** under-predicts the 3 rare `21`-SP stories (neighbor averaging pulls them down to `~12` SP), giving KNN a much higher RMSE (`1.700`). An equal `1/3` average lets KNN pull MLP slightly back. However, the **Voting Ensemble achieved the lowest fold-to-fold variance** (`MSE std 1.632`, `RMSE std 0.597`), cut Extra Trees' MSE by `27.4%`, and strongly beat KNN!

10. **How did you avoid crashes when an unseen category appears in a test fold or the web app?**  
    By setting `OneHotEncoder(handle_unknown="ignore")`, unseen categories encode cleanly as all-zeros instead of throwing a `ValueError`. In Streamlit we also show an explicit caution banner.

11. **What are MAE, MSE, and RMSE?**  
    - **MAE:** Average absolute error in Story Points (easy to interpret).
    - **MSE:** Average squared error (penalizes large mistakes heavily).
    - **RMSE:** Square root of MSE (same unit as Story Points, sensitive to outliers like `21`-SP errors).  
    Lower is better for all three.

12. **Why did you use `10-fold` cross-validation instead of a single 80/20 split?**  
    With only `134` stories, a single 27-story test split depends heavily on luck. **10-fold CV** ensures every single user story is tested exactly once out-of-fold and reports mean ± std for honest reliability.

13. **Why did you keep the 5 `effort >= 13` IQR outliers instead of deleting them?**  
    They are **real large user stories** (`Size = 5`), not data-entry errors. Deleting them would hide the exact large-story risk novice teams need help identifying.

14. **Why did you use Joblib to save a single `Pipeline` object instead of separate model files?**  
    Saving the entire `Pipeline` (`DriverMISelector` + `VotingRegressor`) guarantees training and inference apply the **exact same** selected features, scaler means/stds, and One-Hot columns—eliminating training-serving skew.

15. **What is one key improvement you would do with more time?**  
    First, collect more `13–21` SP stories to reduce target skewness (`3.32`); second, compare a **weighted/stacking ensemble** (higher weight on MLP & ET) against the equal-weight Voting Regressor; third, add NLP features from raw user-story text.
