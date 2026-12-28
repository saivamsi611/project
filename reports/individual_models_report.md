# Phase 6: Individual ML Models Evaluation Report

**Dataset:** `dataset/processed/cleaned_effort_dataset.csv` (`134` unique user stories)  
**Feature Selection:** Leak-free `DriverMISelector(k=5)` inside every fold  
**Cross-Validation:** `KFold(n_splits=10, shuffle=True, random_state=42)`

## 1. Performance Summary (Our Genuine 10-Fold CV Results)

| model | mae_mean | mae_std | mse_mean | mse_std | rmse_mean | rmse_std | oof_mae | oof_rmse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MLP | 0.769 | 0.258 | 1.880 | 1.820 | 1.234 | 0.598 | 0.768 | 1.368 |
| Extra Trees | 0.780 | 0.383 | 2.762 | 3.519 | 1.448 | 0.816 | 0.779 | 1.654 |
| KNN | 0.979 | 0.387 | 3.632 | 3.007 | 1.700 | 0.861 | 0.981 | 1.909 |

## 2. Interpretation

- **Extra Trees (ET):** Ensemble of randomized decision trees; handles non-linear feature interactions well on small datasets.
- **KNN:** Predicts effort by averaging the 5 closest historical stories in scaled feature space; sensitive to rare high-effort stories (`13`, `21` SP).
- **MLP:** Feed-forward neural network (`64 → 32` hidden units) operating on standardized features + One-Hot categories.

## 3. Saved Artifacts

- `reports/individual_models_metrics.csv`
- `reports/individual_models_predictions.png`
- `reports/individual_models_comparison.png`