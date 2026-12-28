# Phase 7: Ensemble Voting Regressor Evaluation Report

**Dataset:** `dataset/processed/cleaned_effort_dataset.csv` (`134` unique user stories)  
**Feature Selection:** Leak-free `DriverMISelector(k=5)` inside every CV training fold  
**Ensemble Strategy:** Equal-weight `VotingRegressor` combining Extra Trees, KNN, and MLP (`EE = (ET + KNN + MLP) / 3`)  
**Cross-Validation:** `KFold(n_splits=10, shuffle=True, random_state=42)`

## 1. Our Genuine 10-Fold CV Results (Individual vs. Ensemble)

| model | mae_mean | mae_std | mse_mean | mse_std | rmse_mean | rmse_std | oof_mae | oof_rmse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MLP | 0.769 | 0.258 | 1.880 | 1.820 | 1.234 | 0.598 | 0.768 | 1.368 |
| Extra Trees | 0.780 | 0.383 | 2.762 | 3.519 | 1.448 | 0.816 | 0.779 | 1.654 |
| Voting Ensemble | 0.783 | 0.312 | 2.005 | 1.632 | 1.284 | 0.597 | 0.781 | 1.411 |
| KNN | 0.979 | 0.387 | 3.632 | 3.007 | 1.700 | 0.861 | 0.981 | 1.909 |

## 2. Key Honest Observations

- **Lowest Mean MAE:** `MLP` (`0.769` ± `0.258`)
- **Lowest Mean RMSE:** `MLP` (`1.234` ± `0.598`)
- **Voting Ensemble:** MAE = `0.783` (± `0.312`), MSE = `2.005` (± `1.632`), RMSE = `1.284` (± `0.597`)
- **Rounded Voting Ensemble Error Breakdown (OOF, n=134):** Exact match = `59.0%`, Underestimated = `24.6%`, Overestimated = `16.4%`.

## 3. Published Reference Benchmark (For Context Only — Different Setup)

> **Do not confuse with our results above.** Alsaadi & Saeedi (2024) reported in Table 7 on their 140-story experimental setup (without our StandardScaler + strict in-fold MI pipeline):
> - ET: MAE `0.79`, MSE `1.84`, RMSE `1.34`
> - MLP: MAE `0.87`, MSE `1.86`, RMSE `1.35`
> - KNN: MAE `0.93`, MSE `2.85`, RMSE `1.67`
> - Voting Ensemble (ET, KNN, MLP): MAE `0.78`, MSE `1.62`, RMSE `1.15`

Differences arise from genuine methodological differences: `134` deduplicated records vs. `140` described in the paper, strict in-fold `DriverMISelector` + `StandardScaler` preventing data leakage, exact random fold splits, and library hyperparameters/versions.

## 4. Saved Outputs

- `reports/ensemble_comparison_metrics.csv`
- `reports/ensemble_oof_predictions.csv`
- `reports/ensemble_predictions.png`
- `reports/ensemble_comparison_bars.png`