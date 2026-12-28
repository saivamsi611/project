# Phase 5: Feature Selection Report (Mutual Information)

**Validation Protocol:** Leak-free **10-fold CV** (`KFold(n_splits=10, shuffle=True, random_state=42)`).  
In **every** fold, `DriverMISelector` computes Ross's mixed discrete/continuous Mutual Information, selects the top `K` effort drivers, and fits scaling + One-Hot Encoding **strictly on the training fold**.

## 1. Mutual Information Ranking Across 10 Training Folds

| Effort Driver | mean_mi | std_mi | top5_freq |
| --- | --- | --- | --- |
| Size | 0.740 | 0.053 | 10 |
| Complexity | 0.715 | 0.047 | 10 |
| relatedtechnologies | 0.302 | 0.079 | 10 |
| platform | 0.138 | 0.034 | 10 |
| PL | 0.083 | 0.076 | 4 |
| Priority | 0.081 | 0.086 | 3 |
| dbms | 0.067 | 0.041 | 1 |
| externalhardware | 0.055 | 0.026 | 1 |
| Experience | 0.049 | 0.036 | 1 |
| Teammembers | 0.024 | 0.034 | 0 |
| developmenttype | 0.011 | 0.014 | 0 |
| Noftasks | 0.011 | 0.013 | 0 |

*(Note: `top5_freq` counts how many of the 10 training folds ranked that driver inside the top 5.)*

## 2. 10-Fold CV MAE by K Features

| Model | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Extra Trees | 0.780 | 0.777 | 0.780 | 0.834 | 0.893 | 0.891 | 0.858 | 0.875 | 0.860 | 0.861 |
| KNN | 0.946 | 0.959 | 0.979 | 0.997 | 1.041 | 1.087 | 1.097 | 1.089 | 1.147 | 1.168 |
| MLP | 0.975 | 0.857 | 0.769 | 0.834 | 0.918 | 0.874 | 0.840 | 0.860 | 0.783 | 0.853 |

## 3. 10-Fold CV MSE by K Features

| Model | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Extra Trees | 3.725 | 2.245 | 2.762 | 3.987 | 4.436 | 4.069 | 4.219 | 4.111 | 4.175 | 4.087 |
| KNN | 4.297 | 4.268 | 3.632 | 3.644 | 3.858 | 4.108 | 3.978 | 3.824 | 4.291 | 4.543 |
| MLP | 4.655 | 2.541 | 1.880 | 2.346 | 2.844 | 2.245 | 2.074 | 2.310 | 1.623 | 1.848 |

## 4. 10-Fold CV RMSE by K Features

| Model | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Extra Trees | 1.477 | 1.348 | 1.448 | 1.677 | 1.818 | 1.774 | 1.781 | 1.774 | 1.772 | 1.742 |
| KNN | 1.738 | 1.768 | 1.700 | 1.731 | 1.782 | 1.853 | 1.812 | 1.780 | 1.918 | 1.970 |
| MLP | 1.743 | 1.395 | 1.234 | 1.368 | 1.523 | 1.389 | 1.308 | 1.380 | 1.189 | 1.279 |

## 5. Average Error Across the 3 Models by K

| K | mae | mse | rmse |
| --- | --- | --- | --- |
| 3 | 0.901 | 4.225 | 1.653 |
| 4 | 0.864 | 3.018 | 1.504 |
| 5 | 0.843 | 2.758 | 1.460 |
| 6 | 0.889 | 3.326 | 1.592 |
| 7 | 0.951 | 3.713 | 1.708 |
| 8 | 0.951 | 3.474 | 1.672 |
| 9 | 0.932 | 3.424 | 1.634 |
| 10 | 0.942 | 3.415 | 1.645 |
| 11 | 0.930 | 3.363 | 1.626 |
| 12 | 0.961 | 3.492 | 1.664 |

## 6. Recommended `K` for Modeling: **`K = 5`**

- Selected strictly from **our own leak-free 10-fold CV results** (lowest average MAE across ET, KNN, and MLP: `0.843`, average RMSE: `1.460`).
- For comparison only, Alsaadi & Saeedi (2024) reported selecting `K = 5` (*Size, Complexity, relatedtechnologies, externalhardware, Experience*) on their original setup.

## 7. Saved Outputs

- `reports/feature_selection_mi.png` — MI ranking bar chart (mean ± std across 10 folds)
- `reports/feature_selection_k_sweep.png` — MAE & RMSE vs. `K` chart
- `reports/k_sweep_results.csv` — full numeric results table