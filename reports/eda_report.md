# Phase 3: Exploratory Data Analysis (EDA) Report

**Raw Dataset:** `dataset/raw/Effort estimation_dataset.csv`  
**Rows × Columns:** `136` rows × `13` columns (`12` effort drivers + target `effort`)  
**Missing Values:** `0`  
**Exact Duplicate Rows:** `2` duplicate rows (`4` rows involved)

> **Note on dataset size:** The paper text (Alsaadi & Saeedi, 2024) mentions 140 user stories, while the published Mendeley CSV contains **136** valid user-story records. All metrics below come strictly from these 136 genuine records.
> **Note on EDA cleaning:** Whitespace/newlines and `Experience` ranges (`'1 to 2'` → `1.5`, `'[12,24]'` → `18`, `'[24,36]'` → `30`) were normalized **in memory only** for accurate analysis. The raw CSV remains untouched.

## 1. Descriptive Statistics (Numerical Features & Target)

| Feature | count | mean | std | min | median | max |
| --- | --- | --- | --- | --- | --- | --- |
| Teammembers | 136.00 | 2.94 | 0.55 | 2.00 | 3.00 | 4.00 |
| Experience | 136.00 | 14.64 | 8.72 | 1.00 | 12.00 | 30.00 |
| Size | 136.00 | 2.79 | 1.23 | 1.00 | 3.00 | 5.00 |
| Complexity | 136.00 | 2.60 | 1.21 | 1.00 | 2.50 | 5.00 |
| Priority | 136.00 | 4.90 | 3.12 | 1.00 | 4.00 | 13.00 |
| Noftasks | 136.00 | 3.28 | 1.22 | 1.00 | 3.00 | 7.00 |
| effort | 136.00 | 3.70 | 3.40 | 1.00 | 3.00 | 21.00 |

## 2. Target Variable (`effort`) Distribution

| Story Points | Count | Percentage |
| --- | --- | --- |
| 1 | 21 | 15.4% |
| 2 | 33 | 24.3% |
| 3 | 44 | 32.4% |
| 5 | 23 | 16.9% |
| 8 | 10 | 7.4% |
| 13 | 2 | 1.5% |
| 21 | 3 | 2.2% |

- **Skewness of `effort`:** `3.32` (strongly right-skewed — mostly `1–5` SP, rare `13` and `21` SP).

## 3. Pearson Correlation With `effort` (Numerical + Binary)

| Feature | Correlation with `effort` |
| --- | --- |
| Size | 0.693 |
| Complexity | 0.661 |
| externalhardware | 0.233 |
| Noftasks | -0.078 |
| Priority | -0.109 |
| Teammembers | -0.135 |
| Experience | -0.204 |

## 4. Outlier Check (1.5 × IQR Rule)

| Feature | IQR Outlier Count |
| --- | --- |
| Teammembers | 42 |
| Experience | 0 |
| Size | 0 |
| Complexity | 12 |
| Priority | 0 |
| Noftasks | 0 |
| effort | 5 |

*(High `effort` values like `13` and `21` are genuine large user stories, not sensor errors — we should document them rather than blindly deleting them!)*

## 5. High-Effort User Stories (`effort >= 13`)

| Teammembers | Experience | Size | Complexity | Priority | Noftasks | PL | developmenttype | platform | externalhardware | relatedtechnologies | dbms | effort |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 1.00 | 5 | 5 | 2 | 2 | C# | M | IOS | 0 | AR | Placenote | 21 |
| 2 | 1.00 | 5 | 4 | 3 | 2 | C# | M | IOS | 0 | AR | Placenote | 21 |
| 2 | 1.00 | 5 | 5 | 4 | 1 | C# | M | IOS | 0 | Voice recognition | none | 21 |
| 3 | 6.00 | 5 | 3 | 1 | 5 | Python | Deep Learning Model | Google Colab | 1 | Computer vision | none | 13 |
| 4 | 12.00 | 5 | 5 | 1 | 3 | Java | M | Android Studio | 1 | Computer vision | SQL | 13 |

## 6. Domain Check: `'LBT'` vs `'Location'` in `relatedtechnologies`

- Rows with `'LBT'`: **2**
- Rows with `'Location'`: **18**

### `'LBT'` rows
| Teammembers | Experience | Size | Complexity | Priority | Noftasks | PL | developmenttype | platform | externalhardware | relatedtechnologies | dbms | effort |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 6.00 | 3 | 4 | 1 | 2 | Java | M | Android Studio | 0 | LBT | SQL | 5 |
| 3 | 6.00 | 4 | 4 | 1 | 3 | Java | M | Android Studio | 0 | LBT | SQL | 8 |

### `'Location'` rows
| Teammembers | Experience | Size | Complexity | Priority | Noftasks | PL | developmenttype | platform | externalhardware | relatedtechnologies | dbms | effort |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | 6.00 | 4 | 4 | 4 | 5 | Java | M | Android Studio | 0 | Location | Firebase | 5 |
| 3 | 6.00 | 2 | 3 | 6 | 2 | Java | M | Android Studio | 0 | Location | Firebase | 2 |
| 3 | 6.00 | 3 | 2 | 8 | 3 | Java | M | Android Studio | 0 | Location | Firebase | 2 |
| 3 | 24.00 | 5 | 4 | 5 | 4 | Java | M | Android Studio | 1 | Location | Firebase | 5 |
| 3 | 24.00 | 4 | 4 | 9 | 4 | Java | M | Android Studio | 0 | Location | Firebase | 5 |
| 4 | 12.00 | 2 | 3 | 9 | 5 | Java | M | Android Studio | 0 | Location | SQL | 3 |
| 4 | 12.00 | 2 | 2 | 8 | 3 | Java | M | Android Studio | 0 | Location | SQL | 3 |
| 3 | 12.00 | 3 | 2 | 1 | 4 | Java | M | Android Studio | 0 | Location | Firebase | 3 |
| 3 | 12.00 | 4 | 4 | 3 | 5 | Java | M | Android Studio | 0 | Location | Firebase | 5 |
| 3 | 12.00 | 4 | 5 | 4 | 4 | Java | M | Android Studio | 0 | Location | Firebase | 5 |
| 3 | 12.00 | 3 | 3 | 5 | 3 | Java | M | Android Studio | 0 | Location | Firebase | 2 |
| 3 | 12.00 | 5 | 5 | 6 | 5 | Java | M | Android Studio | 1 | Location | Firebase | 5 |
| 3 | 12.00 | 3 | 3 | 7 | 4 | Java | M | Android Studio | 1 | Location | Firebase | 2 |
| 3 | 12.00 | 2 | 2 | 8 | 4 | Java | M | Android Studio | 0 | Location | Firebase | 2 |
| 3 | 12.00 | 1 | 1 | 11 | 3 | Java | M | Android Studio | 0 | Location | Firebase | 3 |
| 3 | 12.00 | 4 | 3 | 3 | 1 | html | M | Android Studio | 0 | Location | SQL | 5 |
| 3 | 6.00 | 4 | 4 | 3 | 7 | Java | M | Android Studio | 1 | Location | Firebase | 5 |
| 4 | 12.00 | 5 | 5 | 4 | 3 | Java | M | Android Studio | 0 | Location | Firebase | 5 |

## 7. Exact Duplicate Rows in Raw Dataset

| Teammembers | Experience | Size | Complexity | Priority | Noftasks | PL | developmenttype | platform | externalhardware | relatedtechnologies | dbms | effort |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | 12 | 1 | 1 | 9 | 2 | Java | M | Android Studio | 0 | 0 | none | 1 |
| 4 | 12 | 1 | 1 | 9 | 2 | Java | M | Android Studio | 0 | 0 | none | 1 |
| 3 | 6 | 1 | 1 | 3 | 3 | Java | M | Android Studio | 0 | 0 | SQL | 1 |
| 3 | 6 | 1 | 1 | 3 | 3 | Java | M | Android Studio | 0 | 0 | SQL | 1 |

## 8. Categorical Value Counts (After Whitespace/Newline Cleanup)

### `PL` (5 unique)
| Value | Count |
| --- | --- |
| Java | 92 |
| C# | 30 |
| html | 9 |
| Python | 4 |
| Swift | 1 |

### `developmenttype` (5 unique)
| Value | Count |
| --- | --- |
| M | 129 |
| Hardware development | 4 |
| web | 1 |
| Deep Learning Model | 1 |
| database | 1 |

### `platform` (6 unique)
| Value | Count |
| --- | --- |
| Android Studio | 120 |
| IOS | 5 |
| .net | 4 |
| Unity | 3 |
| Python | 3 |
| Google Colab | 1 |

### `externalhardware` (2 unique)
| Value | Count |
| --- | --- |
| 0 | 118 |
| 1 | 18 |

### `relatedtechnologies` (9 unique)
| Value | Count |
| --- | --- |
| none | 76 |
| AR | 22 |
| Location | 18 |
| AI | 7 |
| IoT | 5 |
| Computer vision | 3 |
| Voice recognition | 2 |
| LBT | 2 |
| Gamification | 1 |

### `dbms` (6 unique)
| Value | Count |
| --- | --- |
| Firebase | 60 |
| SQL | 41 |
| none | 18 |
| Vuforia | 11 |
| Unity | 4 |
| Placenote | 2 |

## 9. Generated Charts (`reports/eda/`)

- `01_effort_distribution.png` — Story Points distribution (imbalance check)
- `02_numerical_histograms.png` — Numerical driver histograms
- `03_categorical_bar_charts.png` — Categorical & binary driver bar charts
- `04_outliers_boxplots.png` — IQR boxplots
- `05_correlation_heatmap.png` — Pearson correlation heatmap
- `06_effort_by_drivers.png` — Effort vs. Size, Complexity, and Number of tasks