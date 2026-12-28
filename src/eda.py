"""
Phase 3: Exploratory Data Analysis (EDA)
Reads the untouched raw dataset, normalizes formatting in memory ONLY for
accurate plotting/statistics (without overwriting dataset/raw), saves charts
to reports/eda/, and generates reports/eda_report.md from real computed stats.
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend so scripts run cleanly on Windows
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "dataset" / "raw" / "Effort estimation_dataset.csv"
EDA_DIR = PROJECT_ROOT / "reports" / "eda"
REPORT_PATH = PROJECT_ROOT / "reports" / "eda_report.md"

NUM_FEATURES = [
    "Teammembers",
    "Experience",
    "Size",
    "Complexity",
    "Priority",
    "Noftasks",
]
CAT_FEATURES = [
    "PL",
    "developmenttype",
    "platform",
    "externalhardware",
    "relatedtechnologies",
    "dbms",
]
TARGET = "effort"


def parse_experience(value: object) -> float:
    """Convert experience strings like '24', '1 to 2', '[12,24]', '[24,36]' to numeric months."""
    text = str(value).strip()
    if text.startswith("[") and text.endswith("]"):
        nums = [float(x) for x in text[1:-1].split(",")]
        return float(np.mean(nums))
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s+to\s+(\d+(?:\.\d+)?)", text, flags=re.IGNORECASE)
    if match:
        return (float(match.group(1)) + float(match.group(2))) / 2.0
    return float(text)


def clean_for_eda(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Return an in-memory normalized copy for accurate EDA (raw CSV stays untouched)."""
    df = raw_df.copy()

    # Collapse internal newlines/multiple spaces and trim whitespace in text columns
    for col in ["PL", "developmenttype", "platform", "relatedtechnologies", "dbms"]:
        df[col] = df[col].astype(str).apply(lambda s: re.sub(r"\s+", " ", s).strip())

    # Convert Experience range strings to numeric midpoints
    df["Experience"] = df["Experience"].apply(parse_experience)

    # Display '0' in relatedtechnologies as 'none' for clearer charts
    df["relatedtechnologies"] = df["relatedtechnologies"].replace({"0": "none"})
    return df


def plot_effort_distribution(df: pd.DataFrame) -> None:
    counts = df[TARGET].value_counts().sort_index()
    total = len(df)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(counts.index.astype(str), counts.values, color="#2563eb", edgecolor="#1e3a8a")
    for bar, count in zip(bars, counts.values):
        pct = count / total * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.8,
            f"{count}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_title("Distribution of Actual Effort (Fibonacci Story Points)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Story Points (effort)")
    ax.set_ylabel("Number of User Stories")
    ax.set_ylim(0, counts.max() * 1.2)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(EDA_DIR / "01_effort_distribution.png", dpi=150)
    plt.close(fig)


def plot_numerical_histograms(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, col in zip(axes.ravel(), NUM_FEATURES):
        ax.hist(df[col], bins=10, color="#0ea5e9", edgecolor="white", alpha=0.9)
        ax.set_title(col, fontsize=11, fontweight="bold")
        ax.set_xlabel("Value")
        ax.set_ylabel("Frequency")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.suptitle("Distributions of Numerical Effort Drivers", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "02_numerical_histograms.png", dpi=150)
    plt.close(fig)


def plot_categorical_bars(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for ax, col in zip(axes.ravel(), CAT_FEATURES):
        counts = df[col].astype(str).value_counts().sort_values(ascending=True)
        ax.barh(counts.index, counts.values, color="#10b981", edgecolor="#065f46")
        ax.set_title(col, fontsize=11, fontweight="bold")
        ax.set_xlabel("Count")
        for y_idx, val in enumerate(counts.values):
            ax.text(val + 0.5, y_idx, str(val), va="center", fontsize=8.5)
        ax.set_xlim(0, counts.max() * 1.18)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.suptitle("Distributions of Categorical & Binary Effort Drivers", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "03_categorical_bar_charts.png", dpi=150)
    plt.close(fig)


def plot_boxplots(df: pd.DataFrame) -> dict[str, int]:
    cols = NUM_FEATURES + [TARGET]
    iqr_outliers: dict[str, int] = {}
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, col in zip(axes.ravel(), cols):
        series = df[col].dropna()
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_outliers[col] = int(((series < lower) | (series > upper)).sum())
        ax.boxplot(series, tick_labels=[col], patch_artist=True, boxprops=dict(facecolor="#f59e0b", alpha=0.7))
        ax.set_title(f"{col}\n(IQR outliers: {iqr_outliers[col]})", fontsize=10, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    axes.ravel()[-1].axis("off")  # 7 plots in a 2x4 grid
    fig.suptitle("Outlier Inspection (IQR Rule) for Numerical Features & Target", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "04_outliers_boxplots.png", dpi=150)
    plt.close(fig)
    return iqr_outliers


def plot_correlation_heatmap(df: pd.DataFrame) -> pd.DataFrame:
    cols = NUM_FEATURES + ["externalhardware", TARGET]
    corr = df[cols].corr(method="pearson")
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=35, ha="right", fontsize=9.5)
    ax.set_yticklabels(cols, fontsize=9.5)
    for i in range(len(cols)):
        for j in range(len(cols)):
            val = corr.values[i, j]
            text_color = "white" if abs(val) > 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=9)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Pearson Correlation")
    ax.set_title("Correlation Heatmap (Numerical Drivers & Target)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "05_correlation_heatmap.png", dpi=150)
    plt.close(fig)
    return corr


def plot_effort_relationships(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, col in zip(axes, ["Size", "Complexity", "Noftasks"]):
        groups = sorted(df[col].unique())
        data = [df.loc[df[col] == g, TARGET].values for g in groups]
        ax.boxplot(data, tick_labels=[str(g) for g in groups], patch_artist=True, boxprops=dict(facecolor="#6366f1", alpha=0.65))
        ax.set_title(f"Effort vs. {col}", fontsize=11, fontweight="bold")
        ax.set_xlabel(col)
        ax.set_ylabel("Story Points (effort)")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.suptitle("How Actual Effort Varies With Key Ordinal/Count Drivers", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "06_effort_by_drivers.png", dpi=150)
    plt.close(fig)


def df_to_markdown_table(df: pd.DataFrame, index_name: str | None = None) -> str:
    """Simple dependency-free DataFrame-to-Markdown formatter (avoids requiring tabulate)."""
    temp = df.copy()
    if index_name is not None:
        temp.insert(0, index_name, temp.index)
    headers = [str(c) for c in temp.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in temp.itertuples(index=False, name=None):
        formatted = [f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v) for v in row]
        lines.append("| " + " | ".join(formatted) + " |")
    return "\n".join(lines)


def write_report(
    raw_df: pd.DataFrame,
    df: pd.DataFrame,
    corr: pd.DataFrame,
    iqr_outliers: dict[str, int],
) -> None:
    desc = df[NUM_FEATURES + [TARGET]].describe().T[["count", "mean", "std", "min", "50%", "max"]]
    desc = desc.rename(columns={"50%": "median"})
    effort_counts = df[TARGET].value_counts().sort_index()
    effort_corr = corr[TARGET].drop(TARGET).sort_values(ascending=False)

    lbt_rows = df[df["relatedtechnologies"].str.upper() == "LBT"]
    loc_rows = df[df["relatedtechnologies"].str.lower() == "location"]
    dup_rows = raw_df[raw_df.duplicated(keep=False)]
    extreme_rows = df[df[TARGET] >= 13]

    lines = [
        "# Phase 3: Exploratory Data Analysis (EDA) Report",
        "",
        f"**Raw Dataset:** `dataset/raw/Effort estimation_dataset.csv`  ",
        f"**Rows × Columns:** `{raw_df.shape[0]}` rows × `{raw_df.shape[1]}` columns (`12` effort drivers + target `effort`)  ",
        f"**Missing Values:** `{int(raw_df.isna().sum().sum())}`  ",
        f"**Exact Duplicate Rows:** `{int(raw_df.duplicated().sum())}` duplicate rows (`{len(dup_rows)}` rows involved)",
        "",
        "> **Note on dataset size:** The paper text (Alsaadi & Saeedi, 2024) mentions 140 user stories, while the published Mendeley CSV contains **136** valid user-story records. All metrics below come strictly from these 136 genuine records.",
        "> **Note on EDA cleaning:** Whitespace/newlines and `Experience` ranges (`'1 to 2'` → `1.5`, `'[12,24]'` → `18`, `'[24,36]'` → `30`) were normalized **in memory only** for accurate analysis. The raw CSV remains untouched.",
        "",
        "## 1. Descriptive Statistics (Numerical Features & Target)",
        "",
        df_to_markdown_table(desc, index_name="Feature"),
        "",
        "## 2. Target Variable (`effort`) Distribution",
        "",
        "| Story Points | Count | Percentage |",
        "| --- | --- | --- |",
    ]
    for sp, count in effort_counts.items():
        lines.append(f"| {sp} | {count} | {count / len(df) * 100:.1f}% |")

    lines += [
        "",
        f"- **Skewness of `effort`:** `{df[TARGET].skew():.2f}` (strongly right-skewed — mostly `1–5` SP, rare `13` and `21` SP).",
        "",
        "## 3. Pearson Correlation With `effort` (Numerical + Binary)",
        "",
        "| Feature | Correlation with `effort` |",
        "| --- | --- |",
    ]
    for feat, r in effort_corr.items():
        lines.append(f"| {feat} | {r:.3f} |")

    lines += [
        "",
        "## 4. Outlier Check (1.5 × IQR Rule)",
        "",
        "| Feature | IQR Outlier Count |",
        "| --- | --- |",
    ]
    for feat, count in iqr_outliers.items():
        lines.append(f"| {feat} | {count} |")

    lines += [
        "",
        "*(High `effort` values like `13` and `21` are genuine large user stories, not sensor errors — we should document them rather than blindly deleting them!)*",
        "",
        "## 5. High-Effort User Stories (`effort >= 13`)",
        "",
        df_to_markdown_table(extreme_rows),
        "",
        "## 6. Domain Check: `'LBT'` vs `'Location'` in `relatedtechnologies`",
        "",
        f"- Rows with `'LBT'`: **{len(lbt_rows)}**",
        f"- Rows with `'Location'`: **{len(loc_rows)}**",
        "",
        "### `'LBT'` rows",
        df_to_markdown_table(lbt_rows),
        "",
        "### `'Location'` rows",
        df_to_markdown_table(loc_rows),
        "",
        "## 7. Exact Duplicate Rows in Raw Dataset",
        "",
        df_to_markdown_table(dup_rows),
        "",
        "## 8. Categorical Value Counts (After Whitespace/Newline Cleanup)",
        "",
    ]
    for col in CAT_FEATURES:
        vc = df[col].value_counts()
        lines.append(f"### `{col}` ({len(vc)} unique)")
        lines.append("| Value | Count |")
        lines.append("| --- | --- |")
        for val, cnt in vc.items():
            lines.append(f"| {val} | {cnt} |")
        lines.append("")

    lines += [
        "## 9. Generated Charts (`reports/eda/`)",
        "",
        "- `01_effort_distribution.png` — Story Points distribution (imbalance check)",
        "- `02_numerical_histograms.png` — Numerical driver histograms",
        "- `03_categorical_bar_charts.png` — Categorical & binary driver bar charts",
        "- `04_outliers_boxplots.png` — IQR boxplots",
        "- `05_correlation_heatmap.png` — Pearson correlation heatmap",
        "- `06_effort_by_drivers.png` — Effort vs. Size, Complexity, and Number of tasks",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(RAW_DATA_PATH)
    df = clean_for_eda(raw_df)

    plot_effort_distribution(df)
    plot_numerical_histograms(df)
    plot_categorical_bars(df)
    iqr_outliers = plot_boxplots(df)
    corr = plot_correlation_heatmap(df)
    plot_effort_relationships(df)
    write_report(raw_df, df, corr, iqr_outliers)

    print("EDA COMPLETE!")
    print(f"Charts saved to : {EDA_DIR}")
    print(f"Report saved to : {REPORT_PATH}")
    print("\nTop Pearson correlations with 'effort':")
    print(corr[TARGET].drop(TARGET).sort_values(ascending=False).round(3).to_string())
    print("\nIQR Outlier counts:")
    for k, v in iqr_outliers.items():
        print(f"  - {k}: {v}")
    print(f"\nEffort skewness: {df[TARGET].skew():.2f}")


if __name__ == "__main__":
    main()
