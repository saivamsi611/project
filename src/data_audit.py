"""
Phase 2 - Step 3: Initial Dataset Audit
Loads the untouched raw CSV dataset and inspects structure, data types,
missing values, duplicates, unique values, and the target column (`effort`).
"""

from pathlib import Path
import pandas as pd

# Build a reliable path relative to this script's location
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "dataset" / "raw" / "Effort estimation_dataset.csv"


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {DATA_PATH}")

    # Load the CSV file without modifying anything
    df = pd.read_csv(DATA_PATH)

    print("=" * 60)
    print("DATASET OVERVIEW")
    print("=" * 60)
    print(f"File path : {DATA_PATH}")
    print(f"Shape     : {df.shape[0]} rows x {df.shape[1]} columns")

    print("\nFIRST 5 ROWS:")
    print(df.head().to_string())

    print("\nCOLUMN NAMES AND DATA TYPES:")
    print(df.dtypes)

    print("\nMISSING VALUES PER COLUMN:")
    print(df.isna().sum())

    print(f"\nEXACT DUPLICATE ROWS: {df.duplicated().sum()}")
    if df.duplicated().sum() > 0:
        print(df[df.duplicated(keep=False)].to_string())

    print("\nUNIQUE VALUES PER COLUMN (for checking typos, spaces, or mixed types):")
    for col in df.columns:
        unique_vals = df[col].unique()
        print(f"  - {col} ({len(unique_vals)} unique): {sorted(map(str, unique_vals))}")

    print("\nTARGET COLUMN ('effort') DISTRIBUTION:")
    print(df["effort"].value_counts().sort_index())
    print("\nTARGET SUMMARY:")
    print(df["effort"].describe())


if __name__ == "__main__":
    main()
