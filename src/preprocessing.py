"""
Phase 4: Data Preprocessing Module
Provides:
1. Static, row-independent cleaning of the raw dataset (saved to dataset/processed/).
2. Reusable Scikit-learn ColumnTransformer builders (fitted ONLY inside CV folds
   to prevent data leakage).

Shared by feature_selection.py, train_models.py, ensemble.py, evaluation.py, and app.py.
"""

from pathlib import Path
import re
from typing import Iterable, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "dataset" / "raw" / "Effort estimation_dataset.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "dataset" / "processed" / "cleaned_effort_dataset.csv"

NUMERIC_FEATURES = [
    "Teammembers",
    "Experience",
    "Size",
    "Complexity",
    "Priority",
    "Noftasks",
]
BINARY_FEATURES = [
    "externalhardware",
]
CATEGORICAL_FEATURES = [
    "PL",
    "developmenttype",
    "platform",
    "relatedtechnologies",
    "dbms",
]
ALL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "effort"


def parse_experience(value: object) -> float:
    """Convert experience strings ('24', '1 to 2', '[12,24]', '[24,36]') to numeric months."""
    text = str(value).strip()
    if text.startswith("[") and text.endswith("]"):
        nums = [float(x) for x in text[1:-1].split(",")]
        return float(np.mean(nums))
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s+to\s+(\d+(?:\.\d+)?)", text, flags=re.IGNORECASE)
    if match:
        return (float(match.group(1)) + float(match.group(2))) / 2.0
    return float(text)


def normalize_text(value: object) -> str:
    """Collapse embedded newlines/multiple spaces and trim leading/trailing spaces."""
    return re.sub(r"\s+", " ", str(value)).strip()


def load_raw_dataset(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the untouched raw CSV dataset."""
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {path}")
    return pd.read_csv(path)


def clean_dataset(raw_df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """
    Apply static, row-independent cleaning (safe before train/test splitting):
    - Normalize whitespace/newlines in categorical columns.
    - Convert '0' in relatedtechnologies to 'none'.
    - Keep 'LBT' separate (do not silently relabel without author confirmation).
    - Convert Experience range strings to numeric midpoints (months).
    - Ensure numeric/binary columns use numeric dtypes.
    - Optionally drop exact duplicate rows (paper acceptance criterion: unique stories).
    """
    df = raw_df.copy()

    # Keep only expected columns in a consistent order
    df = df[ALL_FEATURES + [TARGET_COLUMN]].copy()

    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].apply(normalize_text)

    df["relatedtechnologies"] = df["relatedtechnologies"].replace({"0": "none"})
    df["Experience"] = df["Experience"].apply(parse_experience)

    for col in NUMERIC_FEATURES + BINARY_FEATURES + [TARGET_COLUMN]:
        df[col] = pd.to_numeric(df[col], errors="raise")

    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)

    return df


def save_cleaned_dataset(df: pd.DataFrame, path: Path = PROCESSED_DATA_PATH) -> Path:
    """Save the cleaned CSV dataset inside dataset/processed/."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_cleaned_dataset(path: Path = PROCESSED_DATA_PATH) -> pd.DataFrame:
    """Load the cleaned CSV (creating it from raw if missing)."""
    if not path.exists():
        cleaned = clean_dataset(load_raw_dataset(), drop_duplicates=True)
        save_cleaned_dataset(cleaned, path)
    return pd.read_csv(path)


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate the 12 input effort drivers (X) from target Story Points (y)."""
    X = df[ALL_FEATURES].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def build_preprocessor(selected_features: Iterable[str] | None = None) -> ColumnTransformer:
    """
    Build an unfitted Scikit-learn ColumnTransformer.
    Always fit this inside a Pipeline / CV training fold to prevent data leakage!

    - Numeric features: median imputation + StandardScaler (important for KNN & MLP).
    - Binary feature (externalhardware): most-frequent imputation (kept as 0/1).
    - Categorical features: most-frequent imputation + OneHotEncoder(handle_unknown='ignore').
    """
    if selected_features is None:
        chosen = list(ALL_FEATURES)
    else:
        chosen = list(selected_features)
        unknown = [c for c in chosen if c not in ALL_FEATURES]
        if unknown:
            raise ValueError(f"Unknown feature names: {unknown}")

    num_cols = [c for c in NUMERIC_FEATURES if c in chosen]
    bin_cols = [c for c in BINARY_FEATURES if c in chosen]
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in chosen]

    transformers = []
    if num_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, num_cols))

    if bin_cols:
        bin_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
            ]
        )
        transformers.append(("bin", bin_pipe, bin_cols))

    if cat_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_feature_dropdown_options(df: pd.DataFrame) -> dict[str, list[str]]:
    """Return sorted unique values for each categorical driver (useful for Streamlit UI)."""
    return {col: sorted(df[col].astype(str).unique().tolist()) for col in CATEGORICAL_FEATURES}


def main() -> None:
    raw_df = load_raw_dataset()
    cleaned_df = clean_dataset(raw_df, drop_duplicates=True)
    saved_path = save_cleaned_dataset(cleaned_df)

    print("=" * 60)
    print("PREPROCESSING SUMMARY")
    print("=" * 60)
    print(f"Raw shape     : {raw_df.shape[0]} rows x {raw_df.shape[1]} columns")
    print(f"Cleaned shape : {cleaned_df.shape[0]} rows x {cleaned_df.shape[1]} columns")
    print(f"Duplicates dropped : {raw_df.shape[0] - cleaned_df.shape[0]}")
    print(f"Missing values     : {int(cleaned_df.isna().sum().sum())}")
    print(f"Saved cleaned CSV  : {saved_path}")

    print("\nCLEANED COLUMN DTYPES:")
    print(cleaned_df.dtypes)

    print("\nCLEANED CATEGORICAL UNIQUE COUNTS:")
    for col in CATEGORICAL_FEATURES:
        vals = sorted(cleaned_df[col].unique().tolist())
        print(f"  - {col} ({len(vals)}): {vals}")

    # Smoke-test the leak-free ColumnTransformer on an 80/20 split
    X, y = split_features_target(cleaned_df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)  # transform ONLY (no fit on test!)

    print("\nLEAK-FREE PREPROCESSOR SMOKE TEST (80/20 split):")
    print(f"  - X_train before : {X_train.shape} -> after : {X_train_t.shape}")
    print(f"  - X_test  before : {X_test.shape} -> after : {X_test_t.shape}")
    print(f"  - NaNs after transform: train={np.isnan(X_train_t).sum()}, test={np.isnan(X_test_t).sum()}")
    print(f"  - Encoded feature count: {len(preprocessor.get_feature_names_out())}")
    print("  - Sample transformed feature names:", list(preprocessor.get_feature_names_out()[:12]))


if __name__ == "__main__":
    main()
