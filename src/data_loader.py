"""
data_loader.py — Load and validate the raw supply chain dataset.
"""

import pandas as pd
import sys
from pathlib import Path

# Allow running from any working directory
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import RAW_DATA_FILE, NUMERIC_COLS, CATEGORICAL_COLS


def load_raw_data(path=None) -> pd.DataFrame:
    """Load raw CSV and do minimal validation."""
    fpath = Path(path) if path else RAW_DATA_FILE
    if not fpath.exists():
        raise FileNotFoundError(
            f"Raw data not found at {fpath}. "
            "Run: python scripts/download_data.py"
        )
    df = pd.read_csv(fpath)
    print(f"[data_loader] Loaded {df.shape[0]:,} rows x {df.shape[1]} cols from {fpath.name}")
    _validate(df)
    return df


def _validate(df: pd.DataFrame):
    """Basic integrity checks."""
    if df.empty:
        raise ValueError("Dataset is empty.")
    missing_pct = df.isnull().mean() * 100
    cols_with_missing = missing_pct[missing_pct > 0]
    if not cols_with_missing.empty:
        print("[data_loader] Columns with missing values:")
        for col, pct in cols_with_missing.items():
            print(f"  {col}: {pct:.1f}%")
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        print(f"[data_loader] Warning: {duplicates} duplicate rows detected.")
    print(f"[data_loader] Validation complete. Shape: {df.shape}")


def get_summary(df: pd.DataFrame) -> dict:
    """Return a summary dict for reporting."""
    return {
        "n_rows": df.shape[0],
        "n_cols": df.shape[1],
        "missing_total": df.isnull().sum().sum(),
        "duplicates": df.duplicated().sum(),
        "numeric_cols": [c for c in NUMERIC_COLS if c in df.columns],
        "categorical_cols": [c for c in CATEGORICAL_COLS if c in df.columns],
    }
