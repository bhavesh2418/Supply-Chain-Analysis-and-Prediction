"""
preprocessing.py — Clean, encode, and engineer features for the supply chain dataset.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    DATA_PROCESSED_DIR, MODELS_DIR,
    NUMERIC_COLS, CATEGORICAL_COLS,
    PRIMARY_TARGET, RANDOM_STATE
)


# ── 1. Clean ──────────────────────────────────────────────────────────────────

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates, fix dtypes, strip whitespace."""
    df = df.copy()
    df.drop_duplicates(inplace=True)

    # Strip whitespace from string columns
    str_cols = df.select_dtypes(include="object").columns
    for col in str_cols:
        df[col] = df[col].str.strip()

    # Coerce known numeric columns
    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    print(f"[preprocessing] After cleaning: {df.shape}")
    return df


# ── 2. Impute ─────────────────────────────────────────────────────────────────

def impute(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values: median for numeric, mode for categorical."""
    df = df.copy()
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"[preprocessing] Imputed '{col}' with median={median_val:.3f}")
    for col in df.select_dtypes(include="object").columns:
        if df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            print(f"[preprocessing] Imputed '{col}' with mode='{mode_val}'")
    return df


# ── 3. Engineer Features ──────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-driven engineered features."""
    df = df.copy()

    # Revenue per unit sold
    if "Revenue generated" in df.columns and "Number of products sold" in df.columns:
        df["Revenue_per_unit"] = df["Revenue generated"] / (df["Number of products sold"] + 1)

    # Profit margin proxy: (revenue - mfg cost) / revenue
    if "Revenue generated" in df.columns and "Manufacturing costs" in df.columns:
        df["Profit_margin_proxy"] = (
            (df["Revenue generated"] - df["Manufacturing costs"])
            / (df["Revenue generated"] + 1)
        )

    # Lead time ratio: lead time vs shipping time
    if "Lead times" in df.columns and "Shipping times" in df.columns:
        df["Lead_time_ratio"] = df["Lead times"] / (df["Shipping times"] + 1)

    # Stock-to-order ratio
    if "Stock levels" in df.columns and "Order quantities" in df.columns:
        df["Stock_to_order_ratio"] = df["Stock levels"] / (df["Order quantities"] + 1)

    # Shipping efficiency: inverse of (shipping cost / revenue)
    if "Shipping costs" in df.columns and "Revenue generated" in df.columns:
        df["Shipping_efficiency"] = df["Revenue generated"] / (df["Shipping costs"] + 1)

    # Cost per unit
    if "Manufacturing costs" in df.columns and "Number of products sold" in df.columns:
        df["Cost_per_unit"] = df["Manufacturing costs"] / (df["Number of products sold"] + 1)

    # Defect risk score: defect rate * order quantity
    if "Defect rates" in df.columns and "Order quantities" in df.columns:
        df["Defect_risk_score"] = df["Defect rates"] * df["Order quantities"]

    # Total supply chain cost
    if "Manufacturing costs" in df.columns and "Shipping costs" in df.columns:
        df["Total_supply_cost"] = df["Manufacturing costs"] + df["Shipping costs"]

    print(f"[preprocessing] After feature engineering: {df.shape}")
    return df


# ── 4. Encode ─────────────────────────────────────────────────────────────────

def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode categorical columns."""
    df = df.copy()
    le_dict = {}
    for col in df.select_dtypes(include="object").columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_dict[col] = le
        print(f"[preprocessing] Encoded '{col}' ({len(le.classes_)} classes)")
    return df, le_dict


# ── 5. Remove Outliers ────────────────────────────────────────────────────────

def remove_outliers_iqr(df: pd.DataFrame, cols: list, threshold: float = 3.0) -> pd.DataFrame:
    """Remove rows where any specified column exceeds threshold * IQR."""
    df = df.copy()
    original_len = len(df)
    for col in cols:
        if col not in df.columns:
            continue
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - threshold * IQR
        upper = Q3 + threshold * IQR
        df = df[(df[col] >= lower) & (df[col] <= upper)]
    removed = original_len - len(df)
    print(f"[preprocessing] Outlier removal: {removed} rows removed ({removed/original_len*100:.1f}%)")
    return df


# ── 6. Scale ──────────────────────────────────────────────────────────────────

def scale_features(X_train, X_test=None):
    """Fit StandardScaler on train and transform both sets."""
    scaler = StandardScaler()
    X_train_sc = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )
    if X_test is not None:
        X_test_sc = pd.DataFrame(
            scaler.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )
        return X_train_sc, X_test_sc, scaler
    return X_train_sc, scaler


# ── 7. Full Pipeline ──────────────────────────────────────────────────────────

def run_preprocessing_pipeline(df: pd.DataFrame, save: bool = True):
    """Run full preprocessing and return processed DataFrame."""
    df = clean_data(df)
    df = impute(df)
    df = engineer_features(df)
    df, le_dict = encode_categorical(df)

    if save:
        DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        out_path = DATA_PROCESSED_DIR / "supply_chain_processed.csv"
        df.to_csv(out_path, index=False)
        print(f"[preprocessing] Processed data saved to {out_path}")

    return df


def get_feature_matrix(df: pd.DataFrame, target: str = PRIMARY_TARGET):
    """Return X (features) and y (target) for modeling."""
    drop_cols = [c for c in [PRIMARY_TARGET, "Defect rates"] if c in df.columns]
    # Keep SKU as non-predictive identifier if present
    if "SKU" in df.columns:
        drop_cols.append("SKU")
    X = df.drop(columns=drop_cols, errors="ignore")
    y = df[target] if target in df.columns else None
    return X, y
