"""
config.py — Central configuration for Supply Chain Analysis and Prediction
All paths, constants, and model parameters defined here.
No hardcoded paths anywhere else in the project.
"""

import os
from pathlib import Path

# ── Project Root ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── Directory Paths ───────────────────────────────────────────────────────────
DATA_RAW_DIR       = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
NOTEBOOKS_DIR      = PROJECT_ROOT / "notebooks"
SRC_DIR            = PROJECT_ROOT / "src"
MODELS_DIR         = PROJECT_ROOT / "models"
IMAGES_DIR         = PROJECT_ROOT / "images"
REPORTS_DIR        = PROJECT_ROOT / "reports"
SCRIPTS_DIR        = PROJECT_ROOT / "scripts"

# ── File Paths ────────────────────────────────────────────────────────────────
RAW_DATA_FILE        = DATA_RAW_DIR / "supply_chain_data.csv"
PROCESSED_DATA_FILE  = DATA_PROCESSED_DIR / "supply_chain_processed.csv"
FEATURE_MATRIX_FILE  = DATA_PROCESSED_DIR / "feature_matrix.csv"
RESULTS_CSV          = REPORTS_DIR / "model_results.csv"
PDF_REPORT           = REPORTS_DIR / "Supply_Chain_Analysis_Process_Report.pdf"

# ── Kaggle Dataset ────────────────────────────────────────────────────────────
KAGGLE_DATASET   = "discovertalent143/supply-chain-dataset"
KAGGLE_FILENAME  = "supply_chain_data.csv"

# ── Dataset Column Groups ─────────────────────────────────────────────────────
CATEGORICAL_COLS = [
    "Product type",
    "Supplier name",
    "Location",
    "Transportation modes",
    "Routes",
    "Shipping carriers",
    "Customer demographics",
]

NUMERIC_COLS = [
    "Price",
    "Availability",
    "Number of products sold",
    "Revenue generated",
    "Stock levels",
    "Lead times",
    "Order quantities",
    "Shipping times",
    "Shipping costs",
    "Manufacturing lead time",
    "Manufacturing costs",
    "Inspection results",
    "Defect rates",
]

# ── Target Variables ──────────────────────────────────────────────────────────
# Primary regression target
PRIMARY_TARGET   = "Revenue generated"
# Secondary target for defect prediction (classification)
SECONDARY_TARGET = "Defect rates"

# ── Feature Engineering ───────────────────────────────────────────────────────
ENGINEERED_FEATURES = [
    "Revenue_per_unit",
    "Profit_margin_proxy",
    "Lead_time_ratio",
    "Stock_to_order_ratio",
    "Shipping_efficiency",
    "Cost_per_unit",
    "Defect_risk_score",
]

# ── Model Parameters ──────────────────────────────────────────────────────────
RANDOM_STATE     = 42
TEST_SIZE        = 0.2
CV_FOLDS         = 5

MODEL_PARAMS = {
    "LinearRegression": {},
    "Ridge": {"alpha": 1.0},
    "Lasso": {"alpha": 0.1},
    "RandomForestRegressor": {
        "n_estimators": 200,
        "max_depth": 10,
        "random_state": RANDOM_STATE,
    },
    "XGBRegressor": {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.05,
        "random_state": RANDOM_STATE,
        "verbosity": 0,
    },
    "GradientBoostingRegressor": {
        "n_estimators": 200,
        "max_depth": 5,
        "learning_rate": 0.05,
        "random_state": RANDOM_STATE,
    },
}

# ── Plot Settings ─────────────────────────────────────────────────────────────
PLOT_STYLE   = "seaborn-v0_8-whitegrid"
PLOT_DPI     = 150
PLOT_PALETTE = "husl"
FIG_SIZE     = (12, 6)
