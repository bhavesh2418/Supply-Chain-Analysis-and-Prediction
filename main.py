"""
main.py — Full end-to-end Supply Chain Analysis and Prediction pipeline.

Run:
    python main.py
"""

import sys
import os
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

warnings.filterwarnings("ignore")

# Load credentials
PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env")

sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    RAW_DATA_FILE, PROCESSED_DATA_FILE, FEATURE_MATRIX_FILE,
    IMAGES_DIR, MODELS_DIR, REPORTS_DIR,
    PRIMARY_TARGET, NUMERIC_COLS, CATEGORICAL_COLS,
    ENGINEERED_FEATURES, RANDOM_STATE, TEST_SIZE, RESULTS_CSV
)
from src.data_loader import load_raw_data, get_summary
from src.preprocessing import (
    clean_data, impute, engineer_features,
    encode_categorical, remove_outliers_iqr,
    scale_features, get_feature_matrix
)
from src.model import build_models, train_evaluate, get_feature_importance, save_all_models
from src import visualize as viz

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LassoCV
from sklearn.feature_selection import RFE
from sklearn.ensemble import GradientBoostingRegressor

IMAGES_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 60)
    print("  Supply Chain Analysis & Prediction — Full Pipeline")
    print("=" * 60)

    # ── 1. Load Data ──────────────────────────────────────────────
    print("\n[1/7] Loading raw data...")
    df_raw = load_raw_data()
    summary = get_summary(df_raw)
    print(f"  Dataset: {summary['n_rows']} rows x {summary['n_cols']} cols")

    # ── 2. EDA Plots ──────────────────────────────────────────────
    print("\n[2/7] Generating EDA plots...")
    viz.plot_missing_values(df_raw)
    numeric_cols_present = [c for c in NUMERIC_COLS if c in df_raw.columns]
    categorical_cols_present = [c for c in CATEGORICAL_COLS if c in df_raw.columns]
    viz.plot_numeric_distributions(df_raw, numeric_cols_present)
    viz.plot_categorical_distributions(df_raw, categorical_cols_present)
    viz.plot_correlation_heatmap(df_raw)
    viz.plot_revenue_by_product_type(df_raw)
    viz.plot_scatter_matrix(df_raw, numeric_cols_present, PRIMARY_TARGET)
    viz.plot_defect_rates_analysis(df_raw)
    viz.plot_supply_chain_insights(df_raw)

    # ── 3. Preprocess ─────────────────────────────────────────────
    print("\n[3/7] Preprocessing...")
    df = clean_data(df_raw)
    df = impute(df)
    df = engineer_features(df)
    viz.plot_engineered_features(df, ENGINEERED_FEATURES + ["Total_supply_cost"])
    df, le_dict = encode_categorical(df)

    # Save processed
    PROCESSED_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_DATA_FILE, index=False)
    print(f"  Processed data saved: {PROCESSED_DATA_FILE}")

    # ── 4. Feature Selection ──────────────────────────────────────
    print("\n[4/7] Feature selection...")
    X, y = get_feature_matrix(df, PRIMARY_TARGET)

    # LASSO
    lasso_cv = LassoCV(cv=5, random_state=RANDOM_STATE, max_iter=5000)
    lasso_cv.fit(X, y)
    lasso_importance = pd.DataFrame({
        "feature":    X.columns,
        "importance": np.abs(lasso_cv.coef_)
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    viz.plot_lasso_coefficients(lasso_importance)
    lasso_features = lasso_importance[lasso_importance["importance"] > 0]["feature"].tolist()
    print(f"  LASSO selected {len(lasso_features)} features")

    # RFE
    gb = GradientBoostingRegressor(n_estimators=50, random_state=RANDOM_STATE)
    n_select = max(5, len(X.columns) // 2)
    rfe = RFE(gb, n_features_to_select=n_select, step=1)
    rfe.fit(X, y)
    rfe_importance = pd.DataFrame({
        "feature":    X.columns,
        "importance": rfe.ranking_
    })
    rfe_importance["importance"] = 1 / rfe_importance["importance"]
    rfe_importance = rfe_importance.sort_values("importance", ascending=False).reset_index(drop=True)
    viz.plot_rfe_ranking(rfe_importance)
    rfe_features = X.columns[rfe.support_].tolist()
    print(f"  RFE selected {len(rfe_features)} features")

    # Consensus
    selected_features = list(set(lasso_features + rfe_features))
    if len(selected_features) == 0:
        selected_features = list(X.columns)
    print(f"  Consensus: {len(selected_features)} features selected")

    X_sel = X[selected_features]
    X_sel.to_csv(FEATURE_MATRIX_FILE, index=False)

    # ── 5. Train/Test Split ───────────────────────────────────────
    print("\n[5/7] Splitting and scaling...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_sel, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    X_train_sc, X_test_sc, scaler = scale_features(X_train, X_test)

    import joblib
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
    print(f"  Scaler saved.")

    # ── 6. Train Models ───────────────────────────────────────────
    print("\n[6/7] Training models...")
    models = build_models()
    results_df, fitted_models = train_evaluate(models, X_train_sc, X_test_sc, y_train, y_test)
    print("\n  Model Results:")
    print(results_df.to_string(index=False))

    results_df.to_csv(RESULTS_CSV, index=False)
    print(f"\n  Results saved: {RESULTS_CSV}")

    viz.plot_model_comparison(results_df)

    # Best model plots
    best_name = results_df.iloc[0]["Model"]
    best_model = fitted_models[best_name]
    y_pred_best = best_model.predict(X_test_sc)
    viz.plot_actual_vs_predicted(y_test, y_pred_best, best_name)

    # Second best
    if len(results_df) > 1:
        second_name = results_df.iloc[1]["Model"]
        second_model = fitted_models[second_name]
        y_pred_second = second_model.predict(X_test_sc)
        viz.plot_actual_vs_predicted(y_test, y_pred_second, second_name)

    # Feature importance for best tree-based model
    for name in [best_name, "Random Forest", "Gradient Boosting", "XGBoost"]:
        if name in fitted_models and hasattr(fitted_models[name], "feature_importances_"):
            imp_df = get_feature_importance(fitted_models[name], selected_features)
            viz.plot_feature_importance(imp_df, name)
            break

    # ── 7. Save Models ────────────────────────────────────────────
    print("\n[7/7] Saving models...")
    save_all_models(fitted_models)

    print("\n" + "=" * 60)
    print("  Pipeline complete!")
    print(f"  Best model: {best_name} | R2={results_df.iloc[0]['R2']:.4f}")
    print(f"  Images saved: {len(list(IMAGES_DIR.glob('*.png')))} plots in images/")
    print(f"  Models saved: {len(list(MODELS_DIR.glob('*.pkl')))} files in models/")
    print("=" * 60)

    return results_df


if __name__ == "__main__":
    main()
