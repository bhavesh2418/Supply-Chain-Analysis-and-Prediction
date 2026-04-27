"""
model.py — Train, evaluate, save, and load all models for the supply chain project.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import cross_val_score
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import MODELS_DIR, CV_FOLDS, RANDOM_STATE, MODEL_PARAMS

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("[model] XGBoost not available — skipping.")


# ── Build Models ──────────────────────────────────────────────────────────────

def build_models() -> dict:
    """Return dict of {name: unfitted estimator}."""
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(**MODEL_PARAMS["Ridge"]),
        "Lasso": Lasso(**MODEL_PARAMS["Lasso"]),
        "Random Forest": RandomForestRegressor(**MODEL_PARAMS["RandomForestRegressor"]),
        "Gradient Boosting": GradientBoostingRegressor(**MODEL_PARAMS["GradientBoostingRegressor"]),
    }
    if HAS_XGB:
        models["XGBoost"] = XGBRegressor(**MODEL_PARAMS["XGBRegressor"])
    return models


# ── Train & Evaluate ──────────────────────────────────────────────────────────

def train_evaluate(models: dict, X_train, X_test, y_train, y_test) -> pd.DataFrame:
    """
    Train every model and return a results DataFrame with
    R2, RMSE, MAE, and CV R2 columns.
    """
    records = []
    for name, model in models.items():
        print(f"[model] Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        r2   = r2_score(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae  = mean_absolute_error(y_test, y_pred)
        cv_r2 = cross_val_score(
            model, X_train, y_train,
            cv=CV_FOLDS, scoring="r2"
        ).mean()

        records.append({
            "Model":    name,
            "R2":       round(r2, 4),
            "RMSE":     round(rmse, 2),
            "MAE":      round(mae, 2),
            "CV_R2":    round(cv_r2, 4),
        })
        print(f"  R2={r2:.4f}  RMSE={rmse:.2f}  MAE={mae:.2f}  CV_R2={cv_r2:.4f}")

    results = pd.DataFrame(records).sort_values("R2", ascending=False).reset_index(drop=True)
    return results, models


# ── Feature Importance ────────────────────────────────────────────────────────

def get_feature_importance(model, feature_names: list) -> pd.DataFrame:
    """Extract feature importances from tree-based or linear models."""
    if hasattr(model, "feature_importances_"):
        imps = model.feature_importances_
    elif hasattr(model, "coef_"):
        imps = np.abs(model.coef_)
    else:
        return pd.DataFrame({"feature": feature_names, "importance": [0] * len(feature_names)})

    df = pd.DataFrame({"feature": feature_names, "importance": imps})
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


# ── Save / Load ───────────────────────────────────────────────────────────────

def save_model(model, name: str, suffix: str = ""):
    """Save a fitted model to models/ as .pkl."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = name.replace(" ", "_").lower()
    fname = f"{safe_name}{suffix}.pkl"
    fpath = MODELS_DIR / fname
    joblib.dump(model, fpath)
    print(f"[model] Saved {name} -> {fpath}")
    return fpath


def load_model(name: str, suffix: str = ""):
    """Load a saved model from models/."""
    safe_name = name.replace(" ", "_").lower()
    fname = f"{safe_name}{suffix}.pkl"
    fpath = MODELS_DIR / fname
    model = joblib.load(fpath)
    print(f"[model] Loaded {name} from {fpath}")
    return model


def save_all_models(models: dict, suffix: str = ""):
    """Save all models in the dict."""
    for name, model in models.items():
        save_model(model, name, suffix)


def predict(model_name: str, X, suffix: str = ""):
    """Load a model and predict."""
    model = load_model(model_name, suffix)
    return model.predict(X)
