# Models — Supply Chain Analysis and Prediction

All models are trained to predict **Revenue generated** from supply chain features.

---

## Saved Models

| File | Model Type | R² | RMSE | MAE | CV R² |
|---|---|---|---|---|---|
| `linear_regression.pkl` | OLS Linear Regression | **0.8030** | $1,018 | $750 | 0.7346 |
| `lasso.pkl` | Lasso (L1 Regularization) | 0.8017 | $1,021 | $734 | 0.7156 |
| `ridge.pkl` | Ridge (L2 Regularization) | 0.4948 | $1,630 | $1,337 | 0.7364 |
| `xgboost.pkl` | XGBoost Regressor | 0.4383 | $1,719 | $1,355 | 0.8340 |
| `gradient_boosting.pkl` | Gradient Boosting Regressor | 0.4027 | $1,773 | $1,360 | 0.8097 |
| `random_forest.pkl` | Random Forest Regressor | 0.3905 | $1,791 | $1,382 | 0.6818 |
| `scaler.pkl` | StandardScaler | — | — | — | — |

---

## Scaler

All models were trained on **StandardScaler-transformed** features.  
Always load `scaler.pkl` before predicting with any model:

```python
import joblib
import pandas as pd

# Load scaler and model
scaler = joblib.load("models/scaler.pkl")
model  = joblib.load("models/linear_regression.pkl")

# Transform features before prediction
X_scaled = scaler.transform(X_new)
y_pred = model.predict(X_scaled)
```

---

## Feature Order for Inference

Features must be in this exact order (matching `src/preprocessing.py → get_feature_matrix()`):

The feature matrix is the processed dataset with these columns **excluded**:
- `Revenue generated` (target)
- `Defect rates` (secondary target)
- `SKU` (non-predictive identifier)

All remaining columns (original + engineered) are used as features.

**Engineered features that MUST be present:**
1. `Revenue_per_unit` = Revenue / (Number of products sold + 1)
2. `Profit_margin_proxy` = (Revenue - Manufacturing costs) / Revenue
3. `Lead_time_ratio` = Lead times / (Shipping times + 1)
4. `Stock_to_order_ratio` = Stock levels / (Order quantities + 1)
5. `Shipping_efficiency` = Revenue / (Shipping costs + 1)
6. `Cost_per_unit` = Manufacturing costs / (Number of products sold + 1)
7. `Defect_risk_score` = Defect rates × Order quantities
8. `Total_supply_cost` = Manufacturing costs + Shipping costs

**Categorical encoding:** All string columns are Label Encoded (see `src/preprocessing.py`).

---

## Full Inference Example

```python
import joblib
import pandas as pd
import sys
sys.path.insert(0, '.')

from src.preprocessing import (
    clean_data, impute, engineer_features, encode_categorical, get_feature_matrix
)
from src.config import PRIMARY_TARGET

# Load raw data (your new supply chain data)
df = pd.read_csv("data/raw/supply_chain_data.csv")

# Run preprocessing pipeline
df = clean_data(df)
df = impute(df)
df = engineer_features(df)
df, _ = encode_categorical(df)

# Get feature matrix
X, y = get_feature_matrix(df, PRIMARY_TARGET)

# Load scaler + model
scaler = joblib.load("models/scaler.pkl")
model  = joblib.load("models/linear_regression.pkl")

# Scale and predict
X_scaled = scaler.transform(X)
predictions = model.predict(X_scaled)
print("Predicted Revenue:", predictions)
```

---

## Notes

- Models were trained on **100 rows** of supply chain data — production retraining recommended with larger dataset
- Best model (**Linear Regression, R²=0.8030**) confirms strong linear relationships between manufacturing costs, volume, and revenue
- XGBoost has best **CV R² = 0.8340** — preferred for generalization on new data
- All models are in pickle format (`.pkl`) — load with `joblib.load()`
