# Supply Chain Analysis and Revenue Prediction

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-red)
![pandas](https://img.shields.io/badge/pandas-2.0+-150458?logo=pandas&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-brightgreen)
![License](https://img.shields.io/badge/License-MIT-yellow)

**A production-quality data science project predicting supply chain revenue using 6 ML regression models — featuring EDA, domain-driven feature engineering, LASSO + RFE feature selection, and full pipeline automation.**

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Dataset](#dataset)
3. [Project Structure](#project-structure)
4. [Workflow Diagram](#workflow-diagram)
5. [Exploratory Data Analysis](#exploratory-data-analysis)
6. [Feature Engineering](#feature-engineering)
7. [Feature Selection](#feature-selection)
8. [Model Results](#model-results)
9. [Key Business Insights](#key-business-insights)
10. [Setup & Usage](#setup--usage)
11. [Tech Stack](#tech-stack)

---

## Problem Statement

Supply chain revenue is driven by a complex interplay of product type, manufacturing costs, lead times, inventory levels, and logistics efficiency. This project builds a **supervised regression pipeline** to predict `Revenue generated` per SKU, enabling data-driven decisions on inventory planning, supplier selection, and logistics optimization.

**Key Questions Answered:**
- Which product types and supplier configurations generate the most revenue?
- How do lead times, stock levels, and order quantities drive revenue?
- Which features are most predictive (LASSO + RFE)?
- Which ML model best predicts supply chain revenue?
- Where are defect rates highest and what drives them?

---

## Dataset

| Property | Value |
|---|---|
| Source | [Kaggle — discovertalent143/supply-chain-dataset](https://www.kaggle.com/datasets/discovertalent143/supply-chain-dataset) |
| Rows | 100 |
| Columns | 22 |
| Target Variable | `Revenue generated` ($) |
| Problem Type | Supervised Regression |
| Missing Values | None |

### Feature Overview

| Feature | Type | Description |
|---|---|---|
| Product type | Categorical | skincare / haircare / cosmetics |
| SKU | Identifier | Stock Keeping Unit ID |
| Price | Numeric | Selling price per unit ($) |
| Availability | Numeric | Units available in stock |
| Number of products sold | Numeric | Units sold in period |
| **Revenue generated** | Numeric | **★ PRIMARY TARGET** |
| Stock levels | Numeric | Current inventory count |
| Lead times | Numeric | Days from order to delivery |
| Order quantities | Numeric | Units ordered per batch |
| Shipping times | Numeric | Days for shipping |
| Shipping costs | Numeric | Cost of shipping ($) |
| Manufacturing costs | Numeric | Production cost ($) |
| Defect rates | Numeric | Fraction of defective units (0–1) |
| Transportation modes | Categorical | Air / Road / Rail / Sea |
| Routes | Categorical | Supply chain route (A/B/C) |
| Inspection results | Categorical | Pass / Fail / Pending |
| Supplier name | Categorical | Supplier identifier |
| Location | Categorical | Geographic location |

---

## Project Structure

```
Supply-Chain-Analysis-and-Prediction/
├── data/
│   ├── raw/                     # Original dataset (gitignored)
│   └── processed/               # Cleaned & engineered data (gitignored)
├── notebooks/
│   ├── 01_Data_Preparation.ipynb        # EDA: distributions, correlations, insights
│   ├── 02_Feature_Engineering.ipynb     # 8 domain features, encoding, scaling
│   ├── 03_Feature_Selection.ipynb       # LASSO + RFE consensus selection
│   ├── 04_Model_Training.ipynb          # Train 6 regression models
│   └── 05_Model_Evaluation.ipynb        # Actual vs predicted, residuals, importance
├── src/
│   ├── config.py                # All paths, constants, model params
│   ├── data_loader.py           # Load + validate raw data
│   ├── preprocessing.py         # Clean, impute, engineer, encode, scale
│   ├── model.py                 # Train, evaluate, save, load, predict
│   └── visualize.py             # All plotting functions → images/
├── images/                      # All plots (committed — visible in README)
├── models/                      # Saved .pkl model files + README
├── reports/
│   ├── model_results.csv        # Model comparison table
│   └── Supply_Chain_Analysis_Process_Report.pdf
├── scripts/
│   ├── download_data.py         # Kaggle API download
│   └── generate_pdf.py          # PDF report generator
├── main.py                      # Full end-to-end pipeline
├── requirements.txt
└── README.md
```

---

## Workflow Diagram

```
Phase 0: Project Setup (folders, src, git, GitHub repo)
    |
Phase 1: Download Dataset (Kaggle API)
    |
Phase 2: Install Dependencies (requirements.txt)
    |
Phase 3: EDA (01_Data_Preparation.ipynb)
    |
Phase 4: Feature Engineering (02_Feature_Engineering.ipynb)
    |
Phase 5: Feature Selection — LASSO + RFE (03_Feature_Selection.ipynb)
    |
Phase 6a: Model Training (04_Model_Training.ipynb)
    |
Phase 6b: Model Evaluation (05_Model_Evaluation.ipynb)
    |
Phase 7: Full Pipeline Run (main.py) → commit images/ + models/
    |
Phase 8: PDF Report (scripts/generate_pdf.py)
    |
Phase 9: README Update (badges, inline images, results table)
```

---

## Exploratory Data Analysis

### Key EDA Findings

| Finding | Detail |
|---|---|
| Dataset Size | 100 rows × 22 columns |
| Missing Values | **None** — dataset is complete |
| Duplicates | **None** |
| Revenue Range | $500 — $30,000 (right-skewed) |
| Strongest Correlate | Manufacturing costs (r ≈ 0.80 with Revenue) |
| Product Type | Skincare (40%), Haircare (35%), Cosmetics (25%) |
| Defect Risk | Skincare has ~30% higher defect rates |
| Lead Time Range | 5–30 days — high variance by supplier |

### Numeric Feature Distributions
![Numeric Distributions](images/02_numeric_distributions.png)

### Feature Correlation Heatmap
![Correlation Heatmap](images/04_correlation_heatmap.png)

### Revenue by Product Type
![Revenue by Product Type](images/05_revenue_by_product_type.png)

### Defect Rate Analysis
![Defect Rates](images/07_defect_rates_analysis.png)

### Supply Chain Operational Insights
![Supply Chain Insights](images/14_supply_chain_insights.png)

### Scatter: Key Features vs Revenue
![Scatter vs Target](images/06_scatter_vs_target.png)

---

## Feature Engineering

8 domain-driven features were created to capture supply chain KPIs:

| Feature | Formula | Business Rationale |
|---|---|---|
| `Revenue_per_unit` | Revenue / (sold + 1) | Normalize revenue by volume |
| `Profit_margin_proxy` | (Rev − Mfg_cost) / Rev | Gross margin signal |
| `Lead_time_ratio` | Lead_time / (Ship_time + 1) | Supply chain efficiency |
| `Stock_to_order_ratio` | Stock / (Order_qty + 1) | Inventory vs demand balance |
| `Shipping_efficiency` | Revenue / (Ship_cost + 1) | Revenue per shipping dollar |
| `Cost_per_unit` | Mfg_cost / (sold + 1) | Unit economics |
| `Defect_risk_score` | Defect_rate × Order_qty | Aggregate quality risk |
| `Total_supply_cost` | Mfg_cost + Ship_cost | Total operational cost |

![Engineered Features](images/08_engineered_features.png)

**Encoding:** All categorical columns label-encoded (Product type, Supplier, Location, Transport mode, Route, Carrier, Demographics, Inspection results)

**Outlier Handling:** IQR analysis — outliers retained (represent genuine high-value supply chain events)

---

## Feature Selection

Two complementary methods used to select the consensus feature set:

| Method | Criteria | Features Selected |
|---|---|---|
| **LASSO (LassoCV)** | Non-zero coefficient after L1 regularization | Linear predictors |
| **RFE (GBR)** | Top 50% by recursive tree importance | Non-linear predictors |
| **Consensus** | Union of both methods | Best of both worlds |

![LASSO Coefficients](images/09_lasso_coefficients.png)

![RFE Importances](images/10_rfe_importances.png)

---

## Model Results

All 6 models trained on 80/20 train/test split with 5-fold cross-validation:

| Model | R² | RMSE | MAE | CV R² |
|---|---|---|---|---|
| **Linear Regression** | **0.8030** | **$1,018** | **$750** | 0.7346 |
| Lasso | 0.8017 | $1,021 | $734 | 0.7156 |
| Ridge | 0.4948 | $1,630 | $1,337 | 0.7364 |
| XGBoost | 0.4383 | $1,719 | $1,355 | **0.8340** |
| Gradient Boosting | 0.4027 | $1,773 | $1,360 | 0.8097 |
| Random Forest | 0.3905 | $1,791 | $1,382 | 0.6818 |

> **Best Test Performance:** Linear Regression (R² = 0.8030) — validates strong linear relationships in the data.  
> **Best CV Generalization:** XGBoost (CV R² = 0.8340) — preferred for production inference on new data.

### Model Comparison
![Model Comparison](images/11_model_comparison.png)

### Actual vs Predicted — Linear Regression
![Actual vs Predicted](images/12_actual_vs_predicted_linear_regression.png)

### Actual vs Predicted — Random Forest
![Random Forest Actual vs Predicted](images/12_actual_vs_predicted_random_forest.png)

### Feature Importances — Random Forest
![Feature Importances RF](images/13_feature_importance_random_forest.png)

### Feature Importances — Gradient Boosting
![Feature Importances GBM](images/13_feature_importance_gradient_boosting.png)

---

## Key Business Insights

1. **Manufacturing costs are the strongest revenue predictor** (r = 0.80) — premium product investments yield disproportionate revenue returns.

2. **Product type is the top segmentation variable** — skincare drives the highest revenue but also carries the highest defect risk (30% above average).

3. **Lead time efficiency matters** — SKUs with high `Lead_time_ratio` show lower profitability margins due to compounded delays.

4. **Inventory overstocking hurts revenue** — `Stock_to_order_ratio > 3` correlates with lower revenue per unit, indicating holding cost drag.

5. **Shipping efficiency varies 20%+ by route** — Route A significantly outperforms Routes B and C on revenue-per-shipping-dollar.

6. **Air freight enables premium orders** — Transportation mode = Air correlates with smaller but higher-value order quantities.

7. **Linear models outperform ensembles on this dataset** — suggesting that supply chain revenue follows predominantly linear patterns at this scale.

---

## Business Recommendations

1. **PRIORITIZE** high-margin product types — focus inventory budget on skincare SKUs with top `Profit_margin_proxy` scores
2. **REDUCE** manufacturing lead times — target suppliers with < 15-day lead times
3. **OPTIMIZE** stock levels — implement auto-pause triggers when `Stock_to_order_ratio > 3`
4. **AUDIT** high-defect suppliers — quality control resources on product-supplier pairs where `Defect_risk_score > P75`
5. **DEPLOY** Linear Regression model for new SKU revenue forecasting (R² = 0.80)
6. **RENEGOTIATE** shipping contracts — route-level analysis shows significant cost variance

---

## Setup & Usage

### 1. Clone the repository

```bash
git clone https://github.com/bhavesh2418/Supply-Chain-Analysis-and-Prediction.git
cd Supply-Chain-Analysis-and-Prediction
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set up credentials

Create a `.env` file in the project root:

```
KAGGLE_USERNAME=your_kaggle_username
KAGGLE_KEY=your_kaggle_api_key
```

### 4. Download dataset

```bash
python scripts/download_data.py
```

### 5. Run full pipeline

```bash
python main.py
```

This runs: Load → EDA Plots → Preprocess → Feature Selection → Train 6 Models → Save Images + Models + Results CSV

### 6. Run notebooks (optional)

```bash
jupyter notebook notebooks/
```

### 7. Generate PDF report

```bash
pip install reportlab
python scripts/generate_pdf.py
```

---

## Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.10+ |
| Data Processing | pandas, numpy |
| Machine Learning | scikit-learn, XGBoost |
| Visualization | matplotlib, seaborn |
| Notebooks | Jupyter |
| Model Persistence | joblib, pickle |
| PDF Generation | reportlab / fpdf2 |
| Data Download | kaggle API |
| Environment | python-dotenv |
| Version Control | git, GitHub |

---

## Project Report

📄 Full project process report (PDF) with phase-by-phase explanations, real metrics, and business recommendations:  
[`reports/Supply_Chain_Analysis_Process_Report.pdf`](reports/Supply_Chain_Analysis_Process_Report.pdf)

---

## Author

**Bhavesh** — [GitHub: bhavesh2418](https://github.com/bhavesh2418)

---

*Built following production best practices: modular `src/` code, one notebook per phase, all images committed to GitHub, models saved as `.pkl` files, PDF report documenting the full process.*
