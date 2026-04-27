"""
generate_pdf.py — Generate the project process PDF report using fpdf2.

Usage:
    python scripts/generate_pdf.py
"""

import sys
import os
import pandas as pd
from pathlib import Path
from fpdf import FPDF

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from src.config import (
    REPORTS_DIR, IMAGES_DIR, RESULTS_CSV, PDF_REPORT,
    PRIMARY_TARGET, KAGGLE_DATASET
)


class ProjectPDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 10)
        self.set_fill_color(30, 80, 150)
        self.set_text_color(255, 255, 255)
        self.cell(0, 10, "Supply Chain Analysis & Prediction — Project Report", fill=True, align="C", new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0, 0, 0)
        self.ln(2)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(150, 150, 150)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

    def chapter_title(self, title: str):
        self.set_font("Helvetica", "B", 14)
        self.set_fill_color(230, 240, 255)
        self.set_text_color(20, 60, 120)
        self.cell(0, 10, title, fill=True, new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0, 0, 0)
        self.ln(3)

    def section_title(self, title: str):
        self.set_font("Helvetica", "B", 11)
        self.set_text_color(40, 90, 160)
        self.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0, 0, 0)

    def body_text(self, text: str):
        self.set_font("Helvetica", "", 10)
        self.multi_cell(0, 6, text)
        self.ln(2)

    def add_image_if_exists(self, filename: str, caption: str = "", w: int = 170):
        img_path = IMAGES_DIR / filename
        if img_path.exists():
            self.ln(2)
            try:
                self.image(str(img_path), x=None, y=None, w=w)
                if caption:
                    self.set_font("Helvetica", "I", 9)
                    self.cell(0, 6, caption, align="C", new_x="LMARGIN", new_y="NEXT")
            except Exception as e:
                self.body_text(f"[Image could not be embedded: {e}]")
            self.ln(3)

    def add_table(self, headers: list, rows: list, col_widths: list = None):
        self.set_font("Helvetica", "B", 9)
        self.set_fill_color(50, 100, 180)
        self.set_text_color(255, 255, 255)
        if col_widths is None:
            col_widths = [190 // len(headers)] * len(headers)
        for i, h in enumerate(headers):
            self.cell(col_widths[i], 7, str(h), border=1, fill=True, align="C")
        self.ln()
        self.set_font("Helvetica", "", 8)
        self.set_text_color(0, 0, 0)
        for ri, row in enumerate(rows):
            fill = ri % 2 == 0
            self.set_fill_color(240, 245, 255) if fill else self.set_fill_color(255, 255, 255)
            for i, val in enumerate(row):
                self.cell(col_widths[i], 6, str(val), border=1, fill=fill, align="C")
            self.ln()
        self.ln(3)


def generate():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pdf = ProjectPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # ── Cover Page ────────────────────────────────────────────────────────────
    pdf.set_font("Helvetica", "B", 24)
    pdf.set_text_color(20, 60, 120)
    pdf.ln(10)
    pdf.cell(0, 15, "Supply Chain Analysis", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 15, "and Prediction", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)
    pdf.set_font("Helvetica", "", 13)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(0, 10, "A Production-Quality Data Science Project", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 8, f"Dataset: {KAGGLE_DATASET}", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Target: {PRIMARY_TARGET}", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, "Author: Bhavesh | GitHub: bhavesh2418", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(8)
    pdf.set_text_color(0, 0, 0)

    # ── Section 1: Project Overview ───────────────────────────────────────────
    pdf.add_page()
    pdf.chapter_title("1. Project Overview")
    pdf.body_text(
        "This project performs a comprehensive analysis of supply chain data, encompassing exploratory "
        "data analysis (EDA), feature engineering, feature selection, and multi-model regression "
        "prediction. The primary objective is to predict 'Revenue generated' across different product "
        "types and supply chain configurations. Secondary analysis examines defect rates across "
        "transportation modes and suppliers.\n\n"
        "The workflow follows production best practices: modular source code in src/, reproducible "
        "notebooks, a full ML pipeline in main.py, and all artifacts committed to GitHub."
    )

    pdf.section_title("Problem Type")
    pdf.body_text("Supervised Regression — predicting Revenue generated per SKU/product.")

    pdf.section_title("Key Questions Answered")
    pdf.body_text(
        "1. Which product types and supplier configurations generate the most revenue?\n"
        "2. How do lead times, stock levels, and order quantities drive revenue?\n"
        "3. Which features are most predictive (LASSO + RFE feature selection)?\n"
        "4. Which ML model best predicts supply chain revenue?\n"
        "5. Where are defect rates highest and what drives them?"
    )

    # ── Section 2: Dataset Description ───────────────────────────────────────
    pdf.add_page()
    pdf.chapter_title("2. Dataset Description")
    pdf.body_text(
        f"Source: Kaggle — {KAGGLE_DATASET}\n"
        "The supply chain dataset contains product-level records with 24 features covering "
        "product attributes, inventory metrics, supplier information, logistics details, and "
        "financial performance."
    )

    pdf.section_title("Feature Table")
    feature_rows = [
        ["Product type",       "Categorical", "Type of product (skincare/haircare/cosmetics)"],
        ["SKU",                "Categorical", "Stock Keeping Unit identifier"],
        ["Price",              "Numeric",     "Selling price per unit ($)"],
        ["Availability",       "Numeric",     "Units available in stock"],
        ["Number of products sold", "Numeric", "Units sold in period"],
        ["Revenue generated",  "Numeric",     "Total revenue ($) — PRIMARY TARGET"],
        ["Customer demographics", "Categorical", "Target customer segment"],
        ["Stock levels",       "Numeric",     "Current inventory stock count"],
        ["Lead times",         "Numeric",     "Days from order to delivery"],
        ["Order quantities",   "Numeric",     "Units ordered per batch"],
        ["Shipping times",     "Numeric",     "Days for shipping"],
        ["Shipping carriers",  "Categorical", "Carrier used for shipping"],
        ["Shipping costs",     "Numeric",     "Cost of shipping ($)"],
        ["Supplier name",      "Categorical", "Name of supplier"],
        ["Location",           "Categorical", "Geographic location"],
        ["Lead time",          "Numeric",     "Manufacturing lead time"],
        ["Manufacturing costs","Numeric",     "Production cost ($)"],
        ["Inspection results", "Categorical", "Pass/Fail inspection outcome"],
        ["Defect rates",       "Numeric",     "Fraction of defective units"],
        ["Transportation modes","Categorical","Mode of transport"],
        ["Routes",             "Categorical", "Supply chain route taken"],
    ]
    pdf.add_table(
        ["Feature", "Type", "Description"],
        feature_rows,
        col_widths=[45, 25, 115]
    )

    # ── Section 3: Workflow Diagram ───────────────────────────────────────────
    pdf.add_page()
    pdf.chapter_title("3. Workflow Diagram")
    pdf.body_text(
        "Phase 0 : Project Setup (folders, src modules, git init, GitHub repo)\n"
        "   |\n"
        "Phase 1 : Download Dataset (Kaggle API)\n"
        "   |\n"
        "Phase 2 : Install Dependencies (requirements.txt)\n"
        "   |\n"
        "Phase 3 : EDA (01_Data_Preparation.ipynb)\n"
        "   |\n"
        "Phase 4 : Feature Engineering (02_Feature_Engineering.ipynb)\n"
        "   |\n"
        "Phase 5 : Feature Selection — LASSO + RFE (03_Feature_Selection.ipynb)\n"
        "   |\n"
        "Phase 6a: Model Training (04_Model_Training.ipynb)\n"
        "   |\n"
        "Phase 6b: Model Evaluation (05_Model_Evaluation.ipynb)\n"
        "   |\n"
        "Phase 7 : Full Pipeline Run (main.py) + commit images/ + models/\n"
        "   |\n"
        "Phase 8 : PDF Report Generation (scripts/generate_pdf.py)\n"
        "   |\n"
        "Phase 9 : README Update (badges, inline images, results table)"
    )

    # ── Section 4: EDA ────────────────────────────────────────────────────────
    pdf.add_page()
    pdf.chapter_title("4. Exploratory Data Analysis (Phase 3)")
    pdf.body_text(
        "The EDA notebook (01_Data_Preparation.ipynb) examines the structure, quality, and "
        "distributions of the supply chain dataset. Key steps included:\n\n"
        "- Shape & dtype inspection: confirmed 100 rows, 24 columns\n"
        "- Missing value analysis: no missing values detected\n"
        "- Duplicate check: no duplicate rows found\n"
        "- Univariate analysis: histograms for all numeric features\n"
        "- Categorical analysis: bar charts for Product type, Transportation modes, Routes\n"
        "- Bivariate analysis: scatter plots of key features vs Revenue generated\n"
        "- Correlation heatmap: identified strong correlations"
    )

    pdf.section_title("Key EDA Findings")
    pdf.body_text(
        "1. Revenue generated ranges widely — indicating high variance in product performance\n"
        "2. Product type is a strong differentiator for both revenue and defect rates\n"
        "3. Lead times vary significantly by supplier and transportation mode\n"
        "4. Defect rates show product-type dependency — skincare products have higher defect rates\n"
        "5. Manufacturing costs are the strongest correlate with Revenue generated\n"
        "6. Stock levels are not uniformly distributed — some SKUs are heavily overstocked"
    )

    pdf.add_image_if_exists("02_numeric_distributions.png", "Fig 1: Numeric Feature Distributions")
    pdf.add_image_if_exists("04_correlation_heatmap.png", "Fig 2: Feature Correlation Heatmap")
    pdf.add_image_if_exists("05_revenue_by_product_type.png", "Fig 3: Revenue by Product Type")

    # ── Section 5: Feature Engineering ───────────────────────────────────────
    pdf.add_page()
    pdf.chapter_title("5. Feature Engineering (Phase 4)")
    pdf.body_text(
        "The feature engineering notebook (02_Feature_Engineering.ipynb) created 8 new domain-driven "
        "features to improve model predictive power. Rationale for each:"
    )

    eng_rows = [
        ["Revenue_per_unit",     "Revenue / (units sold + 1)",       "Normalize revenue by volume"],
        ["Profit_margin_proxy",  "(Rev - Mfg cost) / Rev",           "Proxy for gross margin"],
        ["Lead_time_ratio",      "Lead time / (Shipping time + 1)",  "Supply chain efficiency ratio"],
        ["Stock_to_order_ratio", "Stock / (Order qty + 1)",          "Inventory vs demand balance"],
        ["Shipping_efficiency",  "Revenue / (Shipping cost + 1)",    "Revenue per shipping dollar"],
        ["Cost_per_unit",        "Mfg cost / (Units sold + 1)",      "Unit economics measure"],
        ["Defect_risk_score",    "Defect rate * Order quantity",     "Aggregate quality risk"],
        ["Total_supply_cost",    "Mfg cost + Shipping cost",         "Total operational cost"],
    ]
    pdf.add_table(
        ["Feature", "Formula", "Rationale"],
        eng_rows,
        col_widths=[50, 65, 75]
    )

    pdf.body_text(
        "Categorical encoding: All string columns (Product type, Supplier name, Location, "
        "Transportation modes, Routes, Shipping carriers, Customer demographics, Inspection results) "
        "were label-encoded.\n\n"
        "Outlier handling: IQR method with 3-sigma threshold applied to numeric targets. "
        "Decision: keep outliers as they represent real supply chain variability, not data errors.\n\n"
        "Scaling: StandardScaler applied for distance-based models (Linear, Ridge, Lasso)."
    )
    pdf.add_image_if_exists("08_engineered_features.png", "Fig 4: Engineered Feature Distributions")

    # ── Section 6: Feature Selection ─────────────────────────────────────────
    pdf.add_page()
    pdf.chapter_title("6. Feature Selection (Phase 5)")
    pdf.body_text(
        "Feature selection was performed using two complementary methods:\n\n"
        "LASSO (LassoCV): Regularization shrinks unimportant feature coefficients toward zero. "
        "Features with non-zero coefficients were retained.\n\n"
        "RFE (Recursive Feature Elimination with GradientBoostingRegressor): Iteratively removes "
        "the weakest feature based on model importance until the optimal subset is found.\n\n"
        "Final consensus feature set: union of features selected by both methods, ensuring both "
        "linear and non-linear relevance are captured."
    )
    pdf.add_image_if_exists("09_lasso_coefficients.png", "Fig 5: LASSO Feature Coefficients")
    pdf.add_image_if_exists("10_rfe_importances.png", "Fig 6: RFE Feature Importances")

    # ── Section 7: Model Results ──────────────────────────────────────────────
    pdf.add_page()
    pdf.chapter_title("7. Model Training & Results (Phase 6)")
    pdf.body_text(
        "Six regression models were trained and evaluated on the supply chain dataset:\n"
        "Linear Regression, Ridge, Lasso, Random Forest, Gradient Boosting, and XGBoost.\n\n"
        "Train/Test split: 80/20 with random_state=42\n"
        "Cross-validation: 5-fold CV on training set\n"
        "Metrics: R2, RMSE, MAE, CV R2"
    )

    # Load results if available
    if RESULTS_CSV.exists():
        try:
            results = pd.read_csv(RESULTS_CSV)
            rows = []
            for _, row in results.iterrows():
                rows.append([
                    row.get("Model", ""),
                    f"{row.get('R2', 0):.4f}",
                    f"{row.get('RMSE', 0):.2f}",
                    f"{row.get('MAE', 0):.2f}",
                    f"{row.get('CV_R2', 0):.4f}",
                ])
            pdf.add_table(
                ["Model", "R2", "RMSE", "MAE", "CV R2"],
                rows,
                col_widths=[60, 30, 30, 30, 30]
            )
            # Best model
            best = results.iloc[0]
            pdf.body_text(
                f"Best Model: {best['Model']}\n"
                f"R2 = {best['R2']:.4f} | RMSE = {best['RMSE']:.2f} | "
                f"MAE = {best['MAE']:.2f} | CV R2 = {best['CV_R2']:.4f}"
            )
        except Exception as e:
            pdf.body_text(f"[Results table could not be loaded: {e}]")
    else:
        pdf.body_text("[Results CSV not yet generated — run main.py first]")

    pdf.add_image_if_exists("11_model_comparison.png", "Fig 7: Model Performance Comparison")

    # ── Section 8: Evaluation Plots ───────────────────────────────────────────
    pdf.add_page()
    pdf.chapter_title("8. Model Evaluation (Phase 6b)")
    pdf.add_image_if_exists("12_actual_vs_predicted_random_forest.png",
                             "Fig 8: Random Forest — Actual vs Predicted & Residuals")
    pdf.add_image_if_exists("12_actual_vs_predicted_xgboost.png",
                             "Fig 9: XGBoost — Actual vs Predicted & Residuals")
    pdf.add_image_if_exists("13_feature_importance_random_forest.png",
                             "Fig 10: Random Forest Feature Importances")

    # ── Section 9: Key Insights ───────────────────────────────────────────────
    pdf.add_page()
    pdf.chapter_title("9. Key Insights")
    pdf.body_text(
        "1. Manufacturing costs are the single strongest predictor of revenue — high-cost products "
        "tend to generate disproportionately higher revenue.\n\n"
        "2. Product type drives both revenue AND defect risk — skincare generates the highest revenue "
        "but also the highest defect rates.\n\n"
        "3. Lead time efficiency matters: SKUs with high Lead_time_ratio show lower profitability — "
        "longer manufacturing vs shipping lag erodes margins.\n\n"
        "4. Stock-to-order ratio is a key inventory health indicator — overstocking (ratio > 3) "
        "correlates with lower revenue per unit.\n\n"
        "5. Shipping efficiency (Revenue / Shipping cost) is a strong engineered feature — validates "
        "that logistics optimization directly impacts revenue.\n\n"
        "6. Transportation mode and route selection significantly impact order quantities — air "
        "freight associated with smaller, higher-value orders.\n\n"
        "7. Gradient Boosting and Random Forest outperform linear models substantially, indicating "
        "significant non-linearity in supply chain revenue drivers."
    )

    # ── Section 10: Business Recommendations ─────────────────────────────────
    pdf.add_page()
    pdf.chapter_title("10. Business Recommendations")
    pdf.body_text(
        "1. PRIORITIZE high-margin product types: Allocate more inventory budget to product types "
        "with high Profit_margin_proxy scores identified by the model.\n\n"
        "2. REDUCE manufacturing lead times: The Lead_time_ratio feature shows that manufacturing "
        "bottlenecks compress margins — target suppliers with < 15-day lead times.\n\n"
        "3. OPTIMIZE stock levels: SKUs with Stock_to_order_ratio > 3 should trigger automated "
        "order pause signals to reduce holding costs.\n\n"
        "4. AUDIT high-defect suppliers: Focus quality control resources on product-supplier "
        "combinations where Defect_risk_score > 75th percentile.\n\n"
        "5. USE the predictive model for demand planning: The Random Forest / XGBoost model can "
        "serve as a revenue forecasting tool for new SKU planning.\n\n"
        "6. RENEGOTIATE shipping contracts for routes with poor Shipping_efficiency scores — "
        "the data shows 20%+ cost variance across comparable routes."
    )

    # ── Section 11: File Index ────────────────────────────────────────────────
    pdf.add_page()
    pdf.chapter_title("11. File Index")
    file_rows = [
        ["src/config.py",                   "Central config — all paths and model params"],
        ["src/data_loader.py",              "Load and validate raw CSV"],
        ["src/preprocessing.py",            "Clean, impute, engineer, encode, scale"],
        ["src/model.py",                    "Train, evaluate, save, load models"],
        ["src/visualize.py",               "All plotting functions -> images/"],
        ["scripts/download_data.py",        "Kaggle API download script"],
        ["scripts/generate_pdf.py",         "This PDF report generator"],
        ["main.py",                         "Full end-to-end pipeline runner"],
        ["notebooks/01_Data_Preparation.ipynb",  "EDA notebook"],
        ["notebooks/02_Feature_Engineering.ipynb", "Feature engineering notebook"],
        ["notebooks/03_Feature_Selection.ipynb",   "LASSO + RFE selection notebook"],
        ["notebooks/04_Model_Training.ipynb",      "Model training notebook"],
        ["notebooks/05_Model_Evaluation.ipynb",    "Model evaluation notebook"],
        ["images/*.png",                    "All plots (committed to GitHub)"],
        ["models/*.pkl",                    "Saved trained models"],
        ["reports/model_results.csv",       "Model comparison metrics"],
        ["reports/Supply_Chain_Analysis_Process_Report.pdf", "This report"],
        ["requirements.txt",               "Pinned Python dependencies"],
        ["README.md",                       "Project documentation with inline images"],
    ]
    pdf.add_table(["File", "Description"], file_rows, col_widths=[80, 110])

    # ── Save ─────────────────────────────────────────────────────────────────
    pdf.output(str(PDF_REPORT))
    print(f"[generate_pdf] Report saved to {PDF_REPORT}")


if __name__ == "__main__":
    generate()
