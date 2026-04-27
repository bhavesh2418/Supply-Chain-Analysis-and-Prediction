"""
visualize.py — All plotting functions. Every figure is saved to images/.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import IMAGES_DIR, PLOT_DPI, FIG_SIZE

IMAGES_DIR.mkdir(parents=True, exist_ok=True)

def _save(fig, filename: str):
    path = IMAGES_DIR / filename
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[visualize] Saved {path}")
    return path


# ── EDA Plots ─────────────────────────────────────────────────────────────────

def plot_missing_values(df: pd.DataFrame):
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        print("[visualize] No missing values — skipping missing value plot.")
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    missing.plot(kind="bar", ax=ax, color="coral", edgecolor="black")
    ax.set_title("Missing Values per Column", fontsize=14, fontweight="bold")
    ax.set_ylabel("Count")
    ax.set_xlabel("Column")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    _save(fig, "01_missing_values.png")


def plot_numeric_distributions(df: pd.DataFrame, cols: list):
    ncols = 3
    nrows = (len(cols) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, nrows * 4))
    axes = axes.flatten()
    for i, col in enumerate(cols):
        if col in df.columns:
            axes[i].hist(df[col].dropna(), bins=30, color="steelblue", edgecolor="white", alpha=0.8)
            axes[i].set_title(col, fontsize=11, fontweight="bold")
            axes[i].set_xlabel("Value")
            axes[i].set_ylabel("Frequency")
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    plt.suptitle("Numeric Feature Distributions", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    _save(fig, "02_numeric_distributions.png")


def plot_categorical_distributions(df: pd.DataFrame, cols: list):
    valid = [c for c in cols if c in df.columns]
    ncols = 2
    nrows = (len(valid) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, nrows * 4))
    axes = axes.flatten()
    for i, col in enumerate(valid):
        counts = df[col].value_counts().head(15)
        axes[i].barh(counts.index.astype(str), counts.values, color=sns.color_palette("husl", len(counts)))
        axes[i].set_title(col, fontsize=11, fontweight="bold")
        axes[i].set_xlabel("Count")
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    plt.suptitle("Categorical Feature Distributions", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    _save(fig, "03_categorical_distributions.png")


def plot_correlation_heatmap(df: pd.DataFrame):
    numeric_df = df.select_dtypes(include=np.number)
    if numeric_df.shape[1] < 2:
        return
    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(14, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="RdYlGn", center=0,
        linewidths=0.5, ax=ax,
        annot_kws={"size": 7}
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=15, fontweight="bold")
    plt.tight_layout()
    _save(fig, "04_correlation_heatmap.png")


def plot_revenue_by_product_type(df: pd.DataFrame):
    if "Product type" not in df.columns or "Revenue generated" not in df.columns:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    rev_by_type = df.groupby("Product type")["Revenue generated"].sum().sort_values(ascending=False)
    axes[0].bar(rev_by_type.index.astype(str), rev_by_type.values,
                color=sns.color_palette("husl", len(rev_by_type)), edgecolor="black")
    axes[0].set_title("Total Revenue by Product Type", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Product Type")
    axes[0].set_ylabel("Revenue ($)")

    df.boxplot(column="Revenue generated", by="Product type", ax=axes[1], grid=False)
    axes[1].set_title("Revenue Distribution by Product Type", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Product Type")
    axes[1].set_ylabel("Revenue ($)")
    plt.suptitle("")
    plt.tight_layout()
    _save(fig, "05_revenue_by_product_type.png")


def plot_scatter_matrix(df: pd.DataFrame, cols: list, target: str):
    valid = [c for c in cols if c in df.columns and c != target][:5]
    if target not in df.columns or not valid:
        return
    fig, axes = plt.subplots(1, len(valid), figsize=(5 * len(valid), 5))
    if len(valid) == 1:
        axes = [axes]
    for ax, col in zip(axes, valid):
        ax.scatter(df[col], df[target], alpha=0.4, color="steelblue", s=20)
        ax.set_xlabel(col, fontsize=10)
        ax.set_ylabel(target, fontsize=10)
        ax.set_title(f"{col} vs {target}", fontsize=10, fontweight="bold")
    plt.suptitle(f"Feature vs {target}", fontsize=14, fontweight="bold")
    plt.tight_layout()
    _save(fig, "06_scatter_vs_target.png")


def plot_defect_rates_analysis(df: pd.DataFrame):
    if "Defect rates" not in df.columns:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(df["Defect rates"].dropna(), bins=30, color="tomato", edgecolor="white", alpha=0.8)
    axes[0].set_title("Defect Rate Distribution", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Defect Rate")
    axes[0].set_ylabel("Frequency")

    if "Product type" in df.columns:
        defect_by_type = df.groupby("Product type")["Defect rates"].mean().sort_values(ascending=False)
        axes[1].bar(defect_by_type.index.astype(str), defect_by_type.values,
                    color=sns.color_palette("Reds_r", len(defect_by_type)), edgecolor="black")
        axes[1].set_title("Avg Defect Rate by Product Type", fontsize=12, fontweight="bold")
        axes[1].set_xlabel("Product Type")
        axes[1].set_ylabel("Avg Defect Rate")
    plt.tight_layout()
    _save(fig, "07_defect_rates_analysis.png")


# ── Feature Engineering Plots ─────────────────────────────────────────────────

def plot_engineered_features(df: pd.DataFrame, eng_cols: list):
    valid = [c for c in eng_cols if c in df.columns]
    if not valid:
        return
    ncols = 3
    nrows = (len(valid) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(18, nrows * 4))
    axes = axes.flatten()
    for i, col in enumerate(valid):
        axes[i].hist(df[col].dropna(), bins=30, color="mediumseagreen", edgecolor="white", alpha=0.8)
        axes[i].set_title(col, fontsize=11, fontweight="bold")
        axes[i].set_xlabel("Value")
        axes[i].set_ylabel("Frequency")
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    plt.suptitle("Engineered Feature Distributions", fontsize=16, fontweight="bold")
    plt.tight_layout()
    _save(fig, "08_engineered_features.png")


# ── Feature Selection Plots ───────────────────────────────────────────────────

def plot_lasso_coefficients(coef_df: pd.DataFrame):
    top = coef_df.head(20)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top["feature"][::-1], top["importance"][::-1], color="darkorange", edgecolor="black")
    ax.set_title("LASSO Feature Coefficients (Top 20)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Absolute Coefficient")
    plt.tight_layout()
    _save(fig, "09_lasso_coefficients.png")


def plot_rfe_ranking(rfe_df: pd.DataFrame):
    top = rfe_df.head(20)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top["feature"][::-1], top["importance"][::-1], color="mediumpurple", edgecolor="black")
    ax.set_title("RFE Feature Importances (Top 20)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    _save(fig, "10_rfe_importances.png")


# ── Model Result Plots ────────────────────────────────────────────────────────

def plot_model_comparison(results_df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    metrics = [("R2", "steelblue"), ("RMSE", "tomato"), ("MAE", "mediumseagreen")]
    for ax, (metric, color) in zip(axes, metrics):
        data = results_df.sort_values(metric, ascending=(metric != "R2"))
        ax.barh(data["Model"], data[metric], color=color, edgecolor="black")
        ax.set_title(f"Model {metric} Comparison", fontsize=12, fontweight="bold")
        ax.set_xlabel(metric)
    plt.suptitle("Model Performance Comparison", fontsize=15, fontweight="bold")
    plt.tight_layout()
    _save(fig, "11_model_comparison.png")


def plot_actual_vs_predicted(y_test, y_pred, model_name: str):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    # Actual vs Predicted
    axes[0].scatter(y_test, y_pred, alpha=0.5, color="steelblue", s=20)
    mn = min(y_test.min(), y_pred.min())
    mx = max(y_test.max(), y_pred.max())
    axes[0].plot([mn, mx], [mn, mx], "r--", linewidth=2)
    axes[0].set_title(f"{model_name}: Actual vs Predicted", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")

    # Residuals
    residuals = y_test - y_pred
    axes[1].scatter(y_pred, residuals, alpha=0.5, color="darkorange", s=20)
    axes[1].axhline(0, color="red", linestyle="--", linewidth=2)
    axes[1].set_title(f"{model_name}: Residuals", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Residual")
    plt.tight_layout()
    safe = model_name.replace(" ", "_").lower()
    _save(fig, f"12_actual_vs_predicted_{safe}.png")


def plot_feature_importance(importance_df: pd.DataFrame, model_name: str, top_n: int = 20):
    top = importance_df.head(top_n)
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(top["feature"][::-1], top["importance"][::-1], color="steelblue", edgecolor="black")
    ax.set_title(f"{model_name}: Top {top_n} Feature Importances", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    safe = model_name.replace(" ", "_").lower()
    _save(fig, f"13_feature_importance_{safe}.png")


def plot_supply_chain_insights(df: pd.DataFrame):
    """Domain-specific insight plots."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. Revenue vs Lead time
    if "Lead times" in df.columns and "Revenue generated" in df.columns:
        axes[0, 0].scatter(df["Lead times"], df["Revenue generated"],
                           alpha=0.5, color="steelblue", s=20)
        axes[0, 0].set_title("Revenue vs Lead Time", fontsize=12, fontweight="bold")
        axes[0, 0].set_xlabel("Lead Time (days)")
        axes[0, 0].set_ylabel("Revenue ($)")

    # 2. Stock levels by product type
    if "Stock levels" in df.columns and "Product type" in df.columns:
        stock_by_type = df.groupby("Product type")["Stock levels"].mean().sort_values(ascending=False)
        axes[0, 1].bar(stock_by_type.index.astype(str), stock_by_type.values,
                       color=sns.color_palette("pastel"), edgecolor="black")
        axes[0, 1].set_title("Avg Stock Levels by Product Type", fontsize=12, fontweight="bold")
        axes[0, 1].set_xlabel("Product Type")
        axes[0, 1].set_ylabel("Avg Stock Levels")

    # 3. Shipping costs vs Revenue
    if "Shipping costs" in df.columns and "Revenue generated" in df.columns:
        axes[1, 0].scatter(df["Shipping costs"], df["Revenue generated"],
                           alpha=0.5, color="tomato", s=20)
        axes[1, 0].set_title("Revenue vs Shipping Costs", fontsize=12, fontweight="bold")
        axes[1, 0].set_xlabel("Shipping Costs ($)")
        axes[1, 0].set_ylabel("Revenue ($)")

    # 4. Order quantities distribution by transportation mode
    if "Order quantities" in df.columns and "Transportation modes" in df.columns:
        transport_groups = df.groupby("Transportation modes")["Order quantities"].mean().sort_values(ascending=False)
        axes[1, 1].bar(transport_groups.index.astype(str), transport_groups.values,
                       color=sns.color_palette("Set2"), edgecolor="black")
        axes[1, 1].set_title("Avg Order Qty by Transportation Mode", fontsize=12, fontweight="bold")
        axes[1, 1].set_xlabel("Transportation Mode")
        axes[1, 1].set_ylabel("Avg Order Quantity")

    plt.suptitle("Supply Chain Operational Insights", fontsize=15, fontweight="bold")
    plt.tight_layout()
    _save(fig, "14_supply_chain_insights.png")
