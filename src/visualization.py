"""
INGRES Groundwater Risk Classification — Visualization Generator.

Generates compressed, publication-styled evaluation plots using an earthy
stone-and-forest palette (matching the web dashboard):
  1. results/model_comparison.png     — Classifier Weighted F1 & CV Accuracy
  2. results/actual_vs_predicted.png  — Normalized Confusion Matrix on held-out test split
  3. results/feature_importance.png   — Aggregated Random Forest Feature Importance
"""
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import train_test_split

from src.model import extract_feature_importances, train
from src.preprocessing import RISK_CATEGORIES, get_feature_target_split, load_and_preprocess

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
RESULTS_DIR = PROJECT_ROOT / "results"

# Warm editorial palette (no neon/AI blue)
BG_COLOR = "#FAF8F5"
PANEL_COLOR = "#F2EFE9"
TEXT_COLOR = "#1C1917"
MUTED_COLOR = "#57534E"
PRIMARY_GREEN = "#2D6A4F"
AMBER_ACCENT = "#B45309"
TERRACOTTA = "#9A3412"
GRID_COLOR = "#E5E0D8"


def apply_editorial_style():
    plt.rcParams.update({
        "figure.facecolor": BG_COLOR,
        "axes.facecolor": PANEL_COLOR,
        "axes.edgecolor": GRID_COLOR,
        "axes.labelcolor": TEXT_COLOR,
        "xtick.color": MUTED_COLOR,
        "ytick.color": MUTED_COLOR,
        "text.color": TEXT_COLOR,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    })


def generate_plots(data_path: Path = None, output_dir: Path = None):
    output_dir = Path(output_dir or RESULTS_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    apply_editorial_style()

    results_csv = output_dir / "model_results.csv"
    model_pkl = output_dir / "groundwater_random_forest.pkl"
    if not results_csv.exists() or not model_pkl.exists():
        train(data_path=data_path, output_dir=output_dir, verbose=False)

    results = pd.read_csv(results_csv)
    pipeline = joblib.load(model_pkl)

    # 1. Model Comparison Plot
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(results))
    width = 0.36
    ax.bar(x - width / 2, results["Weighted F1"], width, label="Test Weighted F1", color=PRIMARY_GREEN)
    ax.bar(x + width / 2, results["CV Accuracy (5-Fold)"], width, label="5-Fold CV Accuracy", color=AMBER_ACCENT)
    ax.set_xticks(x)
    ax.set_xticklabels(results["Model"], rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("CGWB Risk Classification — Model Comparison (Leakage-Free)")
    ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.7)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison.png", dpi=140)
    plt.close(fig)

    # 2. Confusion Matrix (saved to actual_vs_predicted.png for compatibility)
    df = load_and_preprocess(data_path=data_path, verbose=False)
    X, y = get_feature_target_split(df)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y if y.value_counts().min() >= 2 else None
    )
    y_pred = pipeline.predict(X_test)
    labels = [c for c in RISK_CATEGORIES if c in set(y_test) | set(y_pred)]
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="YlGn", colorbar=False, values_format="d")
    ax.set_title("Actual vs. Predicted CGWB Risk Category (Held-Out Test Split)")
    ax.set_xlabel("Predicted Category")
    ax.set_ylabel("Actual CGWB Category")
    plt.xticks(rotation=15)
    fig.tight_layout()
    fig.savefig(output_dir / "actual_vs_predicted.png", dpi=140)
    plt.close(fig)

    # 3. Feature Importance Plot
    imp_df = extract_feature_importances(pipeline)
    if not imp_df.empty:
        top_imp = imp_df.head(10).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8.2, 4.8))
        ax.barh(top_imp["Feature"], top_imp["Importance"], color=PRIMARY_GREEN, height=0.62)
        ax.set_xlabel("Relative Importance (Gini Reduction)")
        ax.set_title("Random Forest Feature Importance — Physical & Demand Drivers")
        ax.grid(axis="x", color=GRID_COLOR, linestyle="--", linewidth=0.7)
        fig.tight_layout()
        fig.savefig(output_dir / "feature_importance.png", dpi=140)
        plt.close(fig)


if __name__ == "__main__":
    generate_plots()
