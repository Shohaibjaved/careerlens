"""
Task 6: Model Evaluation — Regression metrics for all models.

Metrics used (regression problem):
  MAE  (Mean Absolute Error)    — average dollar error, easy to interpret
  RMSE (Root Mean Squared Error) — penalizes large errors more than MAE
  R²   (Coefficient of Determination) — 1.0 = perfect, 0 = predicts mean only

Why not Accuracy / Precision / Recall / F1 / Confusion Matrix?
  Those metrics require a DISCRETE target (class labels).
  Annual salary is a CONTINUOUS numeric variable.
  Using accuracy on a regression output is mathematically undefined.
  The correct evaluation suite for regression is MAE, RMSE, and R².

Outputs:
  reports/figures/task6_model_comparison.png   bar charts MAE / RMSE / R²
  reports/figures/task6_actual_vs_predicted.png scatter for best model
  reports/figures/task6_residuals.png           residual histogram
  reports/figures/task6_feature_importance.png  top 15 features (best model)

Run (after task5_train_all_models.py):
    python src/task6_evaluate.py
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from task5_train_all_models import load_data, RANDOM_STATE

MODELS = Path("models")
FIG    = Path("reports/figures")
FIG.mkdir(parents=True, exist_ok=True)

COLORS = {
    "Linear Regression": "#4C72B0",
    "KNN":               "#DD8452",
    "Decision Tree":     "#55A868",
    "Random Forest":     "#C44E52",
    "SVR":               "#8172B2",
    "XGBoost":           "#937860",
    "LightGBM":          "#DA8BC3",
}


def main():
    metrics = pd.read_csv(MODELS / "metrics_all.csv", index_col=0)

    print("=" * 65)
    print("TASK 6 — MODEL EVALUATION RESULTS")
    print("=" * 65)
    print(f"\n{'Model':<20} {'MAE ($)':>12} {'RMSE ($)':>12} {'R²':>8}")
    print("-" * 55)
    for name, row in metrics.iterrows():
        print(f"{name:<20} {row['MAE']:>12,.0f} {row['RMSE']:>12,.0f} {row['R2']:>8.4f}")

    best_name = metrics["R2"].idxmax()
    worst_name = metrics["R2"].idxmin()
    print(f"\nBest  model: {best_name}  (R²={metrics.loc[best_name,'R2']:.4f})")
    print(f"Worst model: {worst_name} (R²={metrics.loc[worst_name,'R2']:.4f})")

    # ---- Bar charts: MAE / RMSE / R² ----
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    bar_colors = [COLORS.get(n, "#4C72B0") for n in metrics.index]

    for ax, col, label in zip(axes,
                               ["MAE", "RMSE", "R2"],
                               ["MAE ($)", "RMSE ($)", "R²"]):
        bars = ax.bar(metrics.index, metrics[col], color=bar_colors)
        ax.set_title(label, fontsize=13, fontweight="bold")
        ax.set_xticklabels(metrics.index, rotation=35, ha="right", fontsize=9)
        ax.bar_label(bars,
                     labels=[f"{v:,.0f}" if col != "R2" else f"{v:.3f}"
                             for v in metrics[col]],
                     padding=3, fontsize=8)
    fig.suptitle("Task 6 — Model Comparison (Regression Metrics)", fontsize=14)
    fig.tight_layout()
    fig.savefig(FIG / "task6_model_comparison.png", dpi=130)
    plt.close(fig)
    print("\nSaved: task6_model_comparison.png")

    # ---- Rebuild test split ----
    X, y, _ = load_data()
    y_log = np.log1p(y)
    _, X_test, _, y_test = train_test_split(
        X, y_log, test_size=0.2, random_state=RANDOM_STATE)
    y_test_dollars = np.expm1(y_test)

    best = joblib.load(MODELS / "best_model.pkl")
    pred = np.clip(np.expm1(best.predict(X_test)), 0, None)

    # ---- Actual vs Predicted ----
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test_dollars / 1000, pred / 1000,
               s=5, alpha=0.2, color="#4C72B0")
    lim = [0, max(y_test_dollars.max(), pred.max()) / 1000]
    ax.plot(lim, lim, "r--", linewidth=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual Salary ($K)")
    ax.set_ylabel("Predicted Salary ($K)")
    ax.set_title(f"Actual vs Predicted — {best_name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "task6_actual_vs_predicted.png", dpi=130)
    plt.close(fig)
    print("Saved: task6_actual_vs_predicted.png")

    # ---- Residuals ----
    residuals = y_test_dollars - pred
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(residuals / 1000, bins=60, color="#55A868", edgecolor="white")
    ax.axvline(0, color="red", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Residual (Actual − Predicted, $K)")
    ax.set_ylabel("Count")
    ax.set_title(f"Residual Distribution — {best_name}")
    fig.tight_layout()
    fig.savefig(FIG / "task6_residuals.png", dpi=130)
    plt.close(fig)
    print("Saved: task6_residuals.png")

    # ---- Feature Importance ----
    model_obj = best.named_steps["model"]
    if hasattr(model_obj, "feature_importances_"):
        try:
            names = best.named_steps["prep"].get_feature_names_out()
        except Exception:
            names = np.array([f"f{i}" for i in range(len(model_obj.feature_importances_))])
        imp = (pd.Series(model_obj.feature_importances_, index=names)
               .sort_values()[-15:])
        fig, ax = plt.subplots(figsize=(9, 6))
        imp.plot(kind="barh", ax=ax, color="#C44E52")
        ax.set_title(f"Top 15 Feature Importances — {best_name}")
        ax.set_xlabel("Importance score")
        fig.tight_layout()
        fig.savefig(FIG / "task6_feature_importance.png", dpi=130)
        plt.close(fig)
        print("Saved: task6_feature_importance.png")

    print(f"\nAll figures saved to {FIG}/")


if __name__ == "__main__":
    main()
