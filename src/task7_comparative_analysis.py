"""
Task 7: Comparative Analysis — Critical analysis of all algorithms.

For each algorithm this script explains:
  - Why it performed well or poorly
  - What assumptions it makes
  - Effect of feature scaling
  - Effect of dimensionality
  - Overfitting / underfitting tendency

Outputs:
  reports/task7_comparative_analysis.txt   full written analysis
  reports/figures/task7_radar_chart.png    radar chart comparing models

Run (after task6_evaluate.py):
    python src/task7_comparative_analysis.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS  = Path("models")
REPORTS = Path("reports")
REPORTS.mkdir(exist_ok=True)
FIG     = Path("reports/figures")
FIG.mkdir(parents=True, exist_ok=True)


ANALYSIS = {
    "Linear Regression": {
        "why_good":    "Fast to train, no hyperparameters, strong baseline.",
        "why_poor":    "Assumes a LINEAR relationship between features and salary. "
                       "Real salary data is non-linear (e.g., a Director earns "
                       "disproportionately more, not just linearly more). "
                       "Cannot capture interaction effects between title + skills.",
        "assumptions": "Linear relationship, no multicollinearity, homoscedastic residuals.",
        "scaling":     "Required — coefficients are scale-dependent. StandardScaler applied.",
        "dimensionality": "Handles high dimensions well but may underfit if true "
                          "relationship is non-linear.",
        "overfit":     "Tends to UNDERFIT on this dataset due to the linearity constraint.",
    },
    "KNN": {
        "why_good":    "No distributional assumptions; learns any shape of boundary.",
        "why_poor":    "Suffers from the CURSE OF DIMENSIONALITY — with 40+ features "
                       "(skill flags + encoded columns), the notion of 'nearest neighbor' "
                       "breaks down because all points become equidistant in high-dim space. "
                       "Also slow at prediction time (computes distance to all training rows).",
        "assumptions": "Similar feature vectors should have similar salaries.",
        "scaling":     "CRITICAL — KNN uses Euclidean distance. Without scaling, "
                       "high-magnitude features (e.g., region_demand in thousands) "
                       "dominate and distort distances. StandardScaler is mandatory.",
        "dimensionality": "Performance DEGRADES with many features (curse of dimensionality). "
                          "Feature selection before KNN would improve results.",
        "overfit":     "Small k → overfitting; Large k → underfitting. k=10 is a compromise.",
    },
    "Decision Tree": {
        "why_good":    "Fully interpretable (can be visualized as a tree), "
                       "handles non-linearity naturally, no scaling required.",
        "why_poor":    "Prone to OVERFITTING — a deep tree memorizes training data. "
                       "Salary has high variance (noise), so single trees are unstable "
                       "and change significantly with small data changes.",
        "assumptions": "Recursive binary splits can partition the feature space effectively.",
        "scaling":     "Not required — splits are based on thresholds, not distances.",
        "dimensionality": "Handles high dimensionality but selects only a few features "
                          "at each split. May ignore useful features.",
        "overfit":     "HIGH overfitting risk. max_depth=12 and min_samples_leaf=10 "
                       "are used to control this.",
    },
    "Random Forest": {
        "why_good":    "Ensemble of 200 trees → averages out individual tree variance. "
                       "Robust to outliers, handles non-linearity, works well with "
                       "mixed feature types (categorical + numeric + binary flags).",
        "why_poor":    "Slower to train and predict than a single tree. "
                       "Less accurate than boosting methods (XGBoost) on "
                       "structured tabular data with many weak features.",
        "assumptions": "Random sampling of features at each split reduces correlation "
                       "between individual trees.",
        "scaling":     "Not required — tree splits are threshold-based.",
        "dimensionality": "Naturally performs feature selection at each split. "
                          "Handles 40+ features well.",
        "overfit":     "LOW risk. Bagging + averaging decorrelate the trees and reduce variance.",
    },
    "SVR": {
        "why_good":    "Effective in high-dimensional spaces; uses the kernel trick "
                       "(RBF kernel) to model non-linear salary patterns.",
        "why_poor":    "Very SLOW on large datasets (O(n²) to O(n³) training time). "
                       "With 35,000+ rows it is computationally expensive. "
                       "Hyperparameter tuning (C, epsilon, gamma) is critical and "
                       "difficult to get right without cross-validation.",
        "assumptions": "The RBF kernel maps data to a high-dim space where a "
                       "linear boundary can separate salary regions.",
        "scaling":     "CRITICAL — SVR uses inner products / distances. "
                       "Features on different scales dominate the kernel. "
                       "StandardScaler is mandatory.",
        "dimensionality": "Works in high-dim due to kernel trick, but computation "
                          "cost grows steeply with dataset size.",
        "overfit":     "Controlled by C (regularization) and epsilon (margin width). "
                       "With proper tuning, moderate overfitting risk.",
    },
    "XGBoost": {
        "why_good":    "Gradient boosting iteratively corrects previous errors. "
                       "Handles non-linearity, feature interactions, and mixed types. "
                       "Built-in regularization (L1/L2). Best performance on "
                       "structured tabular data in practice.",
        "why_poor":    "More hyperparameters to tune. Slower to train than simpler models. "
                       "Less interpretable than a single Decision Tree.",
        "assumptions": "Additive model — each new tree corrects residuals of the ensemble.",
        "scaling":     "Not required for tree-based split logic.",
        "dimensionality": "Handles high dimensions through feature subsampling "
                          "(colsample_bytree=0.8).",
        "overfit":     "LOW risk with subsample + colsample + regularization tuning.",
    },
}


def write_text_report(metrics: pd.DataFrame):
    lines = []
    lines.append("=" * 70)
    lines.append("TASK 7 — COMPARATIVE ANALYSIS OF ALGORITHMS")
    lines.append("Dataset: LinkedIn Job Postings 2023–24 | Problem: Salary Regression")
    lines.append("=" * 70)

    for name in metrics.index:
        a = ANALYSIS.get(name, {})
        lines.append(f"\n{'─'*60}")
        lines.append(f"Algorithm : {name}")
        lines.append(f"MAE       : ${metrics.loc[name,'MAE']:>10,.0f}")
        lines.append(f"RMSE      : ${metrics.loc[name,'RMSE']:>10,.0f}")
        lines.append(f"R²        : {metrics.loc[name,'R2']:>10.4f}")
        lines.append(f"\nWhy it performed WELL:")
        lines.append(f"  {a.get('why_good','—')}")
        lines.append(f"\nWhy it performed POORLY:")
        lines.append(f"  {a.get('why_poor','—')}")
        lines.append(f"\nKey Assumptions:")
        lines.append(f"  {a.get('assumptions','—')}")
        lines.append(f"\nEffect of Feature Scaling:")
        lines.append(f"  {a.get('scaling','—')}")
        lines.append(f"\nEffect of Dimensionality:")
        lines.append(f"  {a.get('dimensionality','—')}")
        lines.append(f"\nOverfitting / Underfitting:")
        lines.append(f"  {a.get('overfit','—')}")

    lines.append("\n" + "=" * 70)
    lines.append("SUMMARY COMPARISON TABLE")
    lines.append("=" * 70)
    header = f"{'Algorithm':<20} {'MAE ($)':>10} {'RMSE ($)':>10} {'R²':>7} {'Needs Scale':>12} {'Overfit Risk':>13}"
    lines.append(header)
    lines.append("-" * 75)

    scale_map   = {"Linear Regression":"Yes","KNN":"Yes","Decision Tree":"No",
                   "Random Forest":"No","SVR":"Yes","XGBoost":"No"}
    overfit_map = {"Linear Regression":"Underfit","KNN":"Medium","Decision Tree":"High",
                   "Random Forest":"Low","SVR":"Medium","XGBoost":"Low"}

    for name in metrics.index:
        r = metrics.loc[name]
        lines.append(
            f"{name:<20} {r['MAE']:>10,.0f} {r['RMSE']:>10,.0f} "
            f"{r['R2']:>7.4f} {scale_map.get(name,'?'):>12} "
            f"{overfit_map.get(name,'?'):>13}"
        )

    out = REPORTS / "task7_comparative_analysis.txt"
    content = "\n".join(lines)
    out.write_text(content, encoding="utf-8")
    sys.stdout.buffer.write((content + "\n").encode("utf-8", errors="replace"))
    sys.stdout.buffer.write(f"Saved: {out}\n".encode("utf-8"))


def draw_radar(metrics: pd.DataFrame):
    models = list(metrics.index)
    # Normalize each metric to [0,1] (higher is better for all three)
    mae_norm  = 1 - (metrics["MAE"]  - metrics["MAE"].min())  / (metrics["MAE"].max()  - metrics["MAE"].min())
    rmse_norm = 1 - (metrics["RMSE"] - metrics["RMSE"].min()) / (metrics["RMSE"].max() - metrics["RMSE"].min())
    r2_norm   = (metrics["R2"] - metrics["R2"].min()) / (metrics["R2"].max() - metrics["R2"].min())

    cats = ["MAE\n(lower=better)", "RMSE\n(lower=better)", "R²\n(higher=better)"]
    N    = len(cats)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    palette = plt.cm.tab10(np.linspace(0, 1, len(models)))

    for idx, name in enumerate(models):
        values = [mae_norm[name], rmse_norm[name], r2_norm[name]]
        values += values[:1]
        ax.plot(angles, values, linewidth=2, label=name, color=palette[idx])
        ax.fill(angles, values, alpha=0.07, color=palette[idx])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(cats, size=11)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], size=8)
    ax.set_title("Task 7 — Algorithm Performance Radar\n(normalized, outer edge = best)",
                 size=13, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "task7_radar_chart.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("Saved: task7_radar_chart.png")


def main():
    metrics = pd.read_csv(MODELS / "metrics_all.csv", index_col=0)
    write_text_report(metrics)
    draw_radar(metrics)


if __name__ == "__main__":
    main()
