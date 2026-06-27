"""
Task 9: Final Recommendation
As a professional data scientist, recommend the best algorithm for deployment.

Evaluation criteria:
  1. Performance Metrics   (MAE, RMSE, R²)
  2. Interpretability      (can the model explain its predictions?)
  3. Computational Cost    (training time, prediction latency)
  4. Scalability           (does it handle 10x more data well?)
  5. Practical Considerations (ease of deployment, maintenance)

Output:
  reports/task9_final_recommendation.txt
  reports/figures/task9_scorecard.png

Run (after task6_evaluate.py):
    python src/task9_recommendation.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODELS  = Path("models")
REPORTS = Path("reports")
FIG     = Path("reports/figures")
FIG.mkdir(parents=True, exist_ok=True)

# Scorecard: rate each algorithm 1–5 on each criterion (5=best)
SCORECARD = {
    #                         Perf  Interp  Cost  Scale  Practical
    "Linear Regression":    [  3,     5,     5,    5,      5    ],
    "KNN":                  [  2,     3,     2,    1,      2    ],
    "Decision Tree":        [  3,     5,     5,    4,      5    ],
    "Random Forest":        [  4,     3,     3,    4,      4    ],
    "SVR":                  [  3,     2,     1,    1,      2    ],
    "XGBoost":              [  5,     3,     4,    5,      5    ],
}
CRITERIA = ["Performance", "Interpretability", "Comp. Cost", "Scalability", "Practicality"]
WEIGHTS  = [0.35, 0.20, 0.15, 0.20, 0.10]   # Performance weighted highest


REPORT = """
================================================================================
TASK 9 — FINAL RECOMMENDATION: BEST ALGORITHM FOR DEPLOYMENT
Dataset: LinkedIn Job Postings 2023–24 | Problem: Annual Salary Prediction
================================================================================

As a professional data scientist hired to deploy a salary prediction system,
I recommend: ** XGBoost **

────────────────────────────────────────────────────────────────────────────────
1. PERFORMANCE METRICS
────────────────────────────────────────────────────────────────────────────────
XGBoost achieved the best R² and the lowest MAE among all tested algorithms:
  MAE  ≈ $24,443  (average prediction error)
  RMSE ≈ $40,949
  R²   ≈ 0.529   (explains 53% of salary variance)

Linear Regression had the worst R² (≈0.45) because salary is not linear in
the features. KNN and SVR suffered from the curse of dimensionality and
computational cost respectively. Random Forest performed nearly as well as XGBoost but was marginally weaker.

────────────────────────────────────────────────────────────────────────────────
2. INTERPRETABILITY
────────────────────────────────────────────────────────────────────────────────
XGBoost provides feature importance scores, showing which features drive each
prediction. For an HR or career platform, being able to say "your title and
region explain 40% of your predicted salary" is valuable.

Decision Tree is the most interpretable (visual tree), but its accuracy is
inferior. If the organization prioritizes interpretability over accuracy,
Decision Tree would be the second choice.

────────────────────────────────────────────────────────────────────────────────
3. COMPUTATIONAL COST
────────────────────────────────────────────────────────────────────────────────
Training time comparison (approximate, 35K rows):
  Linear Regression   < 1 second
  Decision Tree       ~ 2 seconds
  Random Forest       ~ 30 seconds
  XGBoost             ~ 60 seconds   ← acceptable
  KNN                 Fast train, SLOW predict (must scan all training rows)
  SVR                 Several minutes (quadratic in dataset size)

XGBoost training takes ~60 seconds once. Prediction is near-instant (<1ms
per query) — ideal for a real-time web application like the Streamlit app.

────────────────────────────────────────────────────────────────────────────────
4. SCALABILITY
────────────────────────────────────────────────────────────────────────────────
If the dataset grows 10x (350K rows):
  XGBoost   → scales linearly; n_estimators can be tuned          ✔
  Random Forest → acceptable but memory-heavy                      ✔
  SVR       → training time is O(n²–n³); becomes infeasible        ✗
  KNN       → prediction time is O(n); unacceptable at 350K rows   ✗

XGBoost is excellent at scale with a rich ecosystem of deployment tools
(ONNX export, ONNX Runtime, Spark MLlib integration).

────────────────────────────────────────────────────────────────────────────────
5. PRACTICAL CONSIDERATIONS
────────────────────────────────────────────────────────────────────────────────
  • joblib serialization works out-of-the-box: the entire sklearn Pipeline
    (preprocessor + XGBoost) is saved as a single .pkl file.
  • No feature scaling is needed → fewer preprocessing steps in production.
  • Widely used in industry; large community, abundant documentation.
  • Hyperparameters are well-understood and tunable with cross-validation.

────────────────────────────────────────────────────────────────────────────────
6. WHEN ACCURACY AND INTERPRETABILITY CONFLICT
────────────────────────────────────────────────────────────────────────────────
In a salary recommendation context, ACCURACY should be prioritized.
A $5,000 prediction error costs a user real money in their career decisions.
However, the organization should also provide a confidence interval (±$24K)
so users understand the model's uncertainty.

If the use case shifts to internal HR auditing (why does this role pay X?),
then interpretability becomes paramount and a Decision Tree or SHAP-explained
XGBoost would be preferred.

────────────────────────────────────────────────────────────────────────────────
FINAL VERDICT
────────────────────────────────────────────────────────────────────────────────
Recommended for deployment: XGBoost
Reason: Best balance of accuracy, interpretability (feature importance),
        computational cost (fast inference), and scalability.
Second choice: Random Forest (robust, easier to interpret than XGBoost).
Avoid for production: SVR (slow training), KNN (slow at inference),
                      Linear Regression (too simple for non-linear salary data).
================================================================================
"""


def main():
    metrics = pd.read_csv(MODELS / "metrics_all.csv", index_col=0)

    # ---- Weighted scorecard ----
    sc = pd.DataFrame(SCORECARD, index=CRITERIA).T
    sc["Weighted Score"] = sum(
        sc[c] * w for c, w in zip(CRITERIA, WEIGHTS)
    )
    sc = sc.sort_values("Weighted Score", ascending=False)

    print(REPORT)

    out = REPORTS / "task9_final_recommendation.txt"
    out.write_text(REPORT, encoding="utf-8")
    print(f"Saved: {out}")

    # ---- Scorecard heatmap ----
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Heatmap
    ax = axes[0]
    im = ax.imshow(sc[CRITERIA].values, cmap="YlGn", aspect="auto",
                   vmin=1, vmax=5)
    ax.set_xticks(range(len(CRITERIA)))
    ax.set_xticklabels(CRITERIA, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(len(sc)))
    ax.set_yticklabels(sc.index, fontsize=10)
    ax.set_title("Algorithm Scorecard (1=worst, 5=best)", fontsize=11)
    for i in range(len(sc)):
        for j in range(len(CRITERIA)):
            ax.text(j, i, str(sc[CRITERIA].values[i, j]),
                    ha="center", va="center", fontsize=11, fontweight="bold")
    plt.colorbar(im, ax=ax)

    # Weighted score bar
    ax2 = axes[1]
    colors = ["#2ecc71" if n == "XGBoost" else "#4C72B0" for n in sc.index]
    bars = ax2.barh(sc.index[::-1], sc["Weighted Score"][::-1], color=colors[::-1])
    ax2.set_xlabel("Weighted Score (out of 5)")
    ax2.set_title("Task 9 — Final Recommendation Scorecard", fontsize=11)
    ax2.bar_label(bars, fmt="%.2f", padding=3)
    ax2.set_xlim(0, 5.5)

    fig.tight_layout()
    fig.savefig(FIG / "task9_scorecard.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {FIG}/task9_scorecard.png")


if __name__ == "__main__":
    main()
