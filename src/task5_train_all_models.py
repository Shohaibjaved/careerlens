"""
Task 5: Model Development — Train and compare all required algorithms.

Algorithms (regression versions):
  1. K-Nearest Neighbors  (KNeighborsRegressor)
  2. Decision Tree        (DecisionTreeRegressor)
  3. Random Forest        (RandomForestRegressor)
  4. Support Vector       (SVR)
  5. XGBoost              (XGBRegressor)   — bonus
  6. Linear Regression    (LinearRegression) — baseline

NOTE on Naive Bayes:
  GaussianNB is a probabilistic CLASSIFICATION algorithm. It models
  P(class | features) and requires a discrete target. Annual salary is a
  continuous numeric variable; Naive Bayes has no regression counterpart
  and cannot be applied here.

Target: log1p(annual_salary) — salary is right-skewed, log scale stabilizes
        variance and improves all tree and linear models.

Outputs:
  models/all_models.pkl        dict of all fitted pipelines
  models/best_model.pkl        best single pipeline (highest R2)
  models/metrics_all.csv       MAE / RMSE / R2 for every model
  models/feature_options.json  dropdown options for the Streamlit app

Run:
    python src/task5_train_all_models.py
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, TargetEncoder, StandardScaler
from xgboost import XGBRegressor

DATA   = Path("data/processed/careerlens_engineered.csv")
MODELS = Path("models")
MODELS.mkdir(exist_ok=True)

TARGET_COLS  = ["title", "region"]
ONEHOT_COLS  = ["experience_level", "work_type", "pay_period"]
NUMERIC_COLS = ["n_skills", "remote_allowed", "skill_density",
                "is_senior", "region_demand"]
RANDOM_STATE = 42


def load_data():
    df = pd.read_csv(DATA)
    skills = df["skills"].str.get_dummies(sep=", ").add_prefix("skill_")
    skill_cols = list(skills.columns)
    X = pd.concat([df[TARGET_COLS + ONEHOT_COLS + NUMERIC_COLS], skills], axis=1)
    y = df["annual_salary"].values
    return X, y, skill_cols


def build_preprocessor(skill_cols, scale=False):
    """
    scale=True  adds StandardScaler to numeric+skill columns.
    KNN and SVR require feature scaling; tree-based models do not.
    """
    numeric_pipe = (
        Pipeline([("scaler", StandardScaler())])
        if scale else "passthrough"
    )
    return ColumnTransformer(
        transformers=[
            ("target",  TargetEncoder(random_state=RANDOM_STATE), TARGET_COLS),
            ("onehot",  OneHotEncoder(handle_unknown="ignore"),   ONEHOT_COLS),
            ("numeric", numeric_pipe, NUMERIC_COLS + skill_cols),
        ],
        remainder="drop",
    )


def get_model_configs(skill_cols):
    """Return (name, model, needs_scaling) tuples."""
    return [
        ("Linear Regression",
         LinearRegression(), True),

        ("KNN",
         KNeighborsRegressor(n_neighbors=10, n_jobs=-1), True),

        ("Decision Tree",
         DecisionTreeRegressor(max_depth=12, min_samples_leaf=10,
                               random_state=RANDOM_STATE), False),

        ("Random Forest",
         RandomForestRegressor(n_estimators=200, max_depth=25,
                               min_samples_leaf=3, n_jobs=-1,
                               random_state=RANDOM_STATE), False),

        ("SVR",
         SVR(kernel="rbf", C=10, epsilon=0.1), True),

        ("XGBoost",
         XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=7,
                      subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                      random_state=RANDOM_STATE, verbosity=0), False),
    ]


def score_model(pipeline, X_test, y_test_dollars):
    pred = np.expm1(pipeline.predict(X_test))
    pred = np.clip(pred, 0, None)
    return {
        "MAE":  mean_absolute_error(y_test_dollars, pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_test_dollars, pred))),
        "R2":   r2_score(y_test_dollars, pred),
    }


def main():
    X, y, skill_cols = load_data()
    y_log = np.log1p(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_log, test_size=0.2, random_state=RANDOM_STATE)
    y_test_dollars = np.expm1(y_test)

    print(f"Training rows : {len(X_train):,}")
    print(f"Test rows     : {len(X_test):,}")
    print(f"Features      : {len(TARGET_COLS)} target-encoded, "
          f"{len(ONEHOT_COLS)} one-hot, "
          f"{len(NUMERIC_COLS)} numeric (incl. engineered), "
          f"{len(skill_cols)} skill flags\n")

    results, fitted = {}, {}
    for name, model, needs_scale in get_model_configs(skill_cols):
        print(f"Training {name} ...", end=" ", flush=True)
        pipe = Pipeline([
            ("prep",  build_preprocessor(skill_cols, scale=needs_scale)),
            ("model", model),
        ])
        pipe.fit(X_train, y_train)
        scores = score_model(pipe, X_test, y_test_dollars)
        results[name] = scores
        fitted[name]  = pipe
        print(f"MAE=${scores['MAE']:>10,.0f}  "
              f"RMSE=${scores['RMSE']:>10,.0f}  "
              f"R2={scores['R2']:.4f}")

    metrics = pd.DataFrame(results).T.sort_values("R2", ascending=False)
    metrics.to_csv(MODELS / "metrics_all.csv")
    print(f"\n--- Ranked by R² ---\n{metrics.to_string(float_format=lambda v: f'{v:,.3f}')}")

    joblib.dump(fitted, MODELS / "all_models.pkl")

    best_name = metrics.index[0]
    joblib.dump(fitted[best_name], MODELS / "best_model.pkl")
    print(f"\nBest model: {best_name}  ->  models/best_model.pkl")

    df = pd.read_csv(DATA)
    skills_raw = df["skills"].str.get_dummies(sep=", ").add_prefix("skill_")
    options = {
        "experience_levels": sorted(df.experience_level.unique().tolist()),
        "work_types":        sorted(df.work_type.unique().tolist()),
        "pay_periods":       sorted(df.pay_period.dropna().unique().tolist()),
        "regions":           sorted(df.region.dropna().unique().tolist()),
        "skill_areas":       [c.replace("skill_", "") for c in skills_raw.columns],
        "median_salary":     float(df.annual_salary.median()),
    }
    with open(MODELS / "feature_options.json", "w", encoding="utf-8") as f:
        json.dump(options, f, indent=2)

    print("Saved: models/all_models.pkl  metrics_all.csv  feature_options.json")


if __name__ == "__main__":
    main()
