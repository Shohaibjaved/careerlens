"""
Task 4: Feature Engineering
Creates 3 new meaningful features from existing variables and saves an enhanced dataset.

New features:
  1. salary_per_skill  — annual salary divided by number of skills (skill monetization rate)
  2. is_senior         — 1 if experience level is Director or Executive, else 0
  3. region_demand     — how many job postings exist in that region (demand signal)

Run:
    python src/task4_feature_engineering.py
"""
from pathlib import Path
import pandas as pd

INPUT  = Path("data/processed/careerlens_clean.csv")
OUTPUT = Path("data/processed/careerlens_engineered.csv")


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Feature 1: Skill density bucket
    # Rationale: Groups roles into low / medium / high skill count bands.
    # This is derived purely from n_skills (no leakage of annual_salary).
    # Roles requiring many skill areas are typically more senior and better paid.
    df["skill_density"] = pd.cut(
        df["n_skills"],
        bins=[-1, 2, 5, 100],
        labels=[0, 1, 2],   # 0=few, 1=medium, 2=many
    ).astype(int)

    # Feature 2: Is senior role
    # Rationale: Experience level has many categories. Collapsing Director and
    # Executive into a single binary flag gives a strong, clean signal that the
    # model can use without relying on sparse one-hot columns.
    senior_levels = {"Director", "Executive"}
    df["is_senior"] = df["experience_level"].isin(senior_levels).astype(int)

    # Feature 3: Region demand (posting count per region)
    # Rationale: Regions with more postings indicate a hot job market which
    # typically drives up salaries through competition. This encodes market
    # size directly as a numeric feature.
    region_counts = df["region"].value_counts().rename("region_demand")
    df = df.merge(region_counts, left_on="region", right_index=True, how="left")
    df["region_demand"] = df["region_demand"].fillna(1).astype(int)

    return df


def main():
    df = pd.read_csv(INPUT)
    print(f"Original dataset: {len(df):,} rows, {len(df.columns)} columns")
    print(f"Columns before: {list(df.columns)}\n")

    df_eng = create_features(df)

    new_cols = ["skill_density", "is_senior", "region_demand"]
    print("=== New Features Created ===\n")

    print("1. skill_density — Skill count bucket (0=few, 1=medium, 2=many)")
    print(df_eng["skill_density"].value_counts().sort_index().to_string())
    print()

    print("2. is_senior — 1 if Director/Executive, else 0")
    print(df_eng["is_senior"].value_counts().to_string())
    print()

    print("3. region_demand — Number of job postings in the same region")
    print(df_eng["region_demand"].describe().apply(lambda x: f"{x:,.0f}"))
    print()

    df_eng.to_csv(OUTPUT, index=False)
    print(f"Saved engineered dataset: {OUTPUT}")
    print(f"Columns after: {len(df_eng.columns)} total ({len(new_cols)} new added)")


if __name__ == "__main__":
    main()
