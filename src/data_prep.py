"""
data_prep.py — CareerLens data preparation pipeline.

Builds a clean, model-ready table from the LinkedIn Job Postings dataset:
  1. Load postings.csv (123,849 rows) and keep rows that have a salary.
  2. Normalize every pay period (hourly/weekly/monthly/yearly) to ANNUAL USD.
  3. Join decoded job skills (job_skills.csv + skills.csv) per posting.
  4. Clean features (title, location, experience, work type, remote).
  5. Save data/processed/careerlens_clean.csv

Run:
    python src/data_prep.py
"""
from pathlib import Path
import pandas as pd

RAW = Path("data/raw")
PROCESSED = Path("data/processed")
PROCESSED.mkdir(parents=True, exist_ok=True)

# Hours/periods per year used to annualize salaries.
# 2080 = 40 hours/week * 52 weeks (standard full-time assumption).
PERIODS_PER_YEAR = {
    "YEARLY": 1,
    "MONTHLY": 12,
    "WEEKLY": 52,
    "BIWEEKLY": 26,
    "HOURLY": 2080,
}

# Salaries outside this annual USD range are treated as data-entry errors.
MIN_ANNUAL = 10_000
MAX_ANNUAL = 1_000_000


def load_postings() -> pd.DataFrame:
    cols = [
        "job_id", "title", "location", "formatted_experience_level",
        "formatted_work_type", "remote_allowed", "currency",
        "med_salary", "min_salary", "max_salary", "pay_period",
    ]
    df = pd.read_csv(RAW / "postings.csv", usecols=cols, low_memory=False)
    print(f"Loaded postings: {len(df):,} rows")
    return df


def annualize_salary(df: pd.DataFrame) -> pd.DataFrame:
    """Create a single annual-USD salary target from min/med/max + pay_period."""
    # Best point estimate of the raw salary: prefer median, else midpoint of min/max.
    base = df["med_salary"].copy()
    midpoint = df[["min_salary", "max_salary"]].mean(axis=1)
    base = base.fillna(midpoint)

    multiplier = df["pay_period"].map(PERIODS_PER_YEAR)
    df["annual_salary"] = base * multiplier
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # Keep only rows where we could compute an annual salary.
    df = df.dropna(subset=["annual_salary"]).copy()

    # USD only — avoids mixing currencies without FX rates. (currency may be NaN
    # on USD-denominated US postings, so keep NaN too.)
    df = df[df["currency"].isin(["USD"]) | df["currency"].isna()]

    # Remove impossible / error salaries.
    df = df[(df["annual_salary"] >= MIN_ANNUAL) & (df["annual_salary"] <= MAX_ANNUAL)]

    # Tidy categorical features.
    df["formatted_experience_level"] = df["formatted_experience_level"].fillna("Not specified")
    df["formatted_work_type"] = df["formatted_work_type"].fillna("Not specified")
    df["remote_allowed"] = df["remote_allowed"].fillna(0).astype(int)

    # Location -> keep the state/country part (after the last comma) to reduce cardinality.
    df["location"] = df["location"].fillna("Unknown").str.strip()
    df["region"] = df["location"].str.split(",").str[-1].str.strip()

    df = df.rename(columns={
        "formatted_experience_level": "experience_level",
        "formatted_work_type": "work_type",
    })
    return df


def attach_skills(df: pd.DataFrame) -> pd.DataFrame:
    """Join decoded skill names per job_id as a comma-separated 'skills' column."""
    job_skills = pd.read_csv(RAW / "job_skills.csv")
    skill_map = pd.read_csv(RAW / "skills.csv").set_index("skill_abr")["skill_name"].to_dict()
    job_skills["skill_name"] = job_skills["skill_abr"].map(skill_map).fillna(job_skills["skill_abr"])

    grouped = (
        job_skills.groupby("job_id")["skill_name"]
        .apply(lambda s: ", ".join(sorted(set(s))))
        .rename("skills")
    )
    n_skills = job_skills.groupby("job_id")["skill_name"].nunique().rename("n_skills")

    df = df.merge(grouped, on="job_id", how="left").merge(n_skills, on="job_id", how="left")
    df["skills"] = df["skills"].fillna("None listed")
    df["n_skills"] = df["n_skills"].fillna(0).astype(int)
    return df


def main():
    df = load_postings()
    df = annualize_salary(df)
    df = clean(df)
    df = attach_skills(df)

    keep = [
        "job_id", "title", "region", "location", "experience_level",
        "work_type", "remote_allowed", "skills", "n_skills",
        "pay_period", "annual_salary",
    ]
    df = df[keep].reset_index(drop=True)

    out = PROCESSED / "careerlens_clean.csv"
    df.to_csv(out, index=False)

    print(f"\nClean dataset: {len(df):,} rows -> {out}")
    print(f"Salary (annual USD): min={df.annual_salary.min():,.0f}  "
          f"median={df.annual_salary.median():,.0f}  max={df.annual_salary.max():,.0f}")
    print(f"Unique titles: {df.title.nunique():,} | unique regions: {df.region.nunique():,}")
    print("\nExperience level counts:")
    print(df.experience_level.value_counts().to_string())


if __name__ == "__main__":
    main()
