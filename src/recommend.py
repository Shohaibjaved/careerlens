"""
recommend.py — CareerLens skill & career-path recommender.

Data-driven, fully explainable (no black box):
  * Skill recommendations: skill areas linked to higher median pay that the
    user does NOT already have -> "learning this area is associated with +$X".
  * Career-path recommendations: job titles whose typical skill set overlaps
    with the user's, but with a higher median salary -> a realistic next step.

Used by the Streamlit app and runnable standalone for a quick demo:
    python src/recommend.py
"""
from pathlib import Path

import pandas as pd

DATA = Path("data/processed/careerlens_clean.csv")
MIN_TITLE_COUNT = 20   # ignore rare titles when computing reliable medians
MIN_SKILL_COUNT = 50


class CareerRecommender:
    def __init__(self, data_path: Path = DATA):
        self.df = pd.read_csv(data_path)
        self.overall_median = self.df["annual_salary"].median()
        self._build_skill_stats()
        self._build_title_stats()

    def _build_skill_stats(self):
        rows = []
        exploded = self.df.assign(
            skill=self.df["skills"].str.split(", ")
        ).explode("skill")
        for skill, grp in exploded.groupby("skill"):
            if skill in ("None listed", "") or len(grp) < MIN_SKILL_COUNT:
                continue
            rows.append((skill, grp["annual_salary"].median(), len(grp)))
        self.skill_stats = (
            pd.DataFrame(rows, columns=["skill", "median_salary", "count"])
            .sort_values("median_salary", ascending=False)
            .reset_index(drop=True)
        )

    def _build_title_stats(self):
        # Median salary + dominant skill set per (reasonably common) title.
        agg = self.df.groupby("title").agg(
            median_salary=("annual_salary", "median"),
            count=("annual_salary", "size"),
        )
        agg = agg[agg["count"] >= MIN_TITLE_COUNT]
        # Build each title's characteristic skill set.
        skill_sets = {}
        for title in agg.index:
            sub = self.df[self.df["title"] == title]["skills"]
            skills = set()
            for s in sub:
                skills.update(x for x in s.split(", ") if x and x != "None listed")
            skill_sets[title] = skills
        agg["skill_set"] = agg.index.map(skill_sets)
        self.title_stats = agg.sort_values("median_salary", ascending=False)

    def recommend_skills(self, current_skills, top_n=5):
        """Higher-paying skill areas the user doesn't already have."""
        have = {s.strip() for s in current_skills}
        recs = self.skill_stats[~self.skill_stats["skill"].isin(have)].copy()
        recs["uplift_vs_median"] = recs["median_salary"] - self.overall_median
        recs = recs[recs["median_salary"] > self.overall_median]
        return recs.head(top_n)[["skill", "median_salary", "uplift_vs_median", "count"]]

    def recommend_careers(self, current_skills, current_salary=None, top_n=5):
        """Titles with overlapping skills but higher median pay (a next step)."""
        have = {s.strip() for s in current_skills if s.strip()}
        floor = current_salary if current_salary is not None else self.overall_median
        rows = []
        for title, row in self.title_stats.iterrows():
            if row["median_salary"] <= floor:
                continue
            overlap = have & row["skill_set"]
            if not have:
                similarity = 0.0
            else:
                union = have | row["skill_set"]
                similarity = len(overlap) / len(union) if union else 0.0
            rows.append((title, row["median_salary"], similarity,
                         ", ".join(sorted(overlap)), int(row["count"])))
        out = pd.DataFrame(
            rows, columns=["title", "median_salary", "skill_match", "shared_skills", "count"]
        )
        # Rank by skill relevance first, then pay.
        out = out.sort_values(["skill_match", "median_salary"], ascending=False)
        return out.head(top_n).reset_index(drop=True)


def main():
    rec = CareerRecommender()
    print(f"Overall median salary: ${rec.overall_median:,.0f}\n")
    print("=== Top-paying skill areas overall ===")
    print(rec.skill_stats.head(8).to_string(index=False,
          float_format=lambda v: f"{v:,.0f}"))

    demo_skills = ["Sales", "Marketing"]
    print(f"\n=== Skill recommendations for someone with {demo_skills} ===")
    print(rec.recommend_skills(demo_skills).to_string(index=False,
          float_format=lambda v: f"{v:,.0f}"))

    print(f"\n=== Career-path recommendations (skills={demo_skills}, salary=$60,000) ===")
    print(rec.recommend_careers(demo_skills, current_salary=60_000).to_string(
          index=False, float_format=lambda v: f"{v:,.0f}"))


if __name__ == "__main__":
    main()
