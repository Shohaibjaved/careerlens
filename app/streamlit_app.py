"""
CareerLens — Streamlit app.

A user enters their profile (title, experience, location, skills) and gets:
  1. A predicted annual salary (with a confidence band).
  2. Recommended higher-paying skill areas to learn.
  3. Recommended next-step career titles.

Run:
    streamlit run app/streamlit_app.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Make src importable for the recommender.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from recommend import CareerRecommender  # noqa: E402

MODELS = ROOT / "models"
# Approx. typical error of the best model (test-set MAE) for the confidence band.
TYPICAL_ERROR = 24_500

st.set_page_config(page_title="CareerLens", page_icon="💼", layout="centered")


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODELS / "best_model.pkl")
    with open(MODELS / "feature_options.json", encoding="utf-8") as f:
        options = json.load(f)
    recommender = CareerRecommender()
    return model, options, recommender


model, options, recommender = load_artifacts()
skill_areas = options["skill_areas"]

st.title("💼 CareerLens")
st.caption("Salary prediction & career-path recommendation — trained on 35,604 "
           "real job postings (LinkedIn 2023–24).")

with st.form("profile"):
    st.subheader("Your profile")
    col1, col2 = st.columns(2)
    with col1:
        title = st.text_input("Job title", value="Data Analyst",
                              help="Type any job title.")
        experience = st.selectbox("Experience level", options["experience_levels"],
                                  index=min(1, len(options["experience_levels"]) - 1))
        work_type = st.selectbox("Work type", options["work_types"])
    with col2:
        region = st.selectbox("Region / state", options["regions"])
        remote = st.checkbox("Remote allowed", value=False)
    skills = st.multiselect("Your skill areas", skill_areas,
                            default=[s for s in ["Information Technology", "Analyst"]
                                     if s in skill_areas])
    submitted = st.form_submit_button("Predict salary & get recommendations")

if submitted:
    # Build a single-row frame matching the training feature schema.
    row = {
        "title": title.strip() or "Unknown",
        "region": region,
        "experience_level": experience,
        "work_type": work_type,
        "pay_period": "YEARLY",
        "n_skills": len(skills),
        "remote_allowed": int(remote),
    }
    for area in skill_areas:
        row[f"skill_{area}"] = 1 if area in skills else 0
    X = pd.DataFrame([row])

    salary = float(np.expm1(model.predict(X))[0])
    low, high = max(0, salary - TYPICAL_ERROR), salary + TYPICAL_ERROR

    st.subheader("📈 Predicted annual salary")
    st.metric("Estimate", f"${salary:,.0f}")
    st.caption(f"Likely range: **${low:,.0f} – ${high:,.0f}** "
               f"(±${TYPICAL_ERROR:,.0f}, the model's typical error).")

    st.divider()
    st.subheader("🚀 Skill areas to grow into")
    skill_recs = recommender.recommend_skills(skills, top_n=5)
    if skill_recs.empty:
        st.write("You already cover the highest-paying skill areas — nice!")
    else:
        show = skill_recs.rename(columns={
            "skill": "Skill area", "median_salary": "Median salary ($)",
            "uplift_vs_median": "Above overall median ($)", "count": "Postings"})
        show["Median salary ($)"] = show["Median salary ($)"].map("{:,.0f}".format)
        show["Above overall median ($)"] = show["Above overall median ($)"].map("+{:,.0f}".format)
        st.table(show.set_index("Skill area"))

    st.divider()
    st.subheader("🧭 Possible next-step roles")
    career_recs = recommender.recommend_careers(skills, current_salary=salary, top_n=5)
    if career_recs.empty:
        st.write("No higher-paying adjacent roles found for this profile.")
    else:
        cr = career_recs.copy()
        cr["skill_match"] = (cr["skill_match"] * 100).map("{:.0f}%".format)
        cr["median_salary"] = cr["median_salary"].map("${:,.0f}".format)
        cr = cr.rename(columns={
            "title": "Role", "median_salary": "Median salary",
            "skill_match": "Skill overlap", "shared_skills": "Shared skills",
            "count": "Postings"})
        st.table(cr.set_index("Role"))

    st.caption("Recommendations are data-driven medians from the job-postings "
               "dataset, not financial advice.")
