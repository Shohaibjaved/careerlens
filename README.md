# CareerLens — Salary Prediction & Career-Path Recommendation

A machine-learning system that **predicts annual salary** from a job profile and
**recommends higher-value skills and next-step career roles**, trained on real
LinkedIn job-postings data.

---

## 1. Problem

Students and professionals often don't know what salary their skills and
experience command, or which skills to learn next for career growth. CareerLens
uses ML to predict salary and recommend data-driven career moves.

## 2. Dataset

**[LinkedIn Job Postings 2023–24](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings)** (Kaggle) — a large, real-world dataset.

| Metric | Value |
|---|---|
| Total job postings | **123,849** |
| Postings with a usable salary (training set) | **35,604** |
| Distinct job titles | 24,210 |
| Skill areas | 36 (e.g. Engineering, Sales, IT, Product Management) |
| Total size on disk | ~556 MB |

Salaries arrive as hourly / weekly / monthly / yearly ranges and are **normalized
to annual USD** in preprocessing. Salary is right-skewed, so models are trained on
`log(1 + salary)` and metrics are reported back in dollars.

> The dataset spans **all industries** (Sales, Healthcare, Engineering, Finance…),
> so this is a general job-market predictor, not data-science-specific.

### Getting the data
The **processed** dataset (`data/processed/`) is included in this repo, so the app and
recommender run out-of-the-box without any download.

The **raw** Kaggle CSVs (~556 MB) are *not* committed. They are only needed if you want
to re-run the full data-preparation pipeline from scratch. Download them with the
Kaggle CLI:
```bash
pip install kaggle                       # needs ~/.kaggle/kaggle.json (API token)
kaggle datasets download -d arshkon/linkedin-job-postings -p data/raw --unzip
```

## 3. Project structure

```
datascience/
├── data/
│   ├── raw/              # Kaggle CSVs (not committed — download separately)
│   └── processed/        # careerlens_clean.csv + careerlens_engineered.csv (included)
├── notebooks/
│   └── 01_eda.ipynb              # exploratory data analysis + charts
├── src/
│   ├── data_prep.py              # clean, normalize salary, join skills -> processed CSV
│   ├── task4_feature_engineering.py
│   ├── task5_train_all_models.py # train + compare 4 models
│   ├── task6_evaluate.py         # metric table + figures
│   ├── task7_comparative_analysis.py
│   ├── task8_data_investigation.py
│   ├── task9_recommendation.py
│   └── recommend.py              # skill & career-path recommender
├── models/                       # metrics_all.csv, feature_options.json
├── reports/
│   ├── CareerLens_Technical_Report.docx
│   └── figures/                  # generated charts
├── app/
│   └── streamlit_app.py          # interactive web app
├── run_pipeline.py               # runs all tasks in order
├── requirements.txt
└── README.md
```

## 4. Setup & run

A Python **3.10** virtual environment is used (the gradient-boosting libraries have
stable wheels there).

```bash
# 1. create & activate venv (Windows PowerShell)
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. install dependencies
pip install -r requirements.txt

# 3. (optional) re-run the full pipeline — only needed if you downloaded the raw data
python run_pipeline.py      # data prep -> feature engineering -> train -> evaluate

# 4. launch the app (works with the included processed data)
streamlit run app/streamlit_app.py
```

## 5. Models & results

Four regressors compared on a held-out 20% test set (metrics in annual USD):

| Model | MAE | RMSE | R² |
|---|---|---|---|
| **XGBoost** ⭐ best | **$24,443** | **$40,949** | **0.529** |
| Random Forest | $24,941 | $41,960 | 0.505 |
| LightGBM | $24,607 | $42,108 | 0.502 |
| Linear Regression | $27,457 | $44,230 | 0.450 |

**Feature engineering:** target encoding for high-cardinality `title` & `region`;
one-hot for `experience_level`, `work_type`, `pay_period`; 36 binary skill-area
flags; `n_skills` and `remote_allowed` as numeric.

## 6. Recommender

Fully explainable (no black box):
- **Skill recommendations** — skill areas linked to a higher median salary that the
  user doesn't already have, with the dollar uplift vs. the overall median.
- **Career-path recommendations** — job titles whose typical skill set overlaps the
  user's, but with higher median pay (a realistic next step), ranked by skill
  overlap then salary.

## 7. Limitations & future work
- Salary is only listed on ~29% of postings; we train on those 35,604 rows.
- The dataset has no **education** field, and skills are broad job-function
  categories (not granular tools like "Python"/"SQL"), so the recommender suggests
  skill *areas*. A future version could mine the free-text `description`/`skills_desc`
  fields for fine-grained skills.
- R² ≈ 0.53 reflects how much salary variance these features explain; richer
  features (company, industry, seniority signals from text) would push it higher.

## 8. Tech stack
Python 3.10 · pandas · scikit-learn · XGBoost · LightGBM · matplotlib/seaborn ·
Streamlit · joblib.
