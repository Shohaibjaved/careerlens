"""
CareerLens — Full Pipeline Runner
Runs all tasks in order. Run this once to generate everything.

    python run_pipeline.py
"""
import subprocess, sys

python = sys.executable
steps = [
    ("Task 2 – Data Preparation",       "src/data_prep.py"),
    ("Task 4 – Feature Engineering",     "src/task4_feature_engineering.py"),
    ("Task 5 – Train All Models",        "src/task5_train_all_models.py"),
    ("Task 6 – Evaluate Models",         "src/task6_evaluate.py"),
    ("Task 7 – Comparative Analysis",    "src/task7_comparative_analysis.py"),
    ("Task 8 – Data Investigation",      "src/task8_data_investigation.py"),
    ("Task 9 – Final Recommendation",    "src/task9_recommendation.py"),
]

for label, script in steps:
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    result = subprocess.run([python, script], check=False)
    if result.returncode != 0:
        print(f"\n[ERROR] {label} failed. Fix the error above and re-run.")
        sys.exit(1)

print("\n" + "="*60)
print("  ALL TASKS COMPLETE")
print("  Outputs:")
print("    models/         — trained models + metrics")
print("    reports/        — text reports for tasks 7, 8, 9")
print("    reports/figures — all charts")
print("="*60)
print("\nTo launch the app:")
print("  streamlit run app/streamlit_app.py")
