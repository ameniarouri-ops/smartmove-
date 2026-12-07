from pathlib import Path
import json
import zipfile
import pandas as pd

ROOT = Path(__file__).resolve().parent
ZIP_PATH = ROOT / "SmartMove_Submission.zip"

print("=" * 65)
print("SMARTMOVE - FINAL PREFLIGHT")
print("=" * 65)

# 1. Verify Python source syntax without generating cache files.
print("\n[1] PYTHON SOURCE FILES")
source_files = sorted((ROOT / "src").glob("*.py"))
source_files += sorted((ROOT / "app").glob("*.py"))

for path in source_files:
    try:
        compile(path.read_text(encoding="utf-8-sig"), str(path), "exec")
        print("[PASS]", path.relative_to(ROOT))
    except Exception as error:
        print("[FAIL]", path.relative_to(ROOT), error)

# 2. Verify the canonical notebook.
print("\n[2] CANONICAL NOTEBOOK")
notebook_path = ROOT / "notebooks" / "02_complete_analysis.ipynb"

try:
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    cells = nb["cells"]
    code = [c for c in cells if c["cell_type"] == "code"]
    executed = sum(c.get("execution_count") is not None for c in code)
    errors = [
        output
        for cell in code
        for output in cell.get("outputs", [])
        if output.get("output_type") == "error"
    ]
    print("Cells:", len(cells))
    print("Code cells:", len(code))
    print("Executed:", executed)
    print("Execution errors:", len(errors))
    print("[PASS]" if code and executed == len(code) and not errors else "[FAIL]")
except Exception as error:
    print("[FAIL] Notebook:", error)

# 3. Verify existing experiment results.
print("\n[3] EXPERIMENT RESULTS")
metrics_path = ROOT / "results" / "test_metrics.csv"

if metrics_path.is_file():
    metrics = pd.read_csv(metrics_path)
    print(metrics.to_string(index=False))
    expected = {
        "model", "accuracy", "precision_macro",
        "recall_macro", "f1_macro",
        "training_time_s", "inference_time_s"
    }
    missing = expected - set(metrics.columns)
    print("Missing columns:", sorted(missing))
    print("[PASS]" if not missing and len(metrics) == 5 else "[FAIL]")
else:
    print("[FAIL] test_metrics.csv is missing")

# 4. Verify the submission archive.
print("\n[4] SUBMISSION ZIP")

if not ZIP_PATH.is_file():
    print("[FAIL] ZIP file missing")
else:
    with zipfile.ZipFile(ZIP_PATH) as archive:
        names = archive.namelist()
        name_set = set(names)
        bad = archive.testzip()

        print("Archive integrity:", bad or "PASS")
        print("Total files:", len(names))

        required = [
            "README.md",
            "requirements.txt",
            "app/streamlit_app.py",
            "src/train.py",
            "src/evaluate.py",
            "src/models.py",
            "notebooks/02_complete_analysis.ipynb",
            "models/best_model.joblib",
            "models/best_model.json",
            "results/cv_search.csv",
            "results/test_metrics.csv",
            "results/feature_selection.csv",
            "results/permutation_importance.csv",
            "results/knn_scaling_comparison.csv",
            "results/confusion_knn.csv",
            "results/confusion_logistic_regression.csv",
            "results/confusion_random_forest.csv",
            "results/confusion_svm_linear.csv",
            "results/confusion_svm_rbf.csv",
            "data/UCI HAR Dataset/activity_labels.txt",
            "data/UCI HAR Dataset/features.txt",
            "data/UCI HAR Dataset/train/X_train.txt",
            "data/UCI HAR Dataset/train/y_train.txt",
            "data/UCI HAR Dataset/train/subject_train.txt",
            "data/UCI HAR Dataset/test/X_test.txt",
            "data/UCI HAR Dataset/test/y_test.txt",
            "data/UCI HAR Dataset/test/subject_test.txt",
        ]

        for name in required:
            print("[PASS]" if name in name_set else "[FAIL]", name)

        canonical_in_zip = (
            archive.read("notebooks/02_complete_analysis.ipynb")
            if "notebooks/02_complete_analysis.ipynb" in name_set
            else None
        )

        if canonical_in_zip is not None:
            matches = canonical_in_zip == notebook_path.read_bytes()
            print("Notebook matches local version:", matches)

        unwanted = [
            name for name in names
            if ".DS_Store" in name
            or name.endswith("project_structure.tx")
            or name.endswith("02_complete_analysis_executed.ipynb")
            or "backup_before_notebook_run_" in name
            or name.startswith((".venv/", "node_modules/"))
            or name.endswith("verify_notebook.py")
            or name.endswith("final_preflight.py")
        ]
        print("Unwanted archive entries:", unwanted or "None")

        report_files = [
            name for name in names
            if name.lower().endswith((".pdf", ".docx"))
        ]
        print("Report documents:", report_files or "Not created yet")

print("\n" + "=" * 65)
print("PREFLIGHT COMPLETE - REVIEW ALL FAILURES AND WARNINGS")
