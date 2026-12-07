# SmartMove: Human Activity Recognition

This individual project classifies the six activities in the UCI Human Activity
Recognition Using Smartphones dataset. It uses the official training and test
files and keeps participants together during grouped cross-validation.

## Dataset

The extracted UCI HAR dataset is not committed to this repository because
`data/UCI HAR Dataset/` is excluded by `.gitignore`. Provision the official
dataset separately and extract it under that path before running training,
the Streamlit interface, or the FastAPI backend.

Keep the following folder structure:

```text
data/
└── UCI HAR Dataset/
    ├── activity_labels.txt
    ├── features.txt
    ├── train/
    │   ├── X_train.txt
    │   ├── y_train.txt
    │   └── subject_train.txt
    └── test/
        ├── X_test.txt
        ├── y_test.txt
        └── subject_test.txt
```

The loader uses the 561 engineered features in `X_train.txt` and `X_test.txt`.
The loader uses the 561 engineered features in `X_train.txt` and
`X_test.txt`. It does not automatically download the dataset.

## Setup

From the project root, create and activate a virtual environment, then install
the listed packages:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Windows, if script activation is restricted, use the interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the analysis

Run the end-to-end training and evaluation from the project root:

```powershell
python -m src.train
```

The run performs five-fold `GroupKFold` tuning on the official training split,
fits the selected settings on all training rows, studies feature selection,
measures permutation importance on an internal training fold, and only then
loads and evaluates the official test split. The test metrics, confusion
matrices, importance, feature-selection results, and example mistakes are
written under `results/` and `reports/figures/`; fitted pipelines are saved
under `models/`.

Open the complete notebook in VS Code:

```powershell
code .\notebooks\02_complete_analysis.ipynb
```

Select the project Python kernel and choose **Run All** for the commented
exploration and results. The original
[01_exploration.ipynb](01_exploration.ipynb) contains the initial exploratory
analysis.

## Run the Streamlit app

Train the models first, then run:

```powershell
python -m streamlit run app/streamlit_app.py
```

The app loads the saved best pipeline, predicts a built-in observation from
the training data, or accepts a CSV whose 561 feature names and order match
`features.txt`. Uploaded values must be numeric and contain no missing values.


## Run the SmartMove web API

The React web interface is maintained in a separate Lovable-connected
repository. This Python repository contains its FastAPI backend in
`backend/`. The backend reuses the existing trained model and data loader; it
does not retrain the model.

Install the dependencies from the project root (the root requirements now
include FastAPI, Uvicorn, and multipart upload support):

```powershell
python -m pip install -r requirements.txt
```

Start the API from the project root:

```powershell
uvicorn backend.main:app --reload --port 8000
```

Open http://localhost:8000/docs to inspect the API. The health endpoint is
available at `/api/health`; it reports whether the saved model and required
dataset files are present. The API process can start before the dataset is
provisioned, but dataset-dependent endpoints return HTTP 503 until the
required UCI HAR files are available.

For the React frontend, configure `VITE_SMARTMOVE_API_URL` to
`http://localhost:8000` during local development. For deployment, use the
backend's HTTPS URL and set `SMARTMOVE_CORS_ORIGINS` on the backend to the
allowed frontend origin(s), separated by commas. See
[backend/README.md](backend/README.md) for details.

## Models and methodology

The candidates are K-nearest neighbors, logistic regression, random forest,
linear SVM, and RBF SVM. Each is a scikit-learn pipeline with scaling inside
the pipeline. Small grid searches use macro F1 and `GroupKFold` with subject
IDs. The random seed is 42 for stochastic estimators and permutation
importance. The searched values are KNN neighbors 5/11 and uniform/distance
weights; logistic-regression `C` 0.1/1/10; random-forest depth unlimited/20
with 50 trees; linear-SVM `C` 0.1/1; and RBF-SVM `C` 1/10 with `gamma="scale"`.
The linear SVM uses `LinearSVC` with tolerance 0.01 to keep grouped
cross-validation practical on a laptop. Feature selection (`SelectKBest`) is
inside its grouped-CV pipeline, so feature ranking is learned from each fold's
training subjects only. The feature-count comparison uses the model with the
highest grouped-CV macro F1; its scores are descriptive because that model was
selected using the same training cross-validation.

`training_time_s` in the test results is the measured final fit on the complete
official training split. `inference_time_s` is the elapsed time for one
`predict` call over the official test rows. Feature-selection training time is
the sum of the five fold fits; inference time is the mean per-sample prediction
time across held-out folds.

