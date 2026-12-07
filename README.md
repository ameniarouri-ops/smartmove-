# SmartMove: Human Activity Recognition

An individual Machine Learning project that classifies the six activities in the UCI Human Activity Recognition Using Smartphones (UCI HAR) dataset.

## Project scope

The course-required application is the **Streamlit application** in `app/streamlit_app.py`. The FastAPI API and the separate React interface are optional web extensions; they do not replace the required Streamlit deliverable.

## Dataset

The extracted UCI HAR dataset is not committed to this repository. Download the official dataset and extract it under `data/UCI HAR Dataset/` before running training or either application.

Expected structure:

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

The project uses the 561 engineered features supplied by UCI HAR. It does not automatically download the dataset or process raw smartphone sensor streams.

## Core environment

From the repository root, create and activate a virtual environment, then install the academic-project dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use the environment's interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the experiments

Run the training and evaluation workflow from the repository root:

```powershell
python -m src.train
```

The workflow performs subject-grouped cross-validation on the official training split, fits the selected configurations on the complete training split, runs the feature-selection and permutation-importance studies, and then evaluates the fixed candidates on the official test split. Results are written under `results/`, figures under `reports/figures/`, and the selected pipeline under `models/`.

The official test split must remain outside model and hyperparameter selection. Re-running the workflow reproduces the final evaluation; it must not be used to choose new configurations by looking at test scores.

## Notebooks

- `01_exploration.ipynb`: initial exploratory analysis.
- `notebooks/02_complete_analysis.ipynb`: consolidated analysis, grouped model selection, interpretation, final evaluation, and the KNN scaling study.

Open the complete notebook from the repository root:

```powershell
code .\notebooks\02_complete_analysis.ipynb
```

Select the project's Python kernel and run the notebook after provisioning the dataset.

## Run the required Streamlit application

Train the models first, then launch:

```powershell
python -m streamlit run app/streamlit_app.py
```

The application loads `models/best_model.joblib`, provides pre-recorded observations, and accepts CSV files whose 561 feature names and order match `features.txt`. Uploaded values must be numeric and contain no missing values.

## Optional web API extension

The FastAPI API in `backend/` supports the separate React interface. It is an additional extension, not a requirement of the course specification.

Install its dependencies separately:

```powershell
python -m pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8000
```

Open `http://localhost:8000/docs` to inspect the API. The React frontend is maintained in its own repository. For local development, configure its API URL to `http://localhost:8000`; for deployment, use the backend's HTTPS URL and configure `SMARTMOVE_CORS_ORIGINS`.

## Models and methodology

The comparison contains KNN, logistic regression, random forest, linear SVM, and RBF SVM. Hyperparameter search uses macro F1 and five-fold `GroupKFold` with subject IDs. The random seed is 42 for stochastic estimators and permutation importance. Scaling is included inside the model pipelines so each fold learns its transformation only from that fold's training subjects.

The recorded search spaces are:

- KNN: `n_neighbors = [5, 11]`, `weights = ["uniform", "distance"]`.
- Logistic regression: `C = [0.1, 1, 10]`.
- Random forest: `n_estimators = [50]`, `max_depth = [None, 20]`.
- Linear SVM: `C = [0.1, 1]`.
- RBF SVM: `C = [1, 10]`, `gamma = ["scale"]`.

The separate KNN scaling experiment found a grouped-CV macro F1 of 0.8902 without additional standardization and 0.8712 with standardization. The main comparison and its official test result currently use the standardized KNN pipeline; these two experiments must not be presented as the same configuration.

Feature selection (`SelectKBest`) is fitted inside each grouped-CV fold. The feature-count comparison uses the model selected by training cross-validation, so its scores are descriptive rather than an independent estimate of generalization.

`training_time_s` is the measured final fit on the complete official training split. `inference_time_s` is the elapsed time for one `predict` call over all official test rows. Feature-selection training time is the sum of the five fold fits; inference time is the mean per-sample prediction time across held-out folds.
