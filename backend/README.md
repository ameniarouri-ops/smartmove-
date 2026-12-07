# SmartMove FastAPI backend

This API connects the SmartMove React frontend to the existing Python machine-learning project. It loads the saved `models/best_model.joblib` pipeline and reuses the project's `src.config` and `src.data_loader` modules. It does not retrain the model.

## Repository layout

The backend lives in this repository and runs from its root:

```text
smartmove-/
  backend/
    __init__.py
    main.py
  src/
    config.py
    data_loader.py
  models/
    best_model.joblib
  data/
    UCI HAR Dataset/
      activity_labels.txt
      features.txt
      train/
        X_train.txt
        y_train.txt
        subject_train.txt
      test/
        X_test.txt
        y_test.txt
        subject_test.txt
```

## Dataset setup

The extracted `data/UCI HAR Dataset/` directory is excluded by `.gitignore` and is not committed to this Git repository. Provision the official UCI HAR dataset locally and extract it so that `features.txt`, `activity_labels.txt`, and the `train/` and `test/` files are inside `data/UCI HAR Dataset/`.

The API can start before the dataset is provisioned. `GET /api/health` reports `dataset_ready: false`, and dataset-dependent endpoints return HTTP 503 with a useful setup message until the files are available.

The selected Joblib model is tracked in this repository. Use a compatible Python and scikit-learn environment.

## Start the API on Windows

From the SmartMove repository root, with the project virtual environment activated:

```powershell
python -m pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000
```

Open http://localhost:8000/docs to inspect the API. In the React frontend, set the Backend URL to `http://localhost:8000`.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | API, model-file and dataset readiness |
| GET | `/api/system` | Loaded model, dataset and activity-class information |
| GET | `/api/features` | The 561 expected feature names, in order |
| GET | `/api/observations?offset&limit` | Pre-recorded training observations |
| GET | `/api/observations/{index}` | One observation and feature preview |
| POST | `/api/validate` | Validate an uploaded CSV |
| POST | `/api/classify` | Classify a sample or uploaded CSV |
| POST | `/api/export` | Export prediction rows as CSV |

The current saved model is `svm_linear` (LinearSVC / Linear SVM). LinearSVC does not implement `predict_proba`, so confidence is unavailable and returned as `null`. The frontend must not display a fabricated confidence percentage.

## Frontend configuration

For local development, the frontend API URL is `http://localhost:8000`.

For production, set `VITE_SMARTMOVE_API_URL` to the deployed backend's HTTPS URL and set `SMARTMOVE_CORS_ORIGINS` on the backend to the allowed frontend origin(s), comma-separated. Do not use localhost as the backend URL for a remotely hosted frontend.
