# SmartMove FastAPI backend

This optional API connects the separate SmartMove React frontend to the Python Machine Learning project. It loads the saved `models/best_model.joblib` pipeline and reuses the project's `src.config` and `src.data_loader` modules. It does not retrain the model.

The FastAPI backend is an extension; the course-required application remains the Streamlit app in `app/streamlit_app.py`.

## Dataset setup

The extracted `data/UCI HAR Dataset/` directory is excluded from Git. Download the official UCI HAR dataset and extract it so that `features.txt`, `activity_labels.txt`, and the `train/` and `test/` files are inside `data/UCI HAR Dataset/`.

The API can start before the dataset is provisioned. `GET /api/health` reports `dataset_ready: false`, and dataset-dependent endpoints return HTTP 503 with a setup message until the files are available.

## Start the API on Windows

From the SmartMove repository root, install the API dependencies and start the server:

```powershell
python -m pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8000
```

Open `http://localhost:8000/docs` to inspect the API. The React frontend should use `http://localhost:8000` during local development.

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

The saved model is currently `svm_linear` (LinearSVC / Linear SVM). LinearSVC does not implement `predict_proba`, so confidence is unavailable; the API returns `null` rather than inventing a confidence percentage.

## Frontend configuration

For local development, the frontend API URL is `http://localhost:8000`.

For production, set `VITE_SMARTMOVE_API_URL` to the deployed backend's HTTPS URL and set `SMARTMOVE_CORS_ORIGINS` on the backend to the allowed frontend origin(s), comma-separated. Do not use localhost as the backend URL for a remotely hosted frontend.
