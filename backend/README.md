# SmartMove API — frontend reference copy

The canonical, runnable FastAPI backend is maintained in the Python/ML
repository:

https://github.com/ameniarouri-ops/smartmove-/tree/main/backend

Run and maintain the API from the root of that repository, alongside its
`src/`, `models/`, and locally provisioned `data/UCI HAR Dataset/`
directories.

From the Python repository root in Windows PowerShell:

```powershell
python -m pip install -r requirements.txt
uvicorn backend.main:app --reload --port 8000
```

The extracted UCI HAR dataset is excluded from Git and must be provisioned
locally. The API can start without it, but dataset-dependent endpoints return
HTTP 503 until the required feature definitions and training files are present.

This folder is a synchronized reference copy for the frontend repository. The
Python/ML repository is the source of truth for the runnable backend.

See the canonical `backend/README.md` for endpoints, model behavior, CORS,
and deployment setup:
https://github.com/ameniarouri-ops/smartmove-/blob/main/backend/README.md
