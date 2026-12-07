"""SmartMove FastAPI inference API.

Run from the SmartMove repository root:
    uvicorn backend.main:app --reload --port 8000

The API reuses the repository's existing src modules, saved model, and UCI HAR
dataset. It never trains or fabricates predictions.
"""
from __future__ import annotations

import io
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import ACTIVITY_LABELS, DATA_DIR, MODELS_DIR  # noqa: E402
from src.data_loader import load_feature_names  # noqa: E402

MODEL_PATH = MODELS_DIR / "best_model.joblib"

app = FastAPI(
    title="SmartMove API",
    description="Inference API for SmartMove human activity recognition.",
    version="1.0.0",
)

origins = [
    origin.strip()
    for origin in os.getenv("SMARTMOVE_CORS_ORIGINS", "*").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------ loading
@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"Trained model is missing. Expected it at {MODEL_PATH}.",
        )
    try:
        return joblib.load(MODEL_PATH)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Could not load the trained model: {exc}",
        ) from exc


@lru_cache(maxsize=1)
def get_feature_names() -> list[str]:
    """Load dataset metadata on demand so the API can start before data setup."""
    feature_file = DATA_DIR / "features.txt"
    if not feature_file.is_file():
        raise HTTPException(
            status_code=503,
            detail=(
                "The UCI HAR dataset is not provisioned. "
                f"Expected feature definitions at {feature_file}."
            ),
        )
    try:
        return load_feature_names()
    except (OSError, pd.errors.ParserError) as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Could not load UCI HAR feature definitions: {exc}",
        ) from exc


@lru_cache(maxsize=1)
def load_examples() -> tuple[pd.DataFrame, pd.Series]:
    feature_names = get_feature_names()
    feature_file = DATA_DIR / "train" / "X_train.txt"
    label_file = DATA_DIR / "train" / "y_train.txt"
    missing = [str(path) for path in (feature_file, label_file) if not path.is_file()]
    if missing:
        raise HTTPException(
            status_code=503,
            detail=f"UCI HAR training files are missing: {', '.join(missing)}",
        )

    features = pd.read_csv(
        feature_file, sep=r"\s+", header=None, names=feature_names
    )
    labels = pd.read_csv(label_file, header=None).iloc[:, 0]
    if len(features) != len(labels):
        raise HTTPException(
            status_code=503,
            detail="UCI HAR training features and labels have different row counts.",
        )
    return features, labels


def label_name(value) -> str:
    return ACTIVITY_LABELS[int(value)].replace("_", " ")


def model_display_name(estimator) -> str:
    """Return a readable name for the estimator actually loaded from disk."""
    estimator_type = type(estimator).__name__
    if estimator_type == "LinearSVC":
        return "Linear SVM"
    if estimator_type == "SVC":
        kernel = str(getattr(estimator, "kernel", "rbf")).upper()
        return f"{kernel} SVM"

    names = {
        "KNeighborsClassifier": "K-Nearest Neighbors",
        "LogisticRegression": "Logistic Regression",
        "RandomForestClassifier": "Random Forest",
    }
    return names.get(estimator_type, estimator_type)


def dataset_ready() -> bool:
    required_files = (
        DATA_DIR / "features.txt",
        DATA_DIR / "train" / "X_train.txt",
        DATA_DIR / "train" / "y_train.txt",
    )
    return all(path.is_file() for path in required_files)


# ------------------------------------------------------------- validation
class ValidationError(Exception):
    def __init__(self, errors: list[str]):
        self.errors = errors


def parse_csv(raw: bytes) -> pd.DataFrame:
    if not raw or not raw.strip():
        raise ValidationError(["The file is empty."])

    try:
        dataframe = pd.read_csv(io.BytesIO(raw))
    except pd.errors.EmptyDataError:
        raise ValidationError(["The file is empty."])
    except Exception as exc:
        raise ValidationError([f"Could not read CSV: {exc}"]) from exc

    if dataframe.empty:
        raise ValidationError(["The file has a header but no observation rows."])
    return validate_observation(dataframe)


def validate_observation(dataframe: pd.DataFrame) -> pd.DataFrame:
    feature_names = get_feature_names()
    errors: list[str] = []
    columns = [str(column) for column in dataframe.columns]

    if len(columns) != len(feature_names):
        errors.append(
            f"Expected {len(feature_names)} feature columns; found {len(columns)}."
        )
    else:
        missing = [name for name in feature_names if name not in columns]
        unexpected = [column for column in columns if column not in feature_names]

        if missing:
            errors.append(
                f"Missing features ({len(missing)}): {', '.join(missing[:5])}"
                + ("…" if len(missing) > 5 else "")
            )
        if unexpected:
            errors.append(
                f"Unknown columns ({len(unexpected)}): {', '.join(unexpected[:5])}"
                + ("…" if len(unexpected) > 5 else "")
            )
        if not missing and not unexpected and columns != feature_names:
            index = next(
                i for i, (actual, expected) in enumerate(zip(columns, feature_names))
                if actual != expected
            )
            errors.append(
                f"Column order mismatch at position {index + 1}: "
                f"expected {feature_names[index]!r}, not {columns[index]!r}."
            )

    if errors:
        raise ValidationError(errors)

    numeric = dataframe.apply(pd.to_numeric, errors="coerce")
    non_numeric = numeric.isna() & dataframe.notna()
    if non_numeric.any().any():
        bad_columns = [
            column for column in dataframe.columns if non_numeric[column].any()
        ]
        errors.append(
            f"Non-numeric values in {len(bad_columns)} column(s): "
            f"{', '.join(map(str, bad_columns[:5]))}"
        )
    if dataframe.isna().any().any():
        bad_columns = [
            column for column in dataframe.columns if dataframe[column].isna().any()
        ]
        errors.append(
            f"Missing values in {len(bad_columns)} column(s): "
            f"{', '.join(map(str, bad_columns[:5]))}"
        )
    if errors:
        raise ValidationError(errors)

    return numeric[feature_names].astype(float)


# ------------------------------------------------------------- prediction
def run_model(dataframe: pd.DataFrame) -> tuple[list[str], Optional[list[float]]]:
    model = load_model()
    predictions = model.predict(dataframe)
    confidence: Optional[list[float]] = None

    # Only return confidence when the estimator genuinely exposes probabilities.
    if hasattr(model, "predict_proba"):
        try:
            probabilities = model.predict_proba(dataframe)
            confidence = [float(value) for value in np.max(probabilities, axis=1)]
        except Exception:
            confidence = None

    return [label_name(prediction) for prediction in predictions], confidence


# ---------------------------------------------------------------- routes
@app.get("/api/health")
def health():
    return {
        "status": "online",
        "model_ready": MODEL_PATH.is_file(),
        "dataset_ready": dataset_ready(),
    }


@app.get("/api/system")
def system():
    feature_names = get_feature_names()
    model = load_model()
    estimator = model.steps[-1][1] if hasattr(model, "steps") else model

    return {
        "name": "SmartMove",
        "model": model_display_name(estimator),
        "dataset": "UCI HAR",
        "feature_count": len(feature_names),
        "classes": [label_name(key) for key in sorted(ACTIVITY_LABELS)],
        "class_count": len(ACTIVITY_LABELS),
        "has_confidence": hasattr(model, "predict_proba"),
        "model_file": MODEL_PATH.name,
    }


@app.get("/api/features")
def features():
    return {"features": get_feature_names()}


@app.get("/api/observations")
def observations(offset: int = 0, limit: int = 200):
    dataframe, labels = load_examples()
    offset = max(0, offset)
    limit = max(1, min(limit, 1000))
    end = min(offset + limit, len(dataframe))
    items = [
        {
            "index": int(index),
            "id": f"SAMPLE-{index + 1:04d}",
            "true_activity": label_name(labels.iloc[index]),
        }
        for index in range(offset, end)
    ]
    return {"total": len(dataframe), "offset": offset, "items": items}


@app.get("/api/observations/{index}")
def observation(index: int):
    dataframe, labels = load_examples()
    if index < 0 or index >= len(dataframe):
        raise HTTPException(404, "Observation not found")

    row = dataframe.iloc[index]
    feature_names = get_feature_names()
    return {
        "index": index,
        "id": f"SAMPLE-{index + 1:04d}",
        "true_activity": label_name(labels.iloc[index]),
        "preview": {name: float(row[name]) for name in feature_names[:8]},
    }


@app.post("/api/validate")
async def validate(file: UploadFile = File(...)):
    try:
        dataframe = parse_csv(await file.read())
    except ValidationError as exc:
        return {"valid": False, "rows": 0, "errors": exc.errors}

    return {"valid": True, "rows": len(dataframe), "errors": []}


@app.post("/api/classify")
async def classify(
    sample_index: Optional[int] = Form(None),
    file: Optional[UploadFile] = File(None),
):
    if file is not None:
        try:
            dataframe = parse_csv(await file.read())
        except ValidationError as exc:
            raise HTTPException(422, {"errors": exc.errors}) from exc

        identifiers = [f"OBS-{index + 1:04d}" for index in range(len(dataframe))]
        true_activities = [None] * len(dataframe)
    elif sample_index is not None:
        examples, labels = load_examples()
        if sample_index < 0 or sample_index >= len(examples):
            raise HTTPException(404, "Observation not found")

        dataframe = examples.iloc[[sample_index]]
        identifiers = [f"SAMPLE-{sample_index + 1:04d}"]
        true_activities = [label_name(labels.iloc[sample_index])]
    else:
        raise HTTPException(400, "Provide sample_index or a CSV file.")

    predictions, confidence = run_model(dataframe)
    results = [
        {
            "observation": identifiers[index],
            "predicted_activity": predictions[index],
            "confidence": confidence[index] if confidence is not None else None,
            "true_activity": true_activities[index],
        }
        for index in range(len(predictions))
    ]
    return {"status": "COMPLETE", "count": len(results), "results": results}


class ExportRow(BaseModel):
    observation: str
    predicted_activity: str
    confidence: Optional[float] = None


@app.post("/api/export")
def export(rows: list[ExportRow]):
    dataframe = pd.DataFrame([row.model_dump() for row in rows])
    if dataframe.empty:
        raise HTTPException(400, "There are no prediction rows to export.")
    if dataframe["confidence"].isna().all():
        dataframe = dataframe.drop(columns=["confidence"])

    buffer = io.StringIO()
    dataframe.to_csv(buffer, index=False)
    return StreamingResponse(
        iter([buffer.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=smartmove_predictions.csv"
        },
    )
