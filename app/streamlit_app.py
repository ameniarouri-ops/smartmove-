"""SmartMove — Human Activity Recognition.

Deployment interface for the saved scikit-learn pipeline. Training stays in
``src/train.py``. This file only loads ``models/best_model.joblib`` and scores
observations that already use the 561 UCI HAR features.

Run from the repository root:

    .\\.venv\\Scripts\\python.exe -m streamlit run .\\app\\streamlit_app.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.config import ACTIVITY_LABELS, MODELS_DIR, RESULTS_DIR
from src.data_loader import load_feature_names, load_split

DISPLAY = {
    1: "Walking",
    2: "Walking upstairs",
    3: "Walking downstairs",
    4: "Sitting",
    5: "Standing",
    6: "Laying",
}
SHORT = {
    1: "Walking",
    2: "Upstairs",
    3: "Downstairs",
    4: "Sitting",
    5: "Standing",
    6: "Laying",
}
ORDER = [1, 2, 3, 4, 5, 6]
INDEX_HEADERS = {"", "unnamed: 0", "index", "row"}
FAMILIES = (
    ("Body acceleration", 0, 40),
    ("Gravity", 40, 80),
    ("Acceleration jerk", 80, 120),
    ("Gyroscope", 120, 160),
    ("Gyro jerk", 160, 200),
    ("Time magnitude", 200, 265),
    ("Frequency", 265, 555),
    ("Angles", 555, 561),
)

PAGE_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp {
  font-family: Outfit, "Segoe UI", sans-serif;
}
.stApp {
  background:
    radial-gradient(900px 420px at 8% 110%, rgba(140, 16, 36, 0.35), transparent 60%),
    #070308;
  color: #f7f1f3;
}
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { display: none; }
section[data-testid="stSidebar"] {
  background:
    linear-gradient(180deg, rgba(255, 49, 68, 0.08), transparent 28%),
    linear-gradient(180deg, #16060d 0%, #0d0508 100%);
  border-right: 1px solid rgba(255, 70, 86, 0.16);
}
section[data-testid="stSidebar"] * { color: #f4e8ec; }
div[data-testid="stVerticalBlockBorderWrapper"] {
  border-radius: 18px;
  border: 1px solid rgba(255, 96, 108, 0.18);
  background: linear-gradient(180deg, rgba(46, 16, 26, 0.78), rgba(18, 7, 12, 0.92));
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.04), 0 18px 40px rgba(0,0,0,0.28);
  padding: 4px 8px 8px;
}
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"] {
  border: 0;
  border-radius: 999px;
  background: linear-gradient(90deg, #ff5a36 0%, #ff2d55 100%);
  color: white;
  font-weight: 650;
  box-shadow: 0 10px 24px rgba(255, 48, 72, 0.32);
}
.stButton > button {
  border-radius: 999px;
}
div[data-testid="stFileUploader"] {
  border: 1px dashed rgba(255, 120, 132, 0.38);
  border-radius: 14px;
  background: rgba(8, 3, 6, 0.35);
}
.sm-brand { display: flex; gap: 12px; align-items: center; margin: 0 0 8px; }
.sm-brand svg { width: 42px; height: 42px; color: #ff3b4e; }
.sm-brand strong { display: block; font-size: 22px; letter-spacing: -0.04em; }
.sm-brand strong span { color: #ff4b5e; }
.sm-brand em { display: block; margin-top: 3px; color: #8d7380; font-style: normal; font-size: 12px; }
.sm-status { display: flex; justify-content: flex-end; align-items: center; gap: 8px; color: #d7c4cb; font-size: 13px; }
.sm-dot { width: 8px; height: 8px; border-radius: 99px; background: #3ddc84; box-shadow: 0 0 0 4px rgba(61,220,132,0.12); display: inline-block; }
.sm-hero { display: grid; grid-template-columns: minmax(0, 1.05fr) minmax(240px, 0.95fr); align-items: center; gap: 8px; }
.sm-hero h1 { margin: 0; font-size: 64px; line-height: 0.9; letter-spacing: -0.055em; font-weight: 800; }
.sm-hero h1 em { font-style: normal; color: #ff3b4e; }
.sm-hero .tag { margin: 12px 0 0; font-size: 26px; letter-spacing: -0.04em; }
.sm-hero .tag em { color: #ff4d60; }
.sm-hero p { max-width: 40rem; margin: 8px 0 0; color: #cbb6bd; font-size: 15px; line-height: 1.5; }
.sm-hero svg { width: 100%; height: 250px; }
.sm-kicker { display: flex; align-items: center; gap: 10px; margin: 0 0 4px; font-size: 16px; font-weight: 650; }
.sm-kicker i { width: 28px; height: 28px; display: grid; place-items: center; border-radius: 9px; background: rgba(255,59,78,0.16); color: #ff6b78; font-style: normal; }
.sm-kicker i.good { background: rgba(61,220,132,0.12); color: #3ddc84; }
.sm-note { color: #b9a3ab; font-size: 13.5px; line-height: 1.45; margin: 0 0 8px; }
.stage { margin-top: 8px; border-radius: 16px; border: 1px solid rgba(255,255,255,0.06); background: rgba(6,2,4,0.45); padding: 16px; }
.activity { display: flex; align-items: center; gap: 12px; }
.pill { display: inline-flex; align-items: center; min-height: 52px; padding: 0 22px; border-radius: 14px; background: #10080c; border: 1px solid rgba(255,90,104,0.28); font-size: 28px; font-weight: 750; letter-spacing: -0.03em; }
.meta { margin: 10px 0 0; color: #b9a3ab; font-size: 13px; }
.score { display: grid; grid-template-columns: 92px minmax(0,1fr) 58px; gap: 8px; align-items: center; margin-top: 7px; font-size: 12px; }
.score b { color: white; }
.score em { font-style: normal; color: #e7d5db; text-align: right; }
.track { height: 7px; border-radius: 99px; background: rgba(255,255,255,0.06); overflow: hidden; }
.track span { display: block; height: 100%; border-radius: inherit; background: linear-gradient(90deg, #ff5a36, #ff2d55); }
.score.win .track span { box-shadow: 0 0 12px rgba(255,60,80,0.7); }
.fine { margin: 10px 0 0; color: #8d7380; font-size: 12.5px; }
.trio { display: grid; grid-template-columns: 1.15fr 0.9fr 1fr; gap: 14px; margin-top: 14px; }
.card { border-radius: 18px; border: 1px solid rgba(255,96,108,0.16); background: linear-gradient(180deg, rgba(46,16,26,0.78), rgba(18,7,12,0.9)); padding: 16px; }
.card h3 { margin: 0 0 6px; font-size: 16px; }
.card .sub { margin: 0 0 8px; color: #b9a3ab; font-size: 12.5px; }
.metric { margin: 6px 0 0; font-size: 52px; line-height: 0.9; font-weight: 800; letter-spacing: -0.05em; background: linear-gradient(180deg, #ff8d9a, #ff2d4a); -webkit-background-clip: text; background-clip: text; color: transparent; }
.chip { display: inline-flex; margin-top: 10px; padding: 4px 8px; border-radius: 999px; background: rgba(61,220,132,0.1); color: #8cf0b8; font-size: 12.5px; font-weight: 650; }
.legend { list-style: none; margin: 0; padding: 0; }
.legend li { display: flex; justify-content: space-between; gap: 8px; color: #e6d5db; font-size: 12.5px; margin-top: 4px; }
.swatch { width: 8px; height: 8px; border-radius: 99px; display: inline-block; margin-right: 6px; }
.facts { margin: 8px 0 0; padding: 0; list-style: none; }
.facts li { margin: 0 0 8px; color: #f0e4e8; font-size: 13.5px; }
.facts li::before { content: "✓ "; color: #ff5d6e; }
@media (max-width: 900px) {
  .sm-hero, .trio { grid-template-columns: 1fr; }
  .sm-hero h1 { font-size: 44px; }
  .sm-hero svg { height: 180px; }
}
</style>
"""

MARK = """
<svg viewBox="0 0 48 48" aria-hidden="true">
  <circle cx="30" cy="8" r="4" fill="#ff3b4e"/>
  <path fill="#ff3b4e" d="M18.5 44 22 28l-4.2-3.2 3.4-8.2 6.2 2.2 2.6 6.4 4.6-2.2 3.8 6.2-3.6 1.4-1.2 13.4h-4.2l.8-10.6-4.4 2.2L22.2 44h-3.7Z"/>
</svg>
"""

RUNNER = """
<svg viewBox="0 0 760 440" aria-label="Humanoid sprinter">
  <defs>
    <linearGradient id="sm-streak" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#ff2a38" stop-opacity="0"/>
      <stop offset="45%" stop-color="#ff4a55" stop-opacity="0.9"/>
      <stop offset="100%" stop-color="#ffd0c4" stop-opacity="0"/>
    </linearGradient>
    <linearGradient id="sm-rim" x1="0" y1="1" x2="1" y2="0">
      <stop offset="0%" stop-color="#ffb4a8"/>
      <stop offset="40%" stop-color="#ff3148"/>
      <stop offset="100%" stop-color="#6e1020"/>
    </linearGradient>
    <radialGradient id="sm-glow" cx="70%" cy="46%" r="46%">
      <stop offset="0%" stop-color="#ff2438" stop-opacity="0.55"/>
      <stop offset="100%" stop-color="#c4142c" stop-opacity="0"/>
    </radialGradient>
  </defs>
  <ellipse cx="520" cy="210" rx="250" ry="170" fill="url(#sm-glow)"/>
  <g fill="url(#sm-streak)">
    <rect x="18" y="78" width="390" height="3" rx="2"/>
    <rect x="8" y="162" width="420" height="4" rx="2"/>
    <rect x="24" y="248" width="360" height="3" rx="2"/>
    <rect x="4" y="334" width="320" height="3" rx="2"/>
  </g>
  <g transform="translate(268 18)" fill="none" stroke-linecap="round" stroke-linejoin="round">
    <g stroke="url(#sm-rim)" stroke-width="34">
      <path d="M168 118 C128 150 104 186 92 228"/>
      <path d="M150 206 C96 248 52 292 18 332"/>
      <path d="M156 198 C196 150 232 112 268 86"/>
      <path d="M162 198 C230 162 286 156 318 188"/>
      <path d="M318 188 C306 236 292 276 278 318"/>
      <path d="M228 108 C286 92 332 68 368 46"/>
    </g>
    <g stroke="#10060a" stroke-width="24">
      <path d="M168 118 C128 150 104 186 92 228"/>
      <path d="M150 206 C96 248 52 292 18 332"/>
      <path d="M156 198 C196 150 232 112 268 86"/>
      <path d="M162 198 C230 162 286 156 318 188"/>
      <path d="M318 188 C306 236 292 276 278 318"/>
      <path d="M228 108 C286 92 332 68 368 46"/>
    </g>
  </g>
  <g transform="translate(268 18)">
    <circle cx="292" cy="58" r="30" fill="#10060a" stroke="#ff3148" stroke-width="3"/>
    <path d="M270 60 H322" stroke="#ff5a68" stroke-width="4.5" stroke-linecap="round"/>
  </g>
</svg>
"""


def inject_theme() -> None:
    st.html(PAGE_CSS)


@st.cache_resource(show_spinner=False)
def load_saved_model():
    """Load the pipeline selected by grouped cross-validation. Do not retrain."""
    path = MODELS_DIR / "best_model.joblib"
    if not path.is_file():
        raise FileNotFoundError(path)
    return joblib_load(path)


def joblib_load(path):
    import joblib

    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_training():
    features, labels, subjects = load_split("train")
    return features, labels.astype(int), subjects.astype(int)


@st.cache_data(show_spinner=False)
def feature_names() -> list[str]:
    names = load_feature_names()
    if len(names) != 561:
        raise ValueError(f"features.txt produced {len(names)} names, expected 561.")
    return list(names)


def _read_result(name: str) -> pd.DataFrame | None:
    path = RESULTS_DIR / name
    if not path.is_file():
        return None
    return pd.read_csv(path)


def validate_csv(frame: pd.DataFrame, names: list[str]) -> tuple[pd.DataFrame, bool]:
    """Accept only the engineered features, in order. Never impute or reorder."""
    if frame.shape[0] == 0:
        raise ValueError("The file has a header but no observation rows.")

    columns = [str(column).strip() for column in frame.columns]
    dropped = False
    if len(columns) == len(names) + 1 and columns[0].lower() in INDEX_HEADERS:
        if columns[1:] == names:
            frame = frame.iloc[:, 1:].copy()
            frame.columns = names
            columns = list(names)
            dropped = True

    if columns != list(names):
        expected = set(names)
        found = set(columns)
        missing = [name for name in names if name not in found]
        unknown = [name for name in columns if name not in expected]
        if len(columns) != len(names) or missing or unknown:
            parts = [f"Expected {len(names)} feature columns; found {len(columns)}."]
            if missing:
                preview = ", ".join(missing[:4])
                parts.append(f"Missing features ({len(missing)}): {preview}{'…' if len(missing) > 4 else ''}.")
            if unknown:
                preview = ", ".join(unknown[:4])
                parts.append(f"Unknown columns ({len(unknown)}): {preview}{'…' if len(unknown) > 4 else ''}.")
            parts.append(
                "Columns must follow features.txt. An extra leading index column is removed only when its header is empty, 'Unnamed: 0', 'index', or 'row'."
            )
            raise ValueError(" ".join(parts))
        mismatch = next(index for index, (got, want) in enumerate(zip(columns, names)) if got != want)
        raise ValueError(
            "Feature order does not match. "
            f"Column {mismatch + 1} must be {names[mismatch]!r}, not {columns[mismatch]!r}."
        )

    converted: list[pd.Series] = []
    missing_names: list[str] = []
    invalid_names: list[str] = []
    for name in names:
        text = frame[name].map(lambda value: "" if pd.isna(value) else str(value).strip())
        numeric = pd.to_numeric(text.mask(text.eq(""), np.nan), errors="coerce")
        values = numeric.to_numpy(dtype=float)
        if text.eq("").any():
            missing_names.append(name)
        if ((~text.eq("")) & ~np.isfinite(values)).any():
            invalid_names.append(name)
        converted.append(numeric)

    if missing_names:
        preview = ", ".join(missing_names[:4])
        raise ValueError(f"Missing values in: {preview}{'…' if len(missing_names) > 4 else ''}.")
    if invalid_names:
        preview = ", ".join(invalid_names[:4])
        raise ValueError(f"Non-numeric or non-finite values in: {preview}{'…' if len(invalid_names) > 4 else ''}.")

    numeric_frame = pd.concat(converted, axis=1)
    numeric_frame.columns = names
    return numeric_frame, dropped


def predict_matrix(model, matrix: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return activity ids and decision scores. LinearSVC has no predict_proba."""
    if hasattr(model, "predict_proba"):
        # The saved linear SVM does not. Refuse a probability display even if a
        # future estimator grows the method without a calibration study.
        pass
    labels = np.asarray(model.predict(matrix))
    if not hasattr(model, "decision_function"):
        raise RuntimeError("The saved model does not expose decision_function.")
    scores = np.asarray(model.decision_function(matrix), dtype=float)
    if scores.ndim == 1:
        scores = np.column_stack([-scores, scores])
    return labels.astype(int), scores


def class_order(model) -> list[int]:
    classifier = model.named_steps["clf"] if hasattr(model, "named_steps") else model
    return [int(label) for label in classifier.classes_]


def prediction_table(
    ids: list[str],
    labels: np.ndarray,
    scores: np.ndarray,
    classes: list[int],
    references: list[int] | None,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "observation": ids,
            "predicted_activity": [DISPLAY[int(label)] for label in labels],
            "predicted_code": [ACTIVITY_LABELS[int(label)] for label in labels],
        }
    )
    if references is not None:
        frame["reference_activity"] = [DISPLAY[int(label)] for label in references]
        frame["reference_code"] = [ACTIVITY_LABELS[int(label)] for label in references]
    for index, label in enumerate(classes):
        frame[f"decision_{ACTIVITY_LABELS[label]}"] = scores[:, index]
    return frame


def family_profile(row: np.ndarray) -> pd.DataFrame:
    records = []
    for name, start, stop in FAMILIES:
        records.append({"family": name, "mean_absolute": float(np.mean(np.abs(row[start:stop])))})
    return pd.DataFrame(records)


def render_hero() -> None:
    document = f"""
    <style>
      html, body {{ margin: 0; background: #14070d; color: #f7f1f3; font-family: Outfit, Segoe UI, sans-serif; }}
      .sm-status {{ display: flex; justify-content: flex-end; align-items: center; gap: 8px; color: #d7c4cb; font-size: 13px; }}
      .sm-dot {{ width: 8px; height: 8px; border-radius: 99px; background: #3ddc84; box-shadow: 0 0 0 4px rgba(61,220,132,0.12); display: inline-block; }}
      .sm-hero {{ display: grid; grid-template-columns: minmax(0, 1.05fr) minmax(220px, 0.95fr); align-items: center; gap: 8px; }}
      h1 {{ margin: 0; font-size: 60px; line-height: 0.9; letter-spacing: -0.055em; font-weight: 800; }}
      h1 em {{ font-style: normal; color: #ff3b4e; }}
      .tag {{ margin: 12px 0 0; font-size: 26px; letter-spacing: -0.04em; }}
      .tag em {{ color: #ff4d60; }}
      p {{ max-width: 40rem; margin: 8px 0 0; color: #cbb6bd; font-size: 15px; line-height: 1.45; }}
      svg {{ width: 100%; height: 230px; }}
    </style>
    <div class="sm-status"><span class="sm-dot"></span> Model ready</div>
    <section class="sm-hero">
      <div>
        <h1>Smart<em>Move</em></h1>
        <p class="tag">Turn motion into <em>intelligence</em></p>
        <p>An advanced classifier for the six UCI HAR activities. Each observation is a 561-feature window already extracted from the waist accelerometer and gyroscope. This is not a live phone capture.</p>
      </div>
      {RUNNER}
    </section>
    """
    st.iframe(document, width="stretch", height=300)


def render_prediction(row_id: str, label: int, scores: np.ndarray, classes: list[int], reference: int | None, batch: str) -> None:
    order = {activity: index for index, activity in enumerate(classes)}
    ranked = sorted((float(scores[order[activity]]), activity) for activity in classes)
    margin = ranked[-1][0] - ranked[-2][0]
    rows = []
    low = float(scores.min())
    high = float(scores.max())
    span = high - low or 1.0
    for activity in ORDER:
        score = float(scores[order[activity]])
        width = (score - low) / span * 100
        win = " win" if activity == int(label) else ""
        rows.append(
            f'<div class="score{win}"><b>{SHORT[activity]}</b>'
            f'<div class="track"><span style="width:{width:.1f}%"></span></div>'
            f"<em>{score:+.2f}</em></div>"
        )
    reference_text = (
        f"Reference label: {DISPLAY[reference]}"
        if reference is not None
        else "No reference label for an uploaded file"
    )
    document = f"""
    <style>
      html, body {{ margin: 0; background: #1a0c12; color: #f7f1f3; font-family: Outfit, Segoe UI, sans-serif; }}
      .stage {{ border-radius: 16px; border: 1px solid rgba(255,255,255,0.06); background: rgba(6,2,4,0.45); padding: 14px; }}
      .activity {{ display: flex; align-items: center; gap: 12px; }}
      .activity svg {{ width: 42px; height: 42px; }}
      .pill {{ display: inline-flex; align-items: center; min-height: 52px; padding: 0 22px; border-radius: 14px; background: #10080c; border: 1px solid rgba(255,90,104,0.28); font-size: 28px; font-weight: 750; }}
      .meta, .fine {{ color: #b9a3ab; font-size: 13px; }}
      .score {{ display: grid; grid-template-columns: 92px minmax(0,1fr) 58px; gap: 8px; align-items: center; margin-top: 7px; font-size: 12px; }}
      .score b {{ color: white; }}
      .score em {{ font-style: normal; color: #e7d5db; text-align: right; }}
      .track {{ height: 7px; border-radius: 99px; background: rgba(255,255,255,0.06); overflow: hidden; }}
      .track span {{ display: block; height: 100%; border-radius: inherit; background: linear-gradient(90deg, #ff5a36, #ff2d55); }}
      .score.win .track span {{ box-shadow: 0 0 12px rgba(255,60,80,0.7); }}
    </style>
    <div class="stage">
      <div class="activity">{MARK}<span class="pill">{DISPLAY[int(label)]}</span></div>
      <p class="meta">{row_id}{batch} · {reference_text}</p>
      {''.join(rows)}
      <p class="fine">Decision scores from the linear SVM. Margin over the next class: {margin:+.2f}. These are not probabilities, so no confidence percentage is shown.</p>
    </div>
    """
    st.html('<div class="sm-kicker"><i class="good">✓</i> Prediction result</div>')
    st.iframe(document, width="stretch", height=280)


def render_overview(train_labels: pd.Series, metrics: dict[str, float] | None) -> None:
    counts = train_labels.value_counts().to_dict()
    total = int(len(train_labels))
    colors = ["#ff4d3a", "#ff8a3c", "#ff5c8a", "#fb7185", "#ffd2b8", "#9f1239"]
    items = []
    for index, activity in enumerate(ORDER):
        count = int(counts.get(activity, 0))
        share = count / total if total else 0
        items.append(
            f'<li><span><i class="swatch" style="background:{colors[index]}"></i>{SHORT[activity]}</span>'
            f"<span>{share * 100:.1f}%</span></li>"
        )
    accuracy = metrics.get("accuracy") if metrics else None
    macro_f1 = metrics.get("f1_macro") if metrics else None
    accuracy_html = f"{accuracy * 100:.1f}%" if accuracy is not None else "—"
    f1_html = f"{macro_f1:.3f}" if macro_f1 is not None else "not recorded"
    st.html(
        f"""
        <div class="trio">
          <section class="card">
            <h3>Activity distribution</h3>
            <p class="sub">Official training split · {total:,} windows</p>
            <ul class="legend">{''.join(items)}</ul>
          </section>
          <section class="card">
            <h3>Model performance</h3>
            <p class="metric">{accuracy_html}</p>
            <p class="sub">Accuracy on the official test set, scored after model selection.</p>
            <span class="chip">Macro-F1 {f1_html}</span>
          </section>
          <section class="card">
            <h3>Key insights</h3>
            <ul class="facts">
              <li>Linear SVM was selected by subject-grouped cross-validation, not by the test score.</li>
              <li>Sitting versus standing is the main confusion on the official test set.</li>
              <li>Every result uses the saved pipeline. Nothing on this page is simulated.</li>
            </ul>
          </section>
        </div>
        """
    )


def selected_metrics() -> dict[str, float] | None:
    table = _read_result("test_metrics.csv")
    if table is None or "model" not in table.columns:
        return None
    match = table.loc[table["model"] == "svm_linear"]
    if match.empty:
        return None
    row = match.iloc[0]
    return {"accuracy": float(row["accuracy"]), "f1_macro": float(row["f1_macro"])}


def home(model) -> None:
    names = feature_names()
    features, labels, subjects = load_training()
    classes = class_order(model)
    render_hero()

    left, right = st.columns([1.28, 0.86], gap="medium")
    with left:
        with st.container(border=True):
            st.html(
                '<div class="sm-kicker"><i>↑</i> Upload your data</div>'
                '<p class="sm-note">Choose a CSV containing one or more observations with the 561 feature names in order, or a recorded training window.</p>'
            )
            source = st.radio(
                "Input",
                ("Recorded window", "CSV upload"),
                horizontal=True,
                label_visibility="collapsed",
            )
            uploaded = None
            dropped = False
            matrix = None
            references: list[int] | None = None
            ids: list[str] = []
            if source == "Recorded window":
                activity = st.selectbox(
                    "Activity to browse",
                    ORDER,
                    format_func=lambda activity_id: DISPLAY[activity_id],
                )
                positions = features.index[labels.to_numpy() == activity]
                choice = st.slider(
                    "Window within this activity",
                    min_value=1,
                    max_value=int(len(positions)),
                    value=1,
                )
                row_index = int(positions[choice - 1])
                subject = int(subjects.loc[row_index])
                st.caption(
                    f"TRAIN-{row_index:04d} · subject {subject} · "
                    f"reference label {DISPLAY[int(labels.loc[row_index])]} (not the prediction)"
                )
                matrix = features.loc[[row_index], names]
                references = [int(labels.loc[row_index])]
                ids = [f"TRAIN-{row_index:04d}"]
                signature = f"rec:{row_index}"
                st.download_button(
                    "Download this window as CSV",
                    matrix.to_csv(index=False).encode("utf-8"),
                    file_name=f"TRAIN-{row_index:04d}.csv",
                    mime="text/csv",
                )
            else:
                uploaded = st.file_uploader(
                    "CSV with the 561 engineered features",
                    type=["csv"],
                    label_visibility="collapsed",
                )
                signature = "csv:none"
                if uploaded is None:
                    st.caption("No file selected")
                elif uploaded.size == 0:
                    st.error("The file is empty.")
                else:
                    try:
                        raw = pd.read_csv(uploaded)
                    except pd.errors.EmptyDataError:
                        raw = None
                        st.error("The file is empty.")
                    except Exception as error:  # parser errors from malformed CSV
                        raw = None
                        st.error(f"The CSV could not be parsed: {error}")
                    if raw is not None:
                        try:
                            matrix, dropped = validate_csv(raw, names)
                        except ValueError as error:
                            st.error(str(error))
                            matrix = None
                        else:
                            ids = [f"ROW-{index + 1:04d}" for index in range(len(matrix))]
                            signature = f"csv:{uploaded.name}:{len(matrix)}:{dropped}"
                            extra = " Index column removed." if dropped else ""
                            st.caption(
                                f"{uploaded.name} · {len(matrix)} observation"
                                f"{'' if len(matrix) == 1 else 's'}.{extra} "
                                "These are extracted features, not a raw accelerometer trace."
                            )

            ready = matrix is not None
            predict = st.button("Predict activity", type="primary", disabled=not ready, width="content")

    if st.session_state.get("result") is None and source == "Recorded window" and matrix is not None:
        predict = True

    if predict and matrix is not None:
        predicted, scores = predict_matrix(model, matrix[names])
        st.session_state.result = {
            "ids": ids,
            "labels": predicted,
            "scores": scores,
            "classes": classes,
            "references": references,
            "values": matrix[names].to_numpy(dtype=float),
            "signature": signature,
        }

    result = st.session_state.get("result")
    with right:
        with st.container(border=True):
            if not result:
                st.html(
                    '<div class="sm-kicker"><i class="good">✓</i> Prediction result</div>'
                    '<p class="sm-note">Choose an observation and run Predict activity.</p>'
                )
            else:
                focus = 0
                if len(result["ids"]) > 1:
                    focus = st.slider("Observation in this batch", 1, len(result["ids"]), 1) - 1
                st.session_state["shown_row"] = focus
                reference = None if result["references"] is None else int(result["references"][focus])
                batch = ""
                if len(result["ids"]) > 1:
                    batch = f" · batch {len(result['ids'])}"
                render_prediction(
                    result["ids"][focus],
                    int(result["labels"][focus]),
                    result["scores"][focus],
                    result["classes"],
                    reference,
                    batch,
                )
                table = prediction_table(
                    result["ids"],
                    result["labels"],
                    result["scores"],
                    result["classes"],
                    result["references"],
                )
                st.download_button(
                    "Download predictions",
                    table.to_csv(index=False).encode("utf-8"),
                    file_name="smartmove_predictions.csv",
                    mime="text/csv",
                )
                if result["signature"] != signature:
                    st.caption("Input changed. Run Predict activity to refresh this result.")

    render_overview(labels, selected_metrics())

    if result:
        st.markdown("##### Window profile")
        st.caption(
            "Mean absolute value by feature family, and the features with the highest recorded permutation importance. "
            "These are engineered statistics from a 2.56-second window, not a chronological sensor trace."
        )
        focus = int(st.session_state.get("shown_row", 0))
        focus = min(focus, len(result["values"]) - 1)
        chart_profile(family_profile(result["values"][focus]))
        importance = _read_result("permutation_importance.csv")
        if importance is not None and {"feature", "importance_mean"}.issubset(importance.columns):
            top = importance.head(8)
            lookup = {name: index for index, name in enumerate(names)}
            shown = result["values"][focus]
            rows = []
            for _, item in top.iterrows():
                index = lookup.get(str(item["feature"]))
                rows.append(
                    {
                        "feature": item["feature"],
                        "permutation_importance": float(item["importance_mean"]),
                        "value_in_window": None if index is None else float(shown[index]),
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if len(result["ids"]) > 1:
            st.markdown("##### Batch results")
            st.dataframe(
                prediction_table(
                    result["ids"], result["labels"], result["scores"], result["classes"], result["references"]
                )[["observation", "predicted_activity", "predicted_code"]],
                hide_index=True,
                width="stretch",
            )


def chart_profile(profile: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8.2, 3.1), dpi=140)
    figure.patch.set_facecolor("#12070c")
    axis.set_facecolor("#12070c")
    positions = np.arange(len(profile))
    axis.barh(positions, profile["mean_absolute"], color="#ff3b4e")
    axis.set_yticks(positions, profile["family"])
    axis.invert_yaxis()
    axis.tick_params(colors="#e7d5db", labelsize=8)
    axis.spines[:].set_color("#3a2228")
    axis.grid(axis="x", color="#3a2228", linewidth=0.6)
    axis.set_xlabel("Mean absolute value", color="#b9a3ab", fontsize=8)
    figure.tight_layout()
    st.pyplot(figure, width="stretch")
    plt.close(figure)


def analytics() -> None:
    st.markdown("## Recorded experiments")
    st.caption(
        "Figures come from the files in results/. Selection used grouped cross-validation on the training subjects. "
        "The official test split was scored only after that choice."
    )
    metrics = _read_result("test_metrics.csv")
    search = _read_result("cv_search.csv")
    if metrics is None:
        st.info("results/test_metrics.csv is not in this checkout, so the comparison table is hidden rather than invented.")
        return
    if search is not None and "cv_f1_macro" in search.columns:
        metrics = metrics.merge(search[["model", "cv_f1_macro"]], on="model", how="left")
    st.dataframe(metrics, hide_index=True, width="stretch")
    chart_models(metrics)
    left, right = st.columns(2, gap="medium")
    with left:
        selection = _read_result("feature_selection.csv")
        st.markdown("##### Feature-count study")
        st.caption("SelectKBest inside each grouped fold. These scores describe the training subjects.")
        if selection is None:
            st.info("results/feature_selection.csv was not found.")
        else:
            st.dataframe(selection, hide_index=True, width="stretch")
    with right:
        confusion = _read_result("confusion_svm_linear.csv")
        st.markdown("##### Linear SVM confusion")
        st.caption("Rows are the true activity.")
        if confusion is None:
            st.info("results/confusion_svm_linear.csv was not found.")
        else:
            st.dataframe(confusion, hide_index=True, width="stretch")


def chart_models(metrics: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    column = "f1_macro" if "f1_macro" in metrics.columns else None
    if column is None:
        return
    figure, axis = plt.subplots(figsize=(8.2, 2.8), dpi=140)
    figure.patch.set_facecolor("#12070c")
    axis.set_facecolor("#12070c")
    names = metrics["model"].tolist()
    values = metrics[column].astype(float).to_numpy()
    colors = ["#ff3b4e" if name == "svm_linear" else "#7a3340" for name in names]
    axis.barh(np.arange(len(names)), values, color=colors)
    axis.set_yticks(np.arange(len(names)), names)
    axis.set_xlim(0.8, 1.0)
    axis.invert_yaxis()
    axis.tick_params(colors="#e7d5db", labelsize=8)
    axis.spines[:].set_color("#3a2228")
    axis.set_xlabel("Official test macro-F1", color="#b9a3ab", fontsize=8)
    figure.tight_layout()
    st.pyplot(figure, width="stretch")
    plt.close(figure)


def about() -> None:
    st.markdown("## What SmartMove classifies")
    st.markdown(
        """
Thirty volunteers wore a waist-mounted smartphone. The public UCI HAR release
contains **7,352** official training windows and **2,947** official test windows.
Each window is **2.56 seconds** and is already reduced to **561 numerical features**
from the accelerometer and gyroscope. The six activities are walking, walking
upstairs, walking downstairs, sitting, standing, and laying.

K-nearest neighbors, logistic regression, random forest, linear SVM, and RBF SVM
were tuned with `GridSearchCV` and five-fold `GroupKFold` on subject IDs.
**Macro-F1** was the selection metric. Scaling lives inside each pipeline.
The test split was not used to choose the model.

The saved artifact is `StandardScaler` followed by `LinearSVC` (`C = 0.1`).
It exposes **decision scores, not class probabilities**. Do not read a score as
a confidence percentage. SmartMove does not capture live movement.
        """
    )


def contact() -> None:
    st.markdown("## Dataset and citation")
    st.markdown(
        """
Davide Anguita, Alessandro Ghio, Luca Oneto, Xavier Parra, and Jorge L. Reyes-Ortiz.
*A Public Domain Dataset for Human Activity Recognition Using Smartphones.*
European Symposium on Artificial Neural Networks, 2013.

An uploaded CSV needs one header row with the 561 feature names in training order,
including the suffix that makes duplicate band-energy names unique. Values must be
finite numbers. An extra leading index column is removed only when its header is
empty or named `Unnamed: 0`, `index`, or `row`.
        """
    )


def main() -> None:
    st.set_page_config(page_title="SmartMove", page_icon="🏃", layout="wide", initial_sidebar_state="expanded")
    inject_theme()
    with st.sidebar:
        st.html(
            f'<div class="sm-brand">{MARK}<div><strong>Smart<span>Move</span></strong>'
            f"<em>Human Activity Recognition</em></div></div>"
        )
        page = st.radio("Section", ("Home", "Analytics", "About", "Contact"), label_visibility="collapsed")
        st.markdown("**Move.**  \n**Analyze.**  \n**Predict.**")

    model_path = MODELS_DIR / "best_model.joblib"
    if not model_path.is_file():
        st.error("Saved model not found at models/best_model.joblib. Train from the project root with `python -m src.train` first.")
        st.stop()
    try:
        model = load_saved_model()
        feature_names()
    except Exception as error:
        st.error(f"The model or feature list could not be loaded: {error}")
        st.stop()

    if page == "Home":
        home(model)
    elif page == "Analytics":
        analytics()
    elif page == "About":
        about()
    else:
        contact()


if __name__ == "__main__":
    main()
