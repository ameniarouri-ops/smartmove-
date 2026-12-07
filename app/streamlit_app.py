
import html

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.config import ACTIVITY_LABELS, DATA_DIR, MODELS_DIR
from src.data_loader import load_feature_names


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_PATH = MODELS_DIR / "best_model.joblib"
FEATURE_NAMES = load_feature_names()

CLASS_COUNT = len(ACTIVITY_LABELS)
FEATURE_COUNT = len(FEATURE_NAMES)

st.set_page_config(
    page_title="SmartMove | The Crimson Engine",
    page_icon="🔴",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# INDUSTRIAL DESIGN SYSTEM
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700;800;900&family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #09090a;
        --surface: #111113;
        --surface-2: #171719;
        --surface-3: #202022;
        --red: #e51b36;
        --red-light: #ff354e;
        --red-dark: #8f1428;
        --white: #f2f0ee;
        --muted: #888589;
        --line: #30272a;
        --mono: 'DM Mono', monospace;
        --display: 'Barlow Condensed', sans-serif;
        --body: 'Manrope', sans-serif;
    }

    * {
        box-sizing: border-box;
    }

    html, body, [class*="css"] {
        font-family: var(--body);
    }

    .stApp {
        background:
            linear-gradient(90deg, transparent 49.95%, #ffffff04 50%, transparent 50.05%),
            radial-gradient(ellipse at 80% 0%, #75102025, transparent 38%),
            var(--bg);
        color: var(--white);
    }

    header[data-testid="stHeader"] {
        background: transparent;
    }

    [data-testid="stToolbar"],
    #MainMenu,
    footer {
        visibility: hidden;
    }

    .block-container {
        max-width: 1700px;
        padding: 1.2rem 2rem 3rem;
    }

    h1, h2, h3, p, label {
        color: var(--white);
    }

    div[data-testid="stMarkdownContainer"] p {
        line-height: 1.65;
    }

    /* SIDEBAR */

    [data-testid="stSidebar"] {
        background: #101012;
        border-right: 1px solid #38252a;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.5rem;
    }

    [data-testid="stSidebar"] * {
        color: var(--white);
    }

    .sidebar-logo {
        font: 900 30px/0.9 var(--display);
        letter-spacing: 1px;
        text-transform: uppercase;
    }

    .sidebar-logo span {
        color: var(--red-light);
    }

    .sidebar-subtitle {
        margin-top: 8px;
        color: #858087;
        font: 9px var(--mono);
        letter-spacing: 3px;
    }

    .side-label {
        margin: 30px 0 12px;
        color: #b8b2b4;
        font: 10px var(--mono);
        letter-spacing: 1.8px;
    }

    .side-profile {
        padding: 15px;
        background: #171719;
        border: 1px solid #3b3033;
        font: 10px/2.2 var(--mono);
        color: #aaa4a7;
    }

    .side-profile b {
        color: var(--red-light);
        font-weight: 500;
    }

    .side-status {
        margin-top: 18px;
        color: #66d69b;
        font: 9px var(--mono);
        letter-spacing: 1.4px;
    }

    [data-testid="stSidebar"] hr {
        border-color: #34292d;
    }

    /* TOP HEADER */

    .topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 20px;
        padding: 5px 0 19px;
        border-bottom: 1px solid var(--line);
        margin-bottom: 25px;
    }

    .top-logo {
        font: 900 25px var(--display);
        letter-spacing: 1px;
        text-transform: uppercase;
    }

    .top-logo span {
        color: var(--red-light);
    }

    .top-logo small {
        color: #777176;
        font: 8px var(--mono);
        letter-spacing: 1.8px;
    }

    .top-navigation {
        color: #918b90;
        font: 9px var(--mono);
        letter-spacing: 1.5px;
    }

    .system-pill {
        padding: 9px 13px;
        border: 1px solid #692634;
        background: #261117;
        color: #ff8293;
        font: 9px var(--mono);
        letter-spacing: 1.3px;
        white-space: nowrap;
    }

    /* HERO */

    .hero {
        position: relative;
        min-height: 345px;
        padding: 32px 34px;
        overflow: hidden;
        border: 1px solid #51232e;
        background:
            linear-gradient(110deg, #241016 0%, #171114 48%, #101012 100%);
    }

    .hero:before {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        width: 65px;
        height: 3px;
        background: var(--red-light);
    }

    .hero:after {
        content: "";
        position: absolute;
        right: -110px;
        bottom: -235px;
        width: 450px;
        height: 450px;
        border: 1px solid #722536;
        transform: rotate(45deg);
        box-shadow:
            0 0 0 30px #ffffff04,
            0 0 0 60px #ffffff03,
            0 0 0 90px #ffffff02;
        pointer-events: none;
    }

    .hero-index {
        position: relative;
        z-index: 1;
        color: #ff667d;
        font: 10px var(--mono);
        letter-spacing: 2.2px;
    }

    .hero-title {
        position: relative;
        z-index: 1;
        margin: 24px 0 13px;
        font: 900 clamp(65px, 7.5vw, 112px)/0.77 var(--display);
        letter-spacing: -2px;
        text-transform: uppercase;
        color: #f3f0ee;
    }

    .hero-title span {
        display: block;
        margin-top: 13px;
        color: var(--red-light);
    }

    .hero-copy {
        position: relative;
        z-index: 1;
        max-width: 550px;
        margin-top: 28px;
        color: #aaa2a5;
        font: 11px/1.9 var(--body);
    }

    .hero-footer {
        position: relative;
        z-index: 1;
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 23px;
    }

    .hero-chip {
        padding: 8px 11px;
        border: 1px solid #493239;
        color: #d3c9cc;
        font: 9px var(--mono);
        letter-spacing: 1px;
    }

    /* ROBOT FRAME */

    .robot-frame {
        position: relative;
        height: 345px;
        overflow: hidden;
        border: 1px solid #42232b;
        background:
            radial-gradient(ellipse at center, #511322 0%, #211016 42%, #101012 100%);
    }

    .robot-grid {
        position: absolute;
        inset: 0;
        background-image:
            linear-gradient(#ffffff09 1px, transparent 1px),
            linear-gradient(90deg, #ffffff09 1px, transparent 1px);
        background-size: 25px 25px;
        mask-image: linear-gradient(to bottom, black, transparent);
    }

    .robot-glow {
        position: absolute;
        width: 230px;
        height: 230px;
        left: 50%;
        top: 48%;
        transform: translate(-50%, -50%);
        border-radius: 50%;
        background: #e51b3630;
        filter: blur(45px);
    }

    .robot-svg {
        position: absolute;
        z-index: 1;
        width: 90%;
        height: 310px;
        left: 5%;
        top: 15px;
        filter: drop-shadow(0 0 18px #ed244433);
    }

    .robot-code {
        position: absolute;
        z-index: 2;
        right: 13px;
        top: 13px;
        color: #d66a7c;
        text-align: right;
        font: 8px/1.9 var(--mono);
        letter-spacing: 1px;
    }

    .robot-caption {
        position: absolute;
        z-index: 2;
        bottom: 14px;
        left: 15px;
        color: #b4a8ad;
        font: 8px var(--mono);
        letter-spacing: 1.5px;
    }

    /* METRICS */

    .metrics {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 12px;
        margin: 19px 0 32px;
    }

    .metric {
        position: relative;
        min-height: 108px;
        padding: 18px 21px;
        background: #141416;
        border: 1px solid #342b2e;
    }

    .metric:before {
        content: "";
        position: absolute;
        left: 0;
        top: 0;
        width: 48px;
        height: 3px;
        background: var(--red-light);
    }

    .metric-value {
        color: var(--red-light);
        font: 800 36px var(--display);
        letter-spacing: 1px;
    }

    .metric-label {
        margin-top: 6px;
        color: #999197;
        font: 8px var(--mono);
        letter-spacing: 1.4px;
        text-transform: uppercase;
    }

    /* SECTION HEADINGS */

    .section-heading {
        display: flex;
        align-items: center;
        gap: 13px;
        margin: 32px 0 16px;
    }

    .section-index {
        color: var(--red-light);
        font: 11px var(--mono);
    }

    .section-name {
        color: #f1edee;
        font: 700 15px var(--display);
        letter-spacing: 1.6px;
        text-transform: uppercase;
    }

    .section-rule {
        flex: 1;
        height: 1px;
        background: linear-gradient(90deg, #713040, transparent);
    }

    /* PANELS */

    .panel {
        height: 100%;
        padding: 21px;
        border: 1px solid #383034;
        background: linear-gradient(145deg, #171719, #111113);
    }

    .panel-index {
        margin-bottom: 10px;
        color: #ff7085;
        font: 9px var(--mono);
        letter-spacing: 1.7px;
    }

    .panel-title {
        margin-bottom: 8px;
        color: #f4eff0;
        font: 700 21px var(--display);
        letter-spacing: .5px;
        text-transform: uppercase;
    }

    .panel-description {
        color: #999196;
        font: 10px/1.8 var(--body);
    }

    .technical-note {
        padding: 17px;
        border-left: 2px solid var(--red);
        background: #1a1417;
        color: #b8adb1;
        font: 10px/1.9 var(--mono);
    }

    /* RESULT */

    .result-card {
        position: relative;
        overflow: hidden;
        padding: 29px;
        border: 1px solid #783044;
        background: linear-gradient(110deg, #39121e, #1a1217 70%, #111113);
    }

    .result-card:after {
        content: "";
        position: absolute;
        right: 0;
        bottom: 0;
        width: 35%;
        height: 3px;
        background: var(--red-light);
    }

    .result-index {
        margin-bottom: 12px;
        color: #ff91a0;
        font: 9px var(--mono);
        letter-spacing: 2px;
    }

    .result-value {
        color: white;
        font: 900 clamp(35px, 5vw, 65px)/1 var(--display);
        text-transform: uppercase;
    }

    .result-description {
        margin-top: 13px;
        color: #b6a8ad;
        font-size: 11px;
    }

    /* STREAMLIT CONTROLS */

    div[data-testid="stButton"] button,
    div[data-testid="stDownloadButton"] button {
        min-height: 48px;
        border: 1px solid #fa4962;
        border-radius: 2px;
        background: linear-gradient(100deg, #a9122c, #e51b36);
        color: white;
        font: 11px var(--mono);
        letter-spacing: 1.3px;
        transition: all .2s ease;
    }

    div[data-testid="stButton"] button:hover,
    div[data-testid="stDownloadButton"] button:hover {
        border-color: #ff8796;
        background: #f32b48;
        box-shadow: 0 0 25px #ed244433;
        color: white;
    }

    div[data-testid="stSelectbox"] > div {
        background: #191719;
        border-radius: 2px;
    }

    div[data-testid="stSelectbox"] label,
    div[data-testid="stRadio"] label,
    div[data-testid="stFileUploader"] label {
        color: #bcb3b7;
        font: 10px var(--mono);
        letter-spacing: 1px;
    }

    div[data-testid="stRadio"] > div {
        gap: 12px;
    }

    div[data-testid="stFileUploader"] {
        background: transparent;
    }

    div[data-testid="stFileUploaderDropzone"] {
        background: linear-gradient(135deg, #1b1417, #111113) !important;
        border: 1px dashed #793143 !important;
        border-radius: 2px !important;
    }

    div[data-testid="stFileUploaderDropzone"]:hover {
        border-color: #ff4962 !important;
        background: #25151b !important;
    }

    div[data-testid="stFileUploaderDropzone"] button {
        background: #35131e !important;
        border: 1px solid #a3354c !important;
        color: #ff8798 !important;
        border-radius: 2px !important;
    }

    div[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] {
        background: #21171b !important;
        border: 1px solid #693040 !important;
        border-radius: 2px !important;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #453039;
    }

    [data-testid="stAlert"] {
        border: 1px solid #663041;
        border-radius: 2px;
        background: #21151a;
    }

    [data-testid="stCaptionContainer"] {
        color: #8e858b;
    }

    /* FOOTER */

    .footer {
        margin-top: 45px;
        padding: 20px 0;
        border-top: 1px solid #35292d;
        display: flex;
        justify-content: space-between;
        gap: 15px;
        color: #777077;
        font: 8px var(--mono);
        letter-spacing: 1.5px;
    }

    @media(max-width: 900px) {
        .block-container {
            padding: 1rem;
        }

        .top-navigation {
            display: none;
        }

        .hero {
            min-height: 300px;
            padding: 25px;
        }

        .hero-title {
            font-size: 70px;
        }

        .metrics {
            grid-template-columns: 1fr;
        }

        .footer {
            flex-direction: column;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# MODEL AND DATA
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_examples():
    names = load_feature_names()

    features = pd.read_csv(
        DATA_DIR / "train" / "X_train.txt",
        sep=r"\s+",
        engine="python",
        header=None,
        names=names,
    )

    labels = pd.read_csv(
        DATA_DIR / "train" / "y_train.txt",
        header=None,
    ).iloc[:, 0]

    selected_indices = [
        labels[labels == activity].index[0]
        for activity in sorted(labels.unique())
    ]

    return (
        features.iloc[selected_indices].reset_index(drop=True),
        labels.iloc[selected_indices].reset_index(drop=True),
    )


def validate_observation(observation: pd.DataFrame) -> pd.DataFrame:

    if observation.empty:
        raise ValueError("The uploaded CSV has no rows.")

    if len(observation.columns) != FEATURE_COUNT:
        raise ValueError(
            f"Expected {FEATURE_COUNT} feature columns; "
            f"found {len(observation.columns)}."
        )

    if list(observation.columns) != FEATURE_NAMES:

        mismatch = next(
            (
                i
                for i, (actual, expected) in enumerate(
                    zip(observation.columns, FEATURE_NAMES)
                )
                if actual != expected
            ),
            0,
        )

        raise ValueError(
            "Feature names or order do not match. "
            f"Column {mismatch + 1} must be "
            f"{FEATURE_NAMES[mismatch]!r}, "
            f"not {observation.columns[mismatch]!r}."
        )

    try:
        observation = observation.apply(
            pd.to_numeric,
            errors="raise",
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Every feature value must be numeric: {error}"
        ) from error

    if observation.isna().any().any():
        raise ValueError("Input contains missing feature values.")

    if not np.isfinite(observation.to_numpy(dtype=float)).all():
        raise ValueError("Input contains infinite or non-finite feature values.")

    return observation


def section_heading(number: str, title: str):

    st.markdown(
        f"""
        <div class="section-heading">
            <span class="section-index">{number} /</span>
            <span class="section-name">{html.escape(title)}</span>
            <span class="section-rule"></span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# ROBOT VISUAL
# ============================================================

def robot_art_html():

    robot_svg = r"""
    <svg class="robot-svg" viewBox="0 0 360 420"
         xmlns="http://www.w3.org/2000/svg">

      <defs>
        <linearGradient id="armor" x1="0" y1="0" x2="1" y2="1">
          <stop stop-color="#ff526d"/>
          <stop offset=".42" stop-color="#8f142b"/>
          <stop offset="1" stop-color="#17171d"/>
        </linearGradient>

        <linearGradient id="blackArmor" x1="0" y1="0" x2="1" y2="1">
          <stop stop-color="#44444d"/>
          <stop offset=".5" stop-color="#17171c"/>
          <stop offset="1" stop-color="#050507"/>
        </linearGradient>

        <linearGradient id="visor" x1="0" y1="0" x2="1" y2="1">
          <stop stop-color="#ff9aa9"/>
          <stop offset=".45" stop-color="#ef294e"/>
          <stop offset="1" stop-color="#641126"/>
        </linearGradient>
      </defs>

      <!-- Legs -->
      <path d="M137 270 L112 350 L125 402 L160 402 L168 350 L180 294Z"
            fill="url(#blackArmor)" stroke="#9d2940" stroke-width="3"/>

      <path d="M190 286 L204 350 L195 402 L230 402 L252 350 L231 265Z"
            fill="url(#blackArmor)" stroke="#9d2940" stroke-width="3"/>

      <path d="M116 354 L155 358 L151 386 L124 390Z
               M201 354 L240 351 L230 386 L196 389Z"
            fill="url(#armor)" stroke="#ff536e" stroke-width="2"/>

      <!-- Torso -->
      <path d="M126 132 L100 158 L116 270 L156 303
               L210 300 L247 264 L257 158 L225 132Z"
            fill="url(#blackArmor)" stroke="#9c2940" stroke-width="4"/>

      <path d="M127 145 L160 162 L150 244 L119 258 L108 174Z
               M224 145 L192 162 L203 244 L235 258 L246 174Z"
            fill="url(#armor)" stroke="#ff536e" stroke-width="2"/>

      <path d="M160 162 L192 162 L205 235 L177 263 L148 235Z"
            fill="#202027" stroke="#d52b49" stroke-width="3"/>

      <path d="M160 178 L190 178 L184 222 L175 233 L165 222Z"
            fill="#d91e40"/>

      <path d="M165 188 L185 188 L180 207 L170 207Z"
            fill="#ff8296"/>

      <!-- Arms -->
      <path d="M108 151 L76 143 L53 177 L66 212 L92 216 L113 184Z
               M246 151 L280 143 L304 177 L291 212 L265 216 L241 184Z"
            fill="url(#armor)" stroke="#ff536e" stroke-width="3"/>

      <path d="M72 210 L58 259 L73 291 L95 284 L105 243 L92 215Z
               M286 210 L302 259 L287 291 L265 284 L255 243 L267 215Z"
            fill="url(#blackArmor)" stroke="#9d2940" stroke-width="3"/>

      <!-- Hands -->
      <path d="M68 285 L91 281 L96 309 L82 326 L65 314Z
               M270 281 L292 285 L295 314 L278 326 L264 309Z"
            fill="#17171c" stroke="#ff536e" stroke-width="2"/>

      <!-- Helmet -->
      <path d="M155 120 L155 143 L202 143 L202 120Z"
            fill="#25252c" stroke="#c72b48" stroke-width="2"/>

      <path d="M130 44 Q178 13 225 48 L237 85
               L218 125 L178 145 L139 123 L120 84Z"
            fill="url(#blackArmor)" stroke="#d63350" stroke-width="4"/>

      <path d="M130 57 L177 35 L218 57 L220 82
               L195 103 L151 101 L129 80Z"
            fill="url(#visor)" stroke="#ff637b" stroke-width="2"/>

      <path d="M140 79 L171 72 L166 89 L142 94Z
               M185 72 L214 79 L210 94 L190 89Z"
            fill="#ff294e"/>

      <path d="M168 108 L191 108 L180 122Z"
            fill="#9c1832"/>

      <path d="M124 75 L111 92 L130 115
               M225 75 L240 92 L221 115"
            fill="none" stroke="#ff536e" stroke-width="4"/>

      <!-- Armor details -->
      <path d="M128 164 L142 178 M232 164 L218 178
               M126 267 L154 282 M230 267 L205 282"
            stroke="#ff6c83" stroke-width="3"/>

      <circle cx="178" cy="252" r="7" fill="#ff3858"/>
    </svg>
    """

    return f"""
    <div class="robot-frame">
        <div class="robot-grid"></div>
        <div class="robot-glow"></div>
        {robot_svg}
        <div class="robot-code">
            MOTION CORE<br>
            ML / SVM<br>
            STATUS: ACTIVE
        </div>
        <div class="robot-caption">
            SIGNAL PATTERN // {CLASS_COUNT}-CLASS OUTPUT
        </div>
    </div>
    """


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div class="sidebar-logo">
            SMART<span>MOVE</span>
        </div>
        <div class="sidebar-subtitle">
            MOTION INTELLIGENCE
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    st.markdown(
        '<div class="side-label">01 / SYSTEM CONTROL</div>',
        unsafe_allow_html=True,
    )

    input_type = st.radio(
        "OBSERVATION SOURCE",
        (
            "Pre-recorded observation",
            "Upload a CSV",
        ),
        label_visibility="visible",
    )

    st.markdown("---")

    st.markdown(
        '<div class="side-label">02 / INFRASTRUCTURE MATRIX</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="side-profile">
            MODEL&nbsp;&nbsp;&nbsp; / <b>SVM</b><br>
            DATA&nbsp;&nbsp;&nbsp;&nbsp; / UCI HAR<br>
            INPUT&nbsp;&nbsp;&nbsp; / {FEATURE_COUNT} FEATURES<br>
            OUTPUT&nbsp;&nbsp; / {CLASS_COUNT} CLASSES
        </div>

        <div class="side-status">
            ● SYSTEM READY
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")

    st.markdown(
        """
        <div class="side-label">03 / SECURITY PROTOCOL</div>
        <div class="technical-note">
            INPUT VALIDATION<br>
            FEATURE ORDER CHECK<br>
            NUMERIC INTEGRITY<br>
            MODEL INFERENCE
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# TOP NAVIGATION
# ============================================================

st.markdown(
    """
    <div class="topbar">

        <div class="top-logo">
            SMART<span>MOVE</span>
            <small> / MOTION INTELLIGENCE</small>
        </div>

        <div class="top-navigation">
            OVERVIEW &nbsp; / &nbsp;
            ANALYSIS &nbsp; / &nbsp;
            CLASSIFICATION
        </div>

        <div class="system-pill">
            ● SYSTEM ONLINE
        </div>

    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HERO
# ============================================================

hero_left, hero_right = st.columns(
    [1.2, 0.8],
    gap="medium",
    vertical_alignment="center",
)

with hero_left:

    st.markdown(
        """
        <div class="hero">

            <div class="hero-index">
                SMARTMOVE / HUMAN ACTIVITY RECOGNITION
            </div>

            <div class="hero-title">
                THE CRIMSON
                <span>ENGINE.</span>
            </div>

            <div class="hero-copy">
                Transforming human motion signals into actionable
                activity intelligence. SmartMove processes a
                561-dimensional feature vector through a trained
                Support Vector Machine to recognize human movement
                patterns across six activity classes.
            </div>

            <div class="hero-footer">
                <div class="hero-chip">01 / INPUT</div>
                <div class="hero-chip">02 / ANALYZE</div>
                <div class="hero-chip">03 / CLASSIFY</div>
            </div>

        </div>
        """,
        unsafe_allow_html=True,
    )

with hero_right:

    st.components.v1.html(
        robot_art_html(),
        height=350,
        scrolling=False,
    )


# ============================================================
# SYSTEM METRICS
# ============================================================

st.markdown(
    f"""
    <div class="metrics">

        <div class="metric">
            <div class="metric-value">{CLASS_COUNT:02d}</div>
            <div class="metric-label">
                Recognized activity classes
            </div>
        </div>

        <div class="metric">
            <div class="metric-value">{FEATURE_COUNT}</div>
            <div class="metric-label">
                Motion input features
            </div>
        </div>

        <div class="metric">
            <div class="metric-value">SVM</div>
            <div class="metric-label">
                Trained classification engine
            </div>
        </div>

    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# OBSERVATION INPUT
# ============================================================

section_heading("01", "OBSERVATION INPUT")

input_column, details_column = st.columns(
    [1.15, 0.85],
    gap="large",
)

observation = None

with input_column:

    st.markdown(
        """
        <div class="panel">
            <div class="panel-index">
                INPUT / SOURCE
            </div>
            <div class="panel-title">
                Motion acquisition
            </div>
            <div class="panel-description">
                Select a pre-recorded motion observation or
                submit a feature CSV for classification.
                The input must respect the model's feature schema.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if input_type == "Pre-recorded observation":

        examples, labels = load_examples()

        selected_index = st.selectbox(
            "SELECT MOTION SAMPLE",
            range(len(examples)),
            format_func=lambda index: (
                f"OBSERVATION {index + 1:02d} / "
                f"{ACTIVITY_LABELS[int(labels.iloc[index])].upper()}"
            ),
        )

        observation = examples.iloc[[selected_index]]

        st.caption(
            "SOURCE: UCI HAR TRAINING DATASET"
        )

    else:

        uploaded_file = st.file_uploader(
            "UPLOAD FEATURE VECTOR CSV",
            type="csv",
            help=(
                f"Expected {FEATURE_COUNT} columns with "
                "the original feature names and order."
            ),
        )

        if uploaded_file is None:

            st.info(
                "AWAITING INPUT / Upload a valid feature CSV to proceed."
            )

        else:

            try:
                observation = pd.read_csv(uploaded_file)

            except (
                pd.errors.ParserError,
                UnicodeDecodeError,
            ) as error:

                st.error(
                    f"CSV reading failed: {error}"
                )


with details_column:

    st.markdown(
        """
        <div class="panel">
            <div class="panel-index">
                VALIDATION / SECURITY PROTOCOL
            </div>
            <div class="panel-title">
                Input integrity
            </div>
            <div class="panel-description">
                Every observation is checked for feature count,
                column identity, column order, numeric values
                and missing data before inference.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="panel">
            <div class="panel-index">
                OUTPUT / CLASSIFICATION MATRIX
            </div>
            <div class="panel-title">
                Activity recognition
            </div>
            <div class="panel-description">
                The trained SVM maps each validated feature
                vector to one of {CLASS_COUNT} recognized
                human activity classes.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# VALIDATION
# ============================================================

if observation is not None:

    try:

        observation = validate_observation(observation)

    except ValueError as error:

        st.error(str(error))
        st.stop()


# ============================================================
# CLASSIFICATION EXECUTION
# ============================================================

if observation is not None:

    section_heading("02", "ENGINE EXECUTION")

    st.markdown(
        """
        <div class="technical-note">
            STATUS / INPUT VALIDATED<br>
            PROTOCOL / FEATURE VECTOR ACCEPTED<br>
            ENGINE / SUPPORT VECTOR MACHINE<br>
            ACTION / READY FOR INFERENCE
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button(
        "EXECUTE CLASSIFICATION  →",
        width="stretch",
    ):

        if not MODEL_PATH.is_file():

            st.error(
                "Model not found. Run "
                "'python -m src.train' from the project root first."
            )

            st.stop()

        try:

            model = load_model()

            predictions = model.predict(
                observation[FEATURE_NAMES]
            )

        except Exception as error:

            st.error(
                f"Classification failed: {error}"
            )

            st.stop()

        output = pd.DataFrame(
            {
                "Observation": range(
                    1,
                    len(predictions) + 1,
                ),

                "Predicted Activity": [
                    ACTIVITY_LABELS[int(label)].upper()
                    for label in predictions
                ],
            }
        )

        # ----------------------------------------------------
        # RESULTS
        # ----------------------------------------------------

        section_heading("03", "CLASSIFICATION OUTPUT")

        if len(predictions) == 1:

            activity = ACTIVITY_LABELS[
                int(predictions[0])
            ].upper()

            st.markdown(
                f"""
                <div class="result-card">

                    <div class="result-index">
                        CLASSIFICATION COMPLETE / OBSERVATION 01
                    </div>

                    <div class="result-value">
                        {html.escape(activity)}
                    </div>

                    <div class="result-description">
                        The classification engine has identified
                        the movement pattern represented by the
                        submitted feature vector.
                    </div>

                </div>
                """,
                unsafe_allow_html=True,
            )

        else:

            st.markdown(
                f"""
                <div class="result-card">

                    <div class="result-index">
                        BATCH CLASSIFICATION / COMPLETE
                    </div>

                    <div class="result-value">
                        {len(predictions)} OBSERVATIONS
                    </div>

                    <div class="result-description">
                        All validated motion observations
                        have been processed by the trained SVM.
                    </div>

                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            """
            <div class="panel-index">
                OUTPUT MATRIX / PREDICTION RECORDS
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.dataframe(
            output,
            hide_index=True,
            width="stretch",
        )

        st.download_button(
            label="EXPORT CLASSIFICATION REPORT  ↓",

            data=output.to_csv(
                index=False
            ).encode("utf-8"),

            file_name="smartmove_predictions.csv",

            mime="text/csv",

            width="stretch",
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">

        <span>
            SMARTMOVE / THE CRIMSON ENGINE
        </span>

        <span>
            HUMAN ACTIVITY RECOGNITION / MACHINE LEARNING
        </span>

        <span>
            UCI HAR / SVM
        </span>

    </div>
    """,
    unsafe_allow_html=True,
)
