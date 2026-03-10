"""
app.py
======
FastAPI application for the Wafer Yield Optimization system.

Endpoints:
    POST /predict   — Accept sensor data JSON, return failure probability,
                      binary prediction (Pass/Fail), and top contributing
                      features for Fail predictions.
    GET  /metrics   — Aggregate prediction statistics formatted for BI tools.
    GET  /health    — Health check.
"""

import os
import sys
import time
import logging
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from typing import Optional

import numpy as np
import pandas as pd
import joblib
from scipy import stats as sp_stats

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(BASE_DIR, "models")

FAIL_THRESHOLD = 0.40  # Probability threshold for Fail (tuned for recall)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Global State
# ---------------------------------------------------------------------------
class AppState:
    """Container for loaded model artifacts and metrics accumulator."""
    model = None
    model_name: str = ""
    preprocessor: dict = {}
    feature_names: list = []

    # Metrics accumulator
    total_predictions: int = 0
    total_pass: int = 0
    total_fail: int = 0
    prob_sum: float = 0.0
    start_time: Optional[datetime] = None

    @classmethod
    def reset_metrics(cls):
        cls.total_predictions = 0
        cls.total_pass = 0
        cls.total_fail = 0
        cls.prob_sum = 0.0


state = AppState()


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------
def load_artifacts():
    """Load the trained model and preprocessing pipeline."""
    # Model
    model_path = os.path.join(MODELS_DIR, "best_model.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Run train_model.py first.")
    model_data = joblib.load(model_path)
    state.model = model_data["model"]
    state.model_name = model_data["name"]
    logger.info(f"Loaded model: {state.model_name}")

    # Preprocessor
    prep_path = os.path.join(MODELS_DIR, "preprocessor.pkl")
    if not os.path.exists(prep_path):
        raise FileNotFoundError(f"Preprocessor not found at {prep_path}. Run train_model.py first.")
    state.preprocessor = joblib.load(prep_path)
    state.feature_names = state.preprocessor.get("all_feature_names", [])
    logger.info(f"Loaded preprocessor with {len(state.feature_names)} features")

    state.start_time = datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Inference Pipeline
# ---------------------------------------------------------------------------
def preprocess_single_sample(sensor_data: dict) -> np.ndarray:
    """
    Apply the saved preprocessing pipeline to a single sample of raw sensor data.

    Expected input: dict mapping sensor column names (e.g. "0", "1", ...) to values.
    Returns a (1, n_features) numpy array ready for model.predict().
    """
    prep = state.preprocessor

    # --- 1. Build a DataFrame matching original columns ---
    remaining_cols = prep["remaining_columns"]
    row = {}
    for col in remaining_cols:
        row[col] = sensor_data.get(col, np.nan)
    df_row = pd.DataFrame([row], columns=remaining_cols)

    # --- 2. Impute ---
    X_imp = prep["imputer"].transform(df_row)

    # --- 3. Variance filter ---
    X_var = prep["var_selector"].transform(X_imp)

    # --- 4. Row statistics ---
    row_mean = np.nanmean(X_var, axis=1, keepdims=True)
    row_std = np.nanstd(X_var, axis=1, keepdims=True)
    row_min = np.nanmin(X_var, axis=1, keepdims=True)
    row_max = np.nanmax(X_var, axis=1, keepdims=True)
    row_skew = sp_stats.skew(X_var, axis=1, nan_policy="omit").reshape(-1, 1)
    row_stats = np.hstack([row_mean, row_std, row_min, row_max, row_skew])

    # --- 5. Interaction features ---
    kept_names = prep["kept_feature_names"]
    interaction_names = prep["interaction_names"]

    interaction_cols = []
    # Reproduce the same interaction logic from training
    # Parse the names to get feature pairs
    for name in interaction_names:
        if "_x_" in name:
            parts = name.split("_x_")
            a_name, b_name = parts[0], parts[1]
            a_idx = kept_names.index(a_name) if a_name in kept_names else None
            b_idx = kept_names.index(b_name) if b_name in kept_names else None
            if a_idx is not None and b_idx is not None:
                interaction_cols.append(
                    (X_var[0, a_idx] * X_var[0, b_idx]).reshape(1, 1)
                )
            else:
                interaction_cols.append(np.array([[0.0]]))
        elif "_div_" in name:
            parts = name.split("_div_")
            a_name, b_name = parts[0], parts[1]
            a_idx = kept_names.index(a_name) if a_name in kept_names else None
            b_idx = kept_names.index(b_name) if b_name in kept_names else None
            if a_idx is not None and b_idx is not None:
                denom = X_var[0, b_idx] if X_var[0, b_idx] != 0 else 1e-8
                interaction_cols.append(
                    (X_var[0, a_idx] / denom).reshape(1, 1)
                )
            else:
                interaction_cols.append(np.array([[0.0]]))

    if interaction_cols:
        interactions = np.hstack(interaction_cols)
    else:
        interactions = np.empty((1, 0))

    # --- 6. PCA ---
    X_pca_in = prep["pre_pca_scaler"].transform(X_var)
    X_pca = prep["pca"].transform(X_pca_in)

    # --- 7. Combine ---
    X_combined = np.hstack([X_var, row_stats, interactions, X_pca])

    # --- 8. Final scaling ---
    X_scaled = prep["final_scaler"].transform(X_combined)

    return X_scaled


def get_top_features(X_scaled: np.ndarray, n: int = 5) -> list[dict]:
    """
    Return the top N features by absolute value contribution
    (using model feature importances as proxy).
    """
    if not hasattr(state.model, "feature_importances_"):
        return []

    importances = state.model.feature_importances_
    feature_names = state.feature_names

    # Weight each feature by importance * absolute value
    weighted = importances * np.abs(X_scaled[0])
    top_idx = np.argsort(weighted)[::-1][:n]

    return [
        {
            "feature": feature_names[i] if i < len(feature_names) else f"feature_{i}",
            "importance": round(float(importances[i]), 6),
            "value": round(float(X_scaled[0, i]), 4),
        }
        for i in top_idx
    ]


# ---------------------------------------------------------------------------
# Pydantic Models
# ---------------------------------------------------------------------------
class SensorInput(BaseModel):
    """
    Input schema for POST /predict.
    `sensors` is a dict mapping sensor column names to numeric values.
    Example: {"0": 3030.93, "1": 2564.0, "2": 2187.73, ...}
    """
    sensors: dict[str, float | int | None] = Field(
        ...,
        description="Mapping of sensor column names to readings. "
                    "Missing values can be null.",
    )

class PredictionResponse(BaseModel):
    prediction: str = Field(..., description="Pass or Fail")
    fail_probability: float = Field(..., description="Probability of failure (0-1)")
    threshold: float = Field(..., description="Classification threshold used")
    top_contributing_features: list[dict] = Field(
        default=[],
        description="Top features contributing to this prediction",
    )
    model: str = Field(..., description="Name of the model used")
    inference_time_ms: float = Field(..., description="Inference latency in milliseconds")

class MetricsResponse(BaseModel):
    total_predictions: int
    total_pass: int
    total_fail: int
    fail_rate: float
    average_fail_probability: float
    model_name: str
    uptime_seconds: float
    timestamp: str


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifacts on startup."""
    load_artifacts()
    yield

app = FastAPI(
    title="Wafer Yield Optimization & Dispo Agent",
    description=(
        "Semiconductor defect prediction API. "
        "Detects manufacturing failures from sensor data using a tuned LightGBM model "
        "and provides feature-level explanations."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "model_loaded": state.model is not None,
        "model_name": state.model_name,
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(payload: SensorInput):
    """
    Predict wafer Pass/Fail from sensor readings.

    Accepts a JSON payload with sensor values and returns:
    - Binary prediction (Pass/Fail)
    - Failure probability
    - Top 5 contributing features (for Fail predictions)
    """
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    t0 = time.time()

    try:
        # Convert sensor keys to strings (column names are string numbers)
        sensor_data = {str(k): v for k, v in payload.sensors.items()}

        # Preprocess
        X_scaled = preprocess_single_sample(sensor_data)

        # Predict
        proba = state.model.predict_proba(X_scaled)[0, 1]
        prediction = "Fail" if proba >= FAIL_THRESHOLD else "Pass"

        # Top features for Fail
        top_features = get_top_features(X_scaled, n=5) if prediction == "Fail" else []

    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise HTTPException(status_code=422, detail=f"Prediction failed: {str(e)}")

    inference_ms = (time.time() - t0) * 1000

    # Update metrics
    state.total_predictions += 1
    state.prob_sum += proba
    if prediction == "Fail":
        state.total_fail += 1
    else:
        state.total_pass += 1

    return PredictionResponse(
        prediction=prediction,
        fail_probability=round(float(proba), 6),
        threshold=FAIL_THRESHOLD,
        top_contributing_features=top_features,
        model=state.model_name,
        inference_time_ms=round(inference_ms, 2),
    )


@app.get("/metrics", response_model=MetricsResponse)
async def metrics():
    """
    Aggregate prediction statistics formatted for BI tool ingestion
    (e.g. Power BI, Grafana).
    """
    total = state.total_predictions
    uptime = 0.0
    if state.start_time:
        uptime = (datetime.now(timezone.utc) - state.start_time).total_seconds()

    return MetricsResponse(
        total_predictions=total,
        total_pass=state.total_pass,
        total_fail=state.total_fail,
        fail_rate=round(state.total_fail / total, 4) if total > 0 else 0.0,
        average_fail_probability=round(state.prob_sum / total, 6) if total > 0 else 0.0,
        model_name=state.model_name,
        uptime_seconds=round(uptime, 1),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


@app.post("/metrics/reset")
async def reset_metrics():
    """Reset the accumulated prediction metrics."""
    state.reset_metrics()
    return {"status": "metrics reset"}
