"""
app.py
------
FastAPI server for the Breast Cancer XAI demo.

Endpoints:
    GET  /                  -> redirects to /static/index.html
    GET  /api/results       -> returns the full results.json from training
    GET  /api/datasets      -> returns dataset summaries (names, features, ranges)
    POST /api/predict       -> live prediction + LIME explanation for a feature dict

Run from the project root:
    python app.py
or
    uvicorn app:app --reload --host 127.0.0.1 --port 8000

The frontend is served from frontend/static/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from pipeline import explain_instance

ROOT = Path(__file__).parent
RESULTS_DIR = ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"
RESULTS_PATH = RESULTS_DIR / "results.json"
FRONTEND_DIR = ROOT / "frontend" / "static"

app = FastAPI(title="BC-XAI", description="Explainable Breast Cancer Diagnosis", version="1.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)

# ============================================================================
# In-memory caches
# ============================================================================

_results: dict | None = None
_model_cache: dict[str, dict] = {}  # key: f"{ds_key}:{model_name}"


def _load_results() -> dict:
    global _results
    if _results is None:
        if not RESULTS_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail=f"results.json not found at {RESULTS_PATH}. Run `python train.py` first.",
            )
        with open(RESULTS_PATH) as f:
            _results = json.load(f)
    return _results


def _load_model(ds_key: str, model_name: str) -> dict:
    key = f"{ds_key}:{model_name}"
    if key not in _model_cache:
        path = MODELS_DIR / f"{ds_key}_{model_name.replace(' ', '_')}.joblib"
        if not path.exists():
            raise HTTPException(status_code=404, detail=f"Model not found: {path.name}")
        _model_cache[key] = joblib.load(path)
    return _model_cache[key]


# ============================================================================
# Models for /api/predict
# ============================================================================

class PredictRequest(BaseModel):
    dataset: str  # "wdbc" or "original"
    model: str    # one of: "Random Forest", "XGBoost", "Decision Tree", "SVM", "KNN", "Naive Bayes"
    features: dict[str, float]  # feature_name -> raw value


class Contribution(BaseModel):
    feature: str
    weight: float


class PredictResponse(BaseModel):
    predicted_class: str
    predicted_label: int
    probabilities: dict[str, float]
    contributions: list[Contribution]
    used_features: list[str]
    note: str


# ============================================================================
# Routes
# ============================================================================

@app.get("/")
def root():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/results")
def get_results():
    """Return the full training results JSON for the dashboard."""
    return _load_results()


@app.get("/api/datasets")
def get_datasets():
    """Return a compact summary of datasets — for the predictor form."""
    r = _load_results()
    out = {}
    for k, ds in r["datasets"].items():
        out[k] = {
            "name": ds["dataset_name"],
            "n_samples": ds["n_samples"],
            "n_features": ds["n_features"],
            "class_balance": ds["class_balance"],
            "feature_names": ds["feature_names"],
            "feature_ranges": ds["feature_ranges"],
            "models": list(ds["models"].keys()),
        }
    return out


@app.post("/api/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """Make a live prediction + LIME explanation given user-supplied feature values."""
    r = _load_results()
    if req.dataset not in r["datasets"]:
        raise HTTPException(status_code=400, detail=f"Unknown dataset: {req.dataset}")
    ds = r["datasets"][req.dataset]
    if req.model not in ds["models"]:
        raise HTTPException(status_code=400, detail=f"Unknown model: {req.model}")

    bundle = _load_model(req.dataset, req.model)
    model = bundle["model"]
    selected_features = bundle["selected_features"]
    full_feature_names = ds["feature_names"]
    scaler_mean = np.array(bundle["scaler_mean"])
    scaler_scale = np.array(bundle["scaler_scale"])
    feat_mask = np.array(bundle["feature_mask"], dtype=bool)
    X_train_sel = bundle["training_data_selected"]

    # Build the full raw feature vector — fill missing values with the per-feature median
    medians = ds["feature_ranges"]["median"]
    raw = np.zeros(len(full_feature_names), dtype=float)
    for i, fname in enumerate(full_feature_names):
        raw[i] = req.features.get(fname, medians[i])

    # Standardise then mask down to the GA-selected feature subset
    standardised = (raw - scaler_mean) / scaler_scale
    x_sel = standardised[feat_mask]

    # LIME explanation on the live point
    try:
        exp = explain_instance(
            model, X_train_sel, x_sel, selected_features,
            num_features=min(10, len(selected_features)), num_samples=1500,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"LIME failed: {e}")

    return PredictResponse(
        predicted_class=exp["predicted_class"],
        predicted_label=exp["predicted_label"],
        probabilities=exp["probabilities"],
        contributions=[Contribution(feature=c["feature"], weight=c["weight"]) for c in exp["contributions"]],
        used_features=selected_features,
        note=f"Used GA-selected feature subset ({len(selected_features)}/{len(full_feature_names)} features). LIME computed on a fresh local surrogate.",
    )


# ============================================================================
# Static frontend
# ============================================================================

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    print(f"\n  Open http://127.0.0.1:8000  in a browser\n")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")
