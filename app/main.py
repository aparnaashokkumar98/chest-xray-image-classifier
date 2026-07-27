"""
FastAPI service for the chest X-ray pneumonia classifier.

Endpoints:
  GET  /health   - liveness + model status check
  POST /predict   - upload an image, get back class + confidence + Grad-CAM overlay
  GET  /          - serves the test web UI (static/index.html)

Run locally:
  uvicorn app.main:app --reload

Run via Docker: see Dockerfile / docker-compose.yml in repo root.
"""
import logging
import os
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.inference import (
    array_to_base64_png,
    denormalize_for_display,
    load_image_from_bytes,
    overlay_heatmap,
    preprocess,
)
from app.model import CLASS_NAMES, GradCAM, get_gradcam_target_layer, load_model
from app.schemas import HealthResponse, PredictionResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("chest-xray-api")

MODEL_PATH = os.getenv("MODEL_PATH", "models/densenet121_chestxray.pth")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/jpg"}

_model = None
_device = None
_gradcam = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _model, _device, _gradcam
    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        _model = load_model(MODEL_PATH, _device)
        _gradcam = GradCAM(_model, get_gradcam_target_layer(_model))
        logger.info(f"Model loaded from {MODEL_PATH} on {_device}")
    except FileNotFoundError as e:
        # Don't crash the whole service -- let /health report it clearly instead,
        # so the container starts and gives an actionable error rather than looping on crash.
        logger.error(str(e))
        _model = None
    yield
    # No explicit shutdown cleanup needed -- model/GPU memory is released on process exit.


app = FastAPI(
    title="Chest X-Ray Pneumonia Classifier API",
    description="Portfolio project: DenseNet121 transfer-learning classifier with Grad-CAM "
    "explainability. Not a medical device.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # portfolio/demo scope; restrict this in a real deployment
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok" if _model is not None else "model_not_loaded",
        model_loaded=_model is not None,
        device=str(_device),
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail=f"Model not loaded. Expected checkpoint at '{MODEL_PATH}'. "
            "Train the model first (see notebooks/) or mount a checkpoint into the container.",
        )

    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{file.content_type}'. Upload a JPEG or PNG image.",
        )

    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (max 10 MB).")

    try:
        img = load_image_from_bytes(raw)
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read image file. Is it corrupted?")

    input_tensor = preprocess(img, _device)
    cam, class_idx, probs = _gradcam.generate(input_tensor)

    base_rgb = denormalize_for_display(img)
    overlay = overlay_heatmap(base_rgb, cam)
    overlay_b64 = array_to_base64_png(overlay)

    prob_map = {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}

    return PredictionResponse(
        predicted_class=CLASS_NAMES[class_idx],
        confidence=float(probs[class_idx]),
        probabilities=prob_map,
        gradcam_overlay_base64=overlay_b64,
    )


# Serve the test web UI. Mounted last so it doesn't shadow the API routes above.
app.mount("/", StaticFiles(directory="static", html=True), name="static")
