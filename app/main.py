"""
main.py
FastAPI server for Waste Sorting Classifier & Modern Web UI.
"""

import io
import os
from typing import List
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from app.model_loader import load_model, predict_image, get_model_status

STATIC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "static"))
SAMPLES_DIR = os.path.join(STATIC_DIR, "samples")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model on startup
    load_model()
    yield


app = FastAPI(
    title="EcoSort AI - Smart Waste Classification",
    description="Transfer-learning powered waste classifier for recycling and eco disposal guidance.",
    version="2.0.0",
    lifespan=lifespan,
)

# Enable CORS for web and mobile frontends
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static web interface assets if directory exists
if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", response_class=FileResponse)
def serve_ui():
    """Serves the modern web app interface at root URL."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return JSONResponse({
        "status": "ok",
        "message": "EcoSort Waste Classifier API is running.",
        "docs": "/docs"
    })


@app.get("/health")
def health():
    """Health check endpoint for container probes & monitoring."""
    status = get_model_status()
    return {
        "status": "healthy",
        "model_loaded": status["loaded"],
        "device": status["device"],
        "is_fallback": status["is_fallback"]
    }


@app.get("/api/info")
def api_info():
    """Returns application metadata, class names, and sample presets."""
    samples = []
    if os.path.exists(SAMPLES_DIR):
        samples = [
            {
                "id": f,
                "name": f.replace(".jpg", "").capitalize(),
                "url": f"/static/samples/{f}"
            }
            for f in os.listdir(SAMPLES_DIR) if f.endswith(".jpg")
        ]

    return {
        "app_name": "EcoSort AI Waste Classifier",
        "version": "2.0.0",
        "model_info": get_model_status(),
        "preset_samples": samples
    }


async def _process_upload(file: UploadFile):
    """Helper to validate and process an uploaded image file."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"File '{file.filename}' is not a valid image format."
        )

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
        image.load()  # verify image bytes
    except Exception:
        raise HTTPException(
            status_code=400,
            detail=f"Could not decode image file '{file.filename}'."
        )

    return predict_image(image)


@app.post("/predict")
@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    """Classify a single uploaded waste image."""
    result = await _process_upload(file)
    result["filename"] = file.filename
    return result


@app.post("/api/predict-batch")
async def predict_batch(files: List[UploadFile] = File(...)):
    """Classify multiple uploaded waste images in a single batch request."""
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")
    if len(files) > 20:
        raise HTTPException(status_code=400, detail="Maximum 20 files per batch request.")

    results = []
    for file in files:
        try:
            res = await _process_upload(file)
            res["filename"] = file.filename
            results.append(res)
        except HTTPException as he:
            results.append({
                "filename": file.filename,
                "error": he.detail
            })

    return {
        "total_files": len(files),
        "results": results
    }
