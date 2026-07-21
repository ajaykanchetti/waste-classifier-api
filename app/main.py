"""
main.py
FastAPI app that serves the trained waste classifier as a REST API.

Run locally:
    uvicorn app.main:app --reload --port 8000

Test:
    curl http://127.0.0.1:8000/health
    curl -X POST "http://127.0.0.1:8000/predict" -F "file=@image.jpg"
"""

import io
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from app.model_loader import load_model, predict_image


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at startup, keep it in memory for the process lifetime.
    load_model()
    yield
    # (optional teardown would go here)


app = FastAPI(
    title="Waste Sorting Classifier API",
    description="EfficientNet-B0 transfer-learning model for recycling waste classification.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def root():
    return {"status": "ok", "message": "Waste classifier API is running. See /docs for usage."}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Could not read image file.")

    result = predict_image(image)
    return result
