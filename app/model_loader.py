"""
model_loader.py
Loads the trained model + class names ONCE at API startup.
Exposes `load_model`, `predict_image`, and model status details.
"""

import json
import os
import sys
import time
from typing import Dict, Any, List

import torch
from PIL import Image

# Ensure src/ directory is importable
SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from dataset import get_transforms  # noqa: E402
from train import build_model  # noqa: E402
from app.waste_info import get_waste_info  # noqa: E402

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "saved_models"))
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")

DEFAULT_CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_model = None
_class_names: List[str] = DEFAULT_CLASSES
_val_transform = None
_using_fallback = False


def load_model():
    """Loads the model at API startup with graceful fallback if weights are missing."""
    global _model, _class_names, _val_transform, _using_fallback

    # Load class names if present
    if os.path.exists(CLASS_NAMES_PATH):
        try:
            with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
                _class_names = json.load(f)
        except Exception as e:
            print(f"[Warning] Failed to load {CLASS_NAMES_PATH}: {e}. Using default classes.")
            _class_names = DEFAULT_CLASSES
    else:
        _class_names = DEFAULT_CLASSES

    # Load trained model weights if present, else fallback to pretrained backbone
    if os.path.exists(MODEL_PATH):
        try:
            _model = build_model(num_classes=len(_class_names), freeze_backbone=False, pretrained=False)
            _model.load_state_dict(torch.load(MODEL_PATH, map_location=_device))
            _using_fallback = False
            print(f"Loaded custom trained model from {MODEL_PATH}")
        except Exception as e:
            print(f"[Warning] Could not load checkpoint from {MODEL_PATH}: {e}. Falling back to ImageNet pretrained model.")
            _model = build_model(num_classes=len(_class_names), freeze_backbone=True, pretrained=True)
            _using_fallback = True
    else:
        print(f"[Notice] {MODEL_PATH} not found. Initializing pretrained EfficientNet-B0 fallback model.")
        _model = build_model(num_classes=len(_class_names), freeze_backbone=True, pretrained=True)
        _using_fallback = True

    _model.to(_device)
    _model.eval()

    _, _val_transform = get_transforms()
    print(f"Model ready on {_device}. Classes: {_class_names}")


def get_model_status() -> Dict[str, Any]:
    """Returns current model status metadata."""
    return {
        "loaded": _model is not None,
        "device": str(_device),
        "class_names": _class_names,
        "is_fallback": _using_fallback,
        "model_architecture": "EfficientNet-B0"
    }


def predict_image(pil_image: Image.Image) -> Dict[str, Any]:
    """Runs inference on a single PIL Image, returning top label, probabilities, eco tips & latency."""
    if _model is None:
        load_model()

    start_time = time.time()

    tensor = _val_transform(pil_image.convert("RGB")).unsqueeze(0).to(_device)
    with torch.no_grad():
        outputs = _model(tensor)
        probs = torch.softmax(outputs, dim=1).squeeze(0).cpu().numpy()

    pred_idx = int(probs.argmax())
    predicted_class = _class_names[pred_idx]
    confidence = float(probs[pred_idx])
    elapsed_ms = (time.time() - start_time) * 1000

    # Build structured probability list sorted by confidence
    prob_list = [
        {
            "class_name": name,
            "display_name": name.capitalize(),
            "probability": float(p),
            "percentage": round(float(p) * 100, 1),
        }
        for name, p in zip(_class_names, probs)
    ]
    prob_list.sort(key=lambda x: x["probability"], reverse=True)

    waste_info = get_waste_info(predicted_class)

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "confidence_percentage": round(confidence * 100, 1),
        "waste_info": waste_info,
        "probabilities": {item["class_name"]: item["probability"] for item in prob_list},
        "probability_breakdown": prob_list,
        "inference_time_ms": round(elapsed_ms, 2),
        "is_fallback": _using_fallback
    }
