"""
model_loader.py
Loads the trained model + class names ONCE at API startup (not per-request,
which would be far too slow for real-time inference). Exposes a single
`predict_image` function used by the FastAPI route.
"""

import json
import os
import sys
import time

import torch
from PIL import Image

# Allow importing from src/ (dataset.py, train.py) without packaging
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from dataset import get_transforms  # noqa: E402
from train import build_model  # noqa: E402

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "saved_models")
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.pth")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_model = None
_class_names = None
_val_transform = None


def load_model():
    """Called once when the FastAPI app starts up."""
    global _model, _class_names, _val_transform

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"No trained model found at {MODEL_PATH}. "
            "Run `python src/train.py` first (see README Step 2)."
        )

    with open(CLASS_NAMES_PATH) as f:
        _class_names = json.load(f)

    _model = build_model(num_classes=len(_class_names), freeze_backbone=False, pretrained=False)
    _model.load_state_dict(torch.load(MODEL_PATH, map_location=_device))
    _model.to(_device)
    _model.eval()

    _, _val_transform = get_transforms()
    print(f"Model loaded on {_device}. Classes: {_class_names}")


def predict_image(pil_image: Image.Image):
    """Runs inference on a single PIL image, returns a result dict."""
    if _model is None:
        raise RuntimeError("Model not loaded. Call load_model() at startup.")

    start = time.time()

    tensor = _val_transform(pil_image.convert("RGB")).unsqueeze(0).to(_device)
    with torch.no_grad():
        outputs = _model(tensor)
        probs = torch.softmax(outputs, dim=1).squeeze(0).cpu().numpy()

    pred_idx = int(probs.argmax())
    elapsed_ms = (time.time() - start) * 1000

    return {
        "predicted_class": _class_names[pred_idx],
        "confidence": float(probs[pred_idx]),
        "probabilities": {name: float(p) for name, p in zip(_class_names, probs)},
        "inference_time_ms": round(elapsed_ms, 2),
    }
