"""
test_api.py
Automated pytest suite for the EcoSort Waste Classifier API & UI.
Run with:
    pytest tests/test_api.py
"""

import io
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

client = TestClient(app)


def _create_dummy_image_bytes():
    """Generates a small test JPEG image in memory."""
    img = Image.new("RGB", (224, 224), color=(0, 128, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    buf.seek(0)
    return buf.getvalue()


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "model_loaded" in data


def test_root_ui():
    response = client.get("/")
    assert response.status_code == 200


def test_api_info():
    response = client.get("/api/info")
    assert response.status_code == 200
    data = response.json()
    assert "app_name" in data
    assert "model_info" in data
    assert "preset_samples" in data


def test_predict_rejects_non_image():
    response = client.post(
        "/predict",
        files={"file": ("test.txt", b"not an image", "text/plain")},
    )
    assert response.status_code == 400


def test_predict_valid_image():
    img_bytes = _create_dummy_image_bytes()
    response = client.post(
        "/predict",
        files={"file": ("test_bottle.jpg", img_bytes, "image/jpeg")},
    )
    assert response.status_code == 200
    data = response.json()
    assert "predicted_class" in data
    assert "confidence" in data
    assert "waste_info" in data
    assert "probability_breakdown" in data
    assert "inference_time_ms" in data


def test_predict_batch():
    img_bytes = _create_dummy_image_bytes()
    response = client.post(
        "/api/predict-batch",
        files=[
            ("files", ("img1.jpg", img_bytes, "image/jpeg")),
            ("files", ("img2.jpg", img_bytes, "image/jpeg")),
        ],
    )
    assert response.status_code == 200
    data = response.json()
    assert data["total_files"] == 2
    assert len(data["results"]) == 2
    assert "predicted_class" in data["results"][0]
