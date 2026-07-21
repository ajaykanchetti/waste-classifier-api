# ♻️ Waste Classifier API

An end-to-end computer vision REST API that classifies recycling waste into 6 categories (**cardboard**, **glass**, **metal**, **paper**, **plastic**, **trash**) using PyTorch transfer learning on **EfficientNet-B0**, served with **FastAPI** and containerized with **Docker**.

---

## 🚀 Features

- **EfficientNet-B0 Backbone:** 88.7% validation accuracy using a two-phase transfer learning approach (feature extraction + fine-tuning).
- **Resumable Epoch Training:** Saves state checkpoints after every epoch to prevent progress loss.
- **Low Latency REST API:** High-throughput FastAPI service with model preloading for real-time inference (~240ms on CPU).
- **Containerized Deployment:** Ready for cloud hosting on Render.com via Docker.

---

## 📊 Model Performance

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| **cardboard** | 0.99 | 0.93 | 0.95 | 80 |
| **glass** | 0.91 | 0.90 | 0.90 | 100 |
| **metal** | 0.84 | 0.90 | 0.87 | 82 |
| **paper** | 0.91 | 0.91 | 0.91 | 118 |
| **plastic** | 0.87 | 0.88 | 0.87 | 96 |
| **trash** | 0.63 | 0.63 | 0.63 | 27 |
| **Overall Accuracy** | | | **88.7%** | **503** |

---

## 🛠️ API Quickstart

### Run locally with Uvicorn:
```bash
python -m uvicorn app.main:app --port 8000
```

### Health Check:
```bash
curl http://127.0.0.1:8000/health
```

### Predict Image Class:
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
     -F "file=@data/val/plastic/plastic10.jpg"
```

#### Sample JSON Response:
```json
{
  "predicted_class": "plastic",
  "confidence": 0.8777,
  "probabilities": {
    "cardboard": 0.0002,
    "glass": 0.0702,
    "metal": 0.0171,
    "paper": 0.0074,
    "plastic": 0.8777,
    "trash": 0.0274
  },
  "inference_time_ms": 243.29
}
```

---

## 🐳 Running with Docker

```bash
docker build -t waste-classifier-api .
docker run -p 8000:8000 waste-classifier-api
```

---

## 📁 Repository Structure

```
waste-classifier-api/
├── app/
│   ├── main.py          # FastAPI endpoints & lifespan context
│   └── model_loader.py  # Preloads PyTorch model & runs inference
├── saved_models/
│   ├── best_model.pth   # Trained EfficientNet-B0 weights (~15 MB)
│   ├── class_names.json # Class label mapping
│   ├── history.json     # Train/Val accuracy/loss history
│   └── confusion_matrix.png
├── src/
│   ├── dataset.py       # DataLoaders & ImageNet normalization
│   ├── train.py         # 2-Phase training loop with resume support
│   ├── evaluate.py      # Classification report & confusion matrix
│   └── predict.py       # CLI inference script
├── Dockerfile           # Production container build definition
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md
```
