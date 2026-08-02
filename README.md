# ♻️ EcoSort AI — Smart Waste Sorting & Recycling Classifier

> 🌐 **Live Web Application Demo**: [https://waste-classifier-api-ogic.onrender.com](https://waste-classifier-api-ogic.onrender.com)

EcoSort AI is an end-to-end computer vision application powered by **PyTorch EfficientNet-B0 transfer learning** and **FastAPI**. It classifies waste images into 6 categories (*cardboard, glass, metal, paper, plastic, trash*) and provides real-time recycling bin colors, disposal steps, and environmental tips.

---

## ✨ Features

- 🌐 **Live Online Demo**: Deployed on Render at [https://waste-classifier-api-ogic.onrender.com](https://waste-classifier-api-ogic.onrender.com).
- 🎨 **Modern Web Application UI**: Built-in glassmorphism dashboard served directly at `/`.
- 📷 **Multiple Input Modes**: Drag & drop image files, browse local photos, or stream directly from your live webcam.
- ⚡ **1-Click Preset Samples**: Includes pre-loaded test images for instant testing without searching for photos.
- 📊 **Confidence & Probability Breakdown**: Visual animated progress bars for all 6 target classes.
- ♻️ **Recycling Guidance**: Bin color indicators, step-by-step cleaning instructions, and environmental impact tips.
- 📁 **Batch Processing**: Upload up to 20 images simultaneously for bulk classification.
- 🛡️ **Robust Model Fallback**: Graceful startup with pretrained EfficientNet-B0 weights if custom checkpoints are absent.
- 🔌 **REST API & CORS**: Full OpenAPI documentation at `/docs` with cross-origin support.

---

## 🚀 Quick Start (Local Run)

### 1. Install Dependencies

Ensure Python 3.10+ is installed, then run:

```bash
pip install -r requirements.txt
```

### 2. Launch Application

Launch the application locally with a single command:

```bash
python run.py
```

Open your browser and navigate to:
- 🌐 **Web Dashboard UI**: [http://127.0.0.1:8000/](http://127.0.0.1:8000/)
- 📚 **Swagger API Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 🏋️ Model Training (Optional)

To train or fine-tune the EfficientNet-B0 model on your own waste dataset:

1. Arrange your images into the standard directory structure:
   ```text
   data/
   ├── train/
   │   ├── cardboard/
   │   ├── glass/
   │   ├── metal/
   │   ├── paper/
   │   ├── plastic/
   │   └── trash/
   └── val/
       └── ...
   ```
2. Start training:
   ```bash
   python src/train.py --data_dir data --epochs 15 --batch_size 32
   ```

---

## 🧪 Running Tests

Run the unit test suite:

```bash
python -m pytest tests/test_api.py
```

---

## 📂 Project Structure

```text
waste-classifier-api/
├── app/
│   ├── main.py              # FastAPI server & static routing
│   ├── model_loader.py      # PyTorch model loader & inference engine
│   ├── waste_info.py        # Recycling guidelines & metadata dictionary
│   └── static/
│       ├── index.html       # Web Dashboard HTML structure
│       ├── style.css        # Glassmorphism dark mode CSS design system
│       ├── app.js           # Interactive UI logic & webcam stream
│       └── samples/         # Preset test sample images
├── saved_models/
│   ├── best_model.pth       # Trained PyTorch EfficientNet weights
│   └── class_names.json     # Waste target classes JSON
├── src/
│   ├── dataset.py           # PyTorch ImageFolder transforms & DataLoaders
│   ├── train.py             # 2-Phase transfer learning training script
│   └── predict.py           # CLI prediction utility
├── tests/
│   └── test_api.py          # Pytest API test suite
├── run.py                   # Application entrypoint launcher
├── requirements.txt         # Dependencies
└── README.md                # Documentation
```
