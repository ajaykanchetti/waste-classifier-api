"""
predict.py
Quick CLI sanity check: run inference on a single image before wiring
up the full API.

Usage:
    python src/predict.py --image path/to/image.jpg --model_path saved_models/best_model.pth
"""

import argparse
import json
import os

import torch
from PIL import Image

from dataset import get_transforms
from train import build_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--model_path", default="saved_models/best_model.pth")
    parser.add_argument("--output_dir", default="saved_models")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(os.path.join(args.output_dir, "class_names.json")) as f:
        class_names = json.load(f)

    model = build_model(num_classes=len(class_names), freeze_backbone=False)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device)
    model.eval()

    _, val_transform = get_transforms()
    image = Image.open(args.image).convert("RGB")
    tensor = val_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1).squeeze(0).cpu().numpy()

    pred_idx = probs.argmax()
    print(f"Predicted class: {class_names[pred_idx]} ({probs[pred_idx]:.4f})")
    for name, p in sorted(zip(class_names, probs), key=lambda x: -x[1]):
        print(f"  {name:12s} {p:.4f}")


if __name__ == "__main__":
    main()
