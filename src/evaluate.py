"""
evaluate.py
Proper model evaluation beyond raw accuracy: confusion matrix +
per-class precision/recall/F1. This is what backs up any accuracy
claim on a resume and is the natural jumping-off point for interview
questions about class imbalance and error analysis.

Usage:
    python src/evaluate.py --data_dir data --model_path saved_models/best_model.pth
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, classification_report

from dataset import get_dataloaders
from train import build_model


def plot_confusion_matrix(cm, class_names, out_path):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")

    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"Confusion matrix saved to {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--model_path", default="saved_models/best_model.pth")
    parser.add_argument("--output_dir", default="saved_models")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(os.path.join(args.output_dir, "class_names.json")) as f:
        class_names = json.load(f)

    _, val_loader, _ = get_dataloaders(args.data_dir, batch_size=32)

    model = build_model(num_classes=len(class_names), freeze_backbone=False)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device)
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    acc = (all_preds == all_labels).mean()
    print(f"\nOverall accuracy: {acc:.4f}\n")

    print(classification_report(all_labels, all_preds, target_names=class_names))

    cm = confusion_matrix(all_labels, all_preds)
    plot_confusion_matrix(cm, class_names, os.path.join(args.output_dir, "confusion_matrix.png"))


if __name__ == "__main__":
    main()
