"""
train.py
Transfer learning on EfficientNet-B0.

Two-phase strategy:
  Phase 1 (feature extraction): freeze the pretrained backbone, train only
           the new classifier head. Fast, prevents destroying pretrained
           features early with large gradients.
  Phase 2 (fine-tuning): unfreeze the last few blocks of the backbone and
           continue training at a lower learning rate, so the model can
           adapt its higher-level features to the new task without
           catastrophically forgetting everything.

Checkpoint behaviour:
  - After EVERY epoch, saves saved_models/last_checkpoint.pth containing
    epoch, model_state_dict, best_state_dict, best_val_acc, and history.
    This means training can be safely Ctrl+C'd and resumed.
  - Pass --resume to load last_checkpoint.pth on startup and pick up
    exactly where training left off (including the phase transition).

Usage:
    # Start from scratch
    python src/train.py --data_dir data --epochs 15 --batch_size 32 --lr 1e-3

    # Resume an interrupted run
    python src/train.py --data_dir data --epochs 15 --batch_size 32 --lr 1e-3 --resume
"""

import argparse
import copy
import json
import os
import time

import torch
import torch.nn as nn
from torch.optim import Adam
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from tqdm import tqdm

from dataset import get_dataloaders


def build_model(num_classes, freeze_backbone=True, pretrained=True):
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    # Replace the classifier head for our number of classes
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),                     # helps prevent overfitting
        nn.Linear(in_features, num_classes),
    )
    return model


def unfreeze_last_blocks(model, num_blocks=2):
    """Unfreeze the last `num_blocks` feature blocks for fine-tuning."""
    blocks = list(model.features.children())
    for block in blocks[-num_blocks:]:
        for param in block.parameters():
            param.requires_grad = True


def run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train() if train else model.eval()
    running_loss, running_correct, total = 0.0, 0, 0

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for images, labels in tqdm(loader, leave=False):
            images, labels = images.to(device), labels.to(device)

            if train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            if train:
                loss.backward()
                optimizer.step()

            running_loss += loss.item() * images.size(0)
            running_correct += (outputs.argmax(1) == labels).sum().item()
            total += images.size(0)

    return running_loss / total, running_correct / total


def save_checkpoint(path, epoch, model, best_state, best_val_acc, history):
    """Save a resumable checkpoint after each epoch."""
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "best_state_dict": best_state,
        "best_val_acc": best_val_acc,
        "history": history,
    }, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--finetune_after", type=int, default=5,
                         help="epoch at which to unfreeze last blocks and lower LR")
    parser.add_argument("--output_dir", default="saved_models")
    parser.add_argument("--resume", action="store_true",
                         help="Resume from saved_models/last_checkpoint.pth if it exists")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    checkpoint_path = os.path.join(args.output_dir, "last_checkpoint.pth")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, class_names = get_dataloaders(
        args.data_dir, batch_size=args.batch_size
    )
    print(f"Classes: {class_names}")

    # Always build the model with backbone initially frozen; resume will
    # re-apply unfreeze if we're past the phase-transition epoch.
    model = build_model(num_classes=len(class_names), freeze_backbone=True).to(device)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_state = copy.deepcopy(model.state_dict())
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    start_epoch = 1  # will be overwritten if resuming

    # ── Resume logic ────────────────────────────────────────────────────────
    if args.resume and os.path.isfile(checkpoint_path):
        print(f">> Resuming from checkpoint: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        best_state = ckpt["best_state_dict"]
        best_val_acc = ckpt["best_val_acc"]
        history = ckpt["history"]
        start_epoch = ckpt["epoch"] + 1  # next epoch to run

        # Re-apply the phase transition if we already passed it
        if start_epoch > args.finetune_after:
            print(">> Re-applying fine-tuning phase (unfreeze last blocks)")
            unfreeze_last_blocks(model, num_blocks=2)
            optimizer = Adam(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=args.lr * 0.1,
            )
        else:
            optimizer = Adam(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=args.lr,
            )
        print(f">> Resuming from epoch {start_epoch} "
              f"(best_val_acc so far: {best_val_acc:.4f})")
    elif args.resume:
        print(f">> --resume requested but no checkpoint found at {checkpoint_path}. "
              "Starting from scratch.")
        optimizer = Adam(
            filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr
        )
    else:
        optimizer = Adam(
            filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr
        )
    # ────────────────────────────────────────────────────────────────────────

    for epoch in range(start_epoch, args.epochs + 1):
        start = time.time()

        # Phase transition: unfreeze deeper layers partway through
        if epoch == args.finetune_after:
            print(">> Unfreezing last blocks for fine-tuning, lowering LR")
            unfreeze_last_blocks(model, num_blocks=2)
            optimizer = Adam(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=args.lr * 0.1,
            )

        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device, train=True
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, optimizer, device, train=False
        )

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        elapsed = time.time() - start
        print(f"Epoch {epoch}/{args.epochs} [{elapsed:.1f}s] "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())
            print(f"  -> New best val_acc={best_val_acc:.4f}, checkpoint saved")

        # ── Per-epoch checkpoint (safe to Ctrl+C after this line) ───────────
        save_checkpoint(
            checkpoint_path, epoch, model, best_state, best_val_acc, history
        )
        # ────────────────────────────────────────────────────────────────────

    # Save best model + metadata needed by the API at inference time
    model_path = os.path.join(args.output_dir, "best_model.pth")
    torch.save(best_state, model_path)

    with open(os.path.join(args.output_dir, "class_names.json"), "w") as f:
        json.dump(class_names, f)

    with open(os.path.join(args.output_dir, "history.json"), "w") as f:
        json.dump(history, f)

    print(f"\nBest val accuracy: {best_val_acc:.4f}")
    print(f"Model saved to {model_path}")


if __name__ == "__main__":
    main()
