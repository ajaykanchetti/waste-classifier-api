"""
split_dataset.py
Most raw datasets (like TrashNet) come as a flat folder per class, with no
train/val split. This script takes that and creates the
data/train/<class>/ and data/val/<class>/ structure the rest of the
project expects.

Before running, your raw download should look like:

    raw_data/
        cardboard/*.jpg
        glass/*.jpg
        metal/*.jpg
        paper/*.jpg
        plastic/*.jpg
        trash/*.jpg

Usage:
    python src/split_dataset.py --raw_dir raw_data --output_dir data --val_split 0.2
"""

import argparse
import os
import random
import shutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", required=True, help="folder containing one subfolder per class")
    parser.add_argument("--output_dir", default="data")
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    class_names = sorted([
        d for d in os.listdir(args.raw_dir)
        if os.path.isdir(os.path.join(args.raw_dir, d))
    ])
    if not class_names:
        raise SystemExit(f"No class subfolders found in {args.raw_dir}")

    print(f"Found classes: {class_names}")

    for split in ["train", "val"]:
        for cls in class_names:
            os.makedirs(os.path.join(args.output_dir, split, cls), exist_ok=True)

    total_train, total_val = 0, 0
    for cls in class_names:
        cls_dir = os.path.join(args.raw_dir, cls)
        images = [f for f in os.listdir(cls_dir)
                  if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        random.shuffle(images)

        n_val = max(1, int(len(images) * args.val_split))
        val_images = images[:n_val]
        train_images = images[n_val:]

        for fname in train_images:
            shutil.copy2(
                os.path.join(cls_dir, fname),
                os.path.join(args.output_dir, "train", cls, fname),
            )
        for fname in val_images:
            shutil.copy2(
                os.path.join(cls_dir, fname),
                os.path.join(args.output_dir, "val", cls, fname),
            )

        total_train += len(train_images)
        total_val += len(val_images)
        print(f"  {cls}: {len(train_images)} train / {len(val_images)} val")

    print(f"\nDone. {total_train} train images, {total_val} val images written to {args.output_dir}/")


if __name__ == "__main__":
    main()
