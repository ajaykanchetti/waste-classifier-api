"""
download_hf_dataset.py
Downloads garythung/trashnet from Hugging Face and writes it out
as raw_data/<class_name>/*.jpg
"""
import argparse, os
from datasets import load_dataset

parser = argparse.ArgumentParser()
parser.add_argument("--repo_id", default="garythung/trashnet")
parser.add_argument("--output_dir", default="raw_data")
parser.add_argument("--split", default="train")
args = parser.parse_args()

print(f"Downloading {args.repo_id} ({args.split} split)... ~3.7 GB, may take a while.")
dataset = load_dataset(args.repo_id, split=args.split)
label_feature = dataset.features["label"]
counts = {}

for i, example in enumerate(dataset):
    image = example["image"]
    class_name = label_feature.int2str(example["label"])
    class_dir = os.path.join(args.output_dir, class_name)
    os.makedirs(class_dir, exist_ok=True)
    counts[class_name] = counts.get(class_name, 0) + 1
    out_path = os.path.join(class_dir, f"{class_name}_{counts[class_name]:04d}.jpg")
    if image.mode != "RGB":
        image = image.convert("RGB")
    image.save(out_path, "JPEG")
    if (i + 1) % 500 == 0:
        print(f"  ...{i + 1}/{len(dataset)} images written")

print("\nDone. Images per class:")
for name, count in sorted(counts.items()):
    print(f"  {name}: {count}")