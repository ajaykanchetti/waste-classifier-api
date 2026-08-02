"""
dataset.py
Builds train/val DataLoaders from an ImageFolder-style directory:

    data/
        train/<class_name>/*.jpg
        val/<class_name>/*.jpg

Handles data augmentation for the training split (to reduce overfitting)
and plain resizing/normalization for the validation split.
"""

import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

IMG_SIZE = 224  # standard input size for EfficientNet-B0

# ImageNet mean/std — required since we use ImageNet-pretrained weights
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms():
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    return train_transform, val_transform


def get_dataloaders(data_dir, batch_size=32, num_workers=0):
    train_transform, val_transform = get_transforms()

    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")

    if not os.path.isdir(train_dir) or not os.path.isdir(val_dir):
        raise FileNotFoundError(
            f"Expected '{train_dir}' and '{val_dir}' to exist. "
            "See README Step 1 for how to arrange the dataset."
        )

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )

    class_names = train_dataset.classes  # alphabetical order, index = label id
    return train_loader, val_loader, class_names
