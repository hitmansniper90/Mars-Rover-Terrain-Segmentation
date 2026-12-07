
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import albumentations as A

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from albumentations.pytorch import ToTensorV2


# ==========================================
# 1. Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

TRAIN_CSV = ROOT / "data/processed/train.csv"
VAL_CSV = ROOT / "data/processed/val.csv"

IMAGE_SIZE = 256
BATCH_SIZE = 4
NUM_WORKERS = 0

NUM_CLASSES = 4
IGNORE_INDEX = 255

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


# ==========================================
# 2. Transformations
# ==========================================

def get_train_transforms():

    return A.Compose([

        A.Resize(
            height=IMAGE_SIZE,
            width=IMAGE_SIZE,
            interpolation=cv2.INTER_LINEAR,
            mask_interpolation=cv2.INTER_NEAREST
        ),

        A.HorizontalFlip(p=0.5),

        A.Normalize(
            mean=MEAN,
            std=STD,
            max_pixel_value=255.0
        ),

        ToTensorV2()

    ])


def get_val_transforms():

    return A.Compose([

        A.Resize(
            height=IMAGE_SIZE,
            width=IMAGE_SIZE,
            interpolation=cv2.INTER_LINEAR,
            mask_interpolation=cv2.INTER_NEAREST
        ),

        A.Normalize(
            mean=MEAN,
            std=STD,
            max_pixel_value=255.0
        ),

        ToTensorV2()

    ])


# ==========================================
# 3. Dataset PyTorch
# ==========================================

class MarsDataset(Dataset):

    def __init__(self, csv_file, transform=None):

        self.data = pd.read_csv(csv_file)
        self.transform = transform

        print(
            f"Dataset charge : {len(self.data)} images"
        )

    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image_path = ROOT / row["image_path"]
        mask_path = ROOT / row["mask_path"]

        # Chargement de l'image
        with Image.open(image_path) as img:
            image = np.array(img.convert("RGB"))

        # Chargement du masque
        with Image.open(mask_path) as m:
            mask = np.array(m)

        # Verification des dimensions
        if mask.ndim != 2:
            raise ValueError(
                f"Masque invalide : {mask_path}"
            )

        if image.shape[:2] != mask.shape:
            raise ValueError(
                f"Dimensions incompatibles : {image_path}"
            )

        # Verification des classes
        valid_classes = [0, 1, 2, 3, 255]

        if not np.isin(mask, valid_classes).all():
            raise ValueError(
                f"Classes invalides : {mask_path}"
            )

        # Transformations synchronisees
        if self.transform is not None:

            transformed = self.transform(
                image=image,
                mask=mask
            )

            image = transformed["image"]
            mask = transformed["mask"]

        else:

            image = (
                torch.from_numpy(image)
                .permute(2, 0, 1)
                .float() / 255.0
            )

            mask = torch.from_numpy(mask)

        image = image.float()
        mask = mask.long()

        return image, mask


# ==========================================
# 4. Creation des DataLoaders
# ==========================================

def create_dataloaders():

    train_dataset = MarsDataset(
        csv_file=TRAIN_CSV,
        transform=get_train_transforms()
    )

    val_dataset = MarsDataset(
        csv_file=VAL_CSV,
        transform=get_val_transforms()
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader


# ==========================================
# 5. Test du Dataset
# ==========================================

if __name__ == "__main__":

    torch.manual_seed(42)

    print("=" * 60)
    print("AI4MARS - PYTORCH DATASET TEST")
    print("=" * 60)

    train_loader, val_loader = create_dataloaders()

    print("\nNombre de batches :")
    print("Train :", len(train_loader))
    print("Validation :", len(val_loader))

    # Recuperation d'un batch
    images, masks = next(iter(train_loader))

    print("\nDimensions des images :")
    print(images.shape)

    print("\nDimensions des masques :")
    print(masks.shape)

    print("\nTypes des tenseurs :")
    print("Images :", images.dtype)
    print("Masques :", masks.dtype)

    print("\nClasses presentes :")
    print(torch.unique(masks))

    # Verification des dimensions
    assert images.shape == (
        BATCH_SIZE, 3, IMAGE_SIZE, IMAGE_SIZE
    )

    assert masks.shape == (
        BATCH_SIZE, IMAGE_SIZE, IMAGE_SIZE
    )

    assert images.dtype == torch.float32
    assert masks.dtype == torch.int64

    assert torch.isfinite(images).all()

    assert set(torch.unique(masks).tolist()).issubset(
        {0, 1, 2, 3, 255}
    )

    # Test de transfert GPU
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    images = images.to(device)
    masks = masks.to(device)

    print("\nDevice :", device)
    print("Images device :", images.device)
    print("Masques device :", masks.device)

    print("\nTest termine avec succes !")
