
from pathlib import Path
from PIL import Image
from collections import Counter
import numpy as np
import json

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "data/raw/ai4mars-dataset-merged-0.6"

IMAGE_DIR = DATASET / "msl/ncam/images/edr"
MASK_DIR = DATASET / "msl/ncam/labels/train"

images = sorted(p for p in IMAGE_DIR.rglob("*") if p.is_file())
masks = sorted(p for p in MASK_DIR.rglob("*") if p.is_file())

print("=" * 50)
print("AI4MARS - EXPLORATION DU DATASET")
print("=" * 50)

print("\nNombre d'images :", len(images))
print("Nombre de masques :", len(masks))

print("\nFormats des images :")
print(Counter(p.suffix for p in images))

print("\nFormats des masques :")
print(Counter(p.suffix for p in masks))

print("\nExemples d'images :")
for image in images[:5]:
    print(image.name)

print("\nExemples de masques :")
for mask in masks[:5]:
    print(mask.name)

print("\nClasses du dataset :")
with open(DATASET / "label_keys.json", encoding="utf-8") as f:
    print(json.dumps(json.load(f), indent=4))

extensions = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

valid_images = [
    p for p in images if p.suffix.lower() in extensions
]

valid_masks = [
    p for p in masks if p.suffix.lower() in extensions
]

if valid_images:
    with Image.open(valid_images[0]) as image:
        print("\nDimensions image :", image.size)
        print("Mode image :", image.mode)

if valid_masks:
    with Image.open(valid_masks[0]) as mask:
        print("\nDimensions masque :", mask.size)
        print("Mode masque :", mask.mode)
        print("Valeurs du masque :", np.unique(np.array(mask)))

print("\nExploration terminee !")
