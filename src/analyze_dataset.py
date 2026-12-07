
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "data/raw/ai4mars-dataset-merged-0.6"

IMAGE_DIR = DATASET / "msl/ncam/images/edr"
MASK_DIR = DATASET / "msl/ncam/labels/train"

OUTPUT_DIR = ROOT / "outputs/statistics"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = {
    0: "Soil",
    1: "Bedrock",
    2: "Sand",
    3: "Big Rock",
    255: "Unlabeled"
}

COLORS = [
    "#95643c",
    "#9399a1",
    "#e5c34c",
    "#c43e3e",
    "#191919"
]

# ==========================================
# 2. Association images et masques
# ==========================================

images = {
    p.stem: p
    for p in IMAGE_DIR.rglob("*")
    if p.suffix.lower() == ".jpg"
}

masks = {
    p.stem: p
    for p in MASK_DIR.rglob("*")
    if p.suffix.lower() == ".png"
}

common_names = sorted(set(images) & set(masks))

print("Images disponibles :", len(images))
print("Masques disponibles :", len(masks))
print("Paires correspondantes :", len(common_names))

# ==========================================
# 3. Initialisation des statistiques
# ==========================================

pixel_counts = {
    class_id: 0 for class_id in CLASSES
}

image_counts = {
    class_id: 0 for class_id in CLASSES
}

empty_masks = 0
invalid_masks = 0
invalid_dimensions = 0
valid_masks = 0

records = []

# ==========================================
# 4. Analyse de tous les masques
# ==========================================

for name in tqdm(common_names, desc="Analyse du dataset"):

    try:
        with Image.open(masks[name]) as mask_file:
            mask = np.array(mask_file)

        with Image.open(images[name]) as image_file:
            image_size = image_file.size

    except (OSError, ValueError):
        invalid_masks += 1
        continue

    if mask.ndim != 2:
        invalid_masks += 1
        continue

    if mask.shape != (image_size[1], image_size[0]):
        invalid_dimensions += 1
        continue

    values, counts = np.unique(
        mask,
        return_counts=True
    )

    if not np.isin(values, list(CLASSES)).all():
        invalid_masks += 1
        continue

    # Statistiques globales des pixels
    for value, count in zip(values, counts):
        pixel_counts[int(value)] += int(count)
        image_counts[int(value)] += 1

    # Ignorer les masques entierement non annotes
    if np.all(mask == 255):
        empty_masks += 1
        continue

    valid_masks += 1

    labeled_pixels = int(np.count_nonzero(mask != 255))

    record = {
        "name": name,
        "image_path": str(images[name].relative_to(ROOT)),
        "mask_path": str(masks[name].relative_to(ROOT)),
        "labeled_pixels": labeled_pixels,
        "annotation_ratio": labeled_pixels / mask.size
    }

    for class_id in range(4):
        record[f"class_{class_id}_pixels"] = int(
            np.count_nonzero(mask == class_id)
        )

    records.append(record)

# ==========================================
# 5. Calcul des pourcentages
# ==========================================

total_pixels = sum(pixel_counts.values())

total_labeled = sum(
    pixel_counts[c] for c in range(4)
)

statistics = []

for class_id, class_name in CLASSES.items():

    count = pixel_counts[class_id]

    percentage = (
        100 * count / total_pixels
        if total_pixels else 0
    )

    labeled_percentage = (
        100 * count / total_labeled
        if class_id != 255 and total_labeled else 0
    )

    statistics.append({
        "class_id": class_id,
        "class_name": class_name,
        "pixel_count": count,
        "image_count": image_counts[class_id],
        "percentage_total": percentage,
        "percentage_labeled": labeled_percentage
    })

df = pd.DataFrame(statistics)

# ==========================================
# 6. Affichage des resultats
# ==========================================

print("\n" + "=" * 60)
print("RESULTATS DE L'ANALYSE")
print("=" * 60)

print("Paires analysees :", len(common_names))
print("Masques valides :", valid_masks)
print("Masques vides :", empty_masks)
print("Masques invalides :", invalid_masks)
print("Dimensions incompatibles :", invalid_dimensions)

print("\nDistribution des classes :")
print(df.to_string(index=False))

# ==========================================
# 7. Sauvegarde des fichiers CSV
# ==========================================

df.to_csv(
    OUTPUT_DIR / "class_statistics.csv",
    index=False
)

pd.DataFrame(records).to_csv(
    OUTPUT_DIR / "valid_samples.csv",
    index=False
)

# ==========================================
# 8. Graphique de distribution globale
# ==========================================

plt.figure(figsize=(10, 6))

bars = plt.bar(
    df["class_name"],
    df["percentage_total"],
    color=COLORS
)

plt.bar_label(bars, fmt="%.2f%%", padding=3)

plt.title("AI4Mars - Global Pixel Distribution")
plt.ylabel("Percentage of pixels (%)")
plt.xlabel("Terrain classes")
plt.ylim(0, 110)
plt.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "global_distribution.png",
    dpi=200
)

# ==========================================
# 9. Distribution des pixels annotes
# ==========================================

labeled_df = df[df["class_id"] != 255]

plt.figure(figsize=(10, 6))

bars = plt.bar(
    labeled_df["class_name"],
    labeled_df["percentage_labeled"],
    color=COLORS[:4]
)

plt.bar_label(bars, fmt="%.2f%%", padding=3)

plt.title("AI4Mars - Labeled Terrain Distribution")
plt.ylabel("Percentage of labeled pixels (%)")
plt.xlabel("Terrain classes")
plt.ylim(0, 110)
plt.grid(axis="y", alpha=0.25)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "labeled_distribution.png",
    dpi=200
)

print("\nResultats sauvegardes dans :", OUTPUT_DIR)

plt.show()
