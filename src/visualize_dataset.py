
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import random

# ==========================================
# 1. Configuration des chemins
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "data/raw/ai4mars-dataset-merged-0.6"

IMAGE_DIR = DATASET / "msl/ncam/images/edr"
MASK_DIR = DATASET / "msl/ncam/labels/train"

OUTPUT_DIR = ROOT / "outputs/predictions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. Classes et couleurs
# ==========================================

CLASSES = {
    0: "Soil",
    1: "Bedrock",
    2: "Sand",
    3: "Big Rock",
    255: "Unlabeled"
}

COLORS = {
    0: (149, 100, 60),
    1: (147, 153, 161),
    2: (229, 195, 76),
    3: (196, 62, 62),
    255: (25, 25, 25)
}

# ==========================================
# 3. Association images et masques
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

common_names = sorted(
    set(images.keys()) & set(masks.keys())
)

print("Nombre d'images :", len(images))
print("Nombre de masques :", len(masks))
print("Paires correspondantes :", len(common_names))

print("Images sans masque :", 
      len(set(images) - set(masks)))

print("Masques sans image :", 
      len(set(masks) - set(images)))

# ==========================================
# 4. Selection de masques valides
# ==========================================

random.seed(42)
random.shuffle(common_names)

samples = []
ignored = 0

for name in common_names:

    with Image.open(masks[name]) as mask_file:
        mask = np.array(mask_file)

    # Ignorer les masques sans annotation
    if not np.isin(mask, [0, 1, 2, 3]).any():
        ignored += 1
        continue

    # Verifier les valeurs du masque
    if not np.isin(mask, [0, 1, 2, 3, 255]).all():
        continue

    with Image.open(images[name]) as image_file:
        image = np.array(image_file.convert("RGB"))

    if image.shape[:2] != mask.shape:
        continue

    samples.append((name, image, mask))

    if len(samples) == 5:
        break

print("Masques vides rencontres :", ignored)
print("Exemples selectionnes :", len(samples))

if not samples:
    raise RuntimeError("Aucun exemple valide trouve.")

# ==========================================
# 5. Colorisation des masques
# ==========================================

def colorize_mask(mask):

    colored = np.zeros(
        (*mask.shape, 3),
        dtype=np.uint8
    )

    for class_id, color in COLORS.items():
        colored[mask == class_id] = color

    return colored

# ==========================================
# 6. Visualisation
# ==========================================


# ==========================================
# 6. Visualisation
# ==========================================

fig, axes = plt.subplots(
    len(samples),
    3,
    figsize=(10, 3 * len(samples)),
    squeeze=False
)

for i, (name, image, mask) in enumerate(samples):

    colored_mask = colorize_mask(mask)

    # Superposition image et masque
    overlay = image.copy()

    valid = mask != 255

    overlay[valid] = (
        0.55 * image[valid]
        + 0.45 * colored_mask[valid]
    ).astype(np.uint8)

    # Affichage des trois images
    axes[i, 0].imshow(image)
    axes[i, 1].imshow(colored_mask)
    axes[i, 2].imshow(overlay)

    # Titres uniquement sur la premiere ligne
    if i == 0:
        axes[i, 0].set_title("Original Image")
        axes[i, 1].set_title("Ground Truth Mask")
        axes[i, 2].set_title("Terrain Overlay")

    # Masquer les axes
    for ax in axes[i]:
        ax.axis("off")

    print("\nImage :", name)
    print("Classes presentes :", np.unique(mask))


# ==========================================
# 7. Legende
# ==========================================

legend = [
    Patch(
        facecolor=np.array(color) / 255,
        label=CLASSES[class_id]
    )
    for class_id, color in COLORS.items()
]

fig.legend(
    handles=legend,
    loc="lower center",
    ncol=5,
    fontsize=12
)

fig.suptitle(
    "AI4Mars - Curiosity Terrain Segmentation",
    fontsize=20
)

plt.tight_layout(rect=[0, 0.04, 1, 0.97])

# ==========================================
# 8. Sauvegarde
# ==========================================

output_file = OUTPUT_DIR / "dataset_visualization.png"

plt.savefig(
    output_file,
    dpi=150,
    bbox_inches="tight"
)

print("\nVisualisation sauvegardee :")
print(output_file)

plt.show()
