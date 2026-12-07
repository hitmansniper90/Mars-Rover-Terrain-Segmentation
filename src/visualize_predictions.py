
import argparse
import random

import numpy as np
import torch
import matplotlib.pyplot as plt

from PIL import Image
from tqdm import tqdm
from matplotlib.patches import Patch

from evaluate import (
    ROOT,
    TEST_DIR,
    CHECKPOINT_PATH,
    DEVICE,
    MarsTestDataset,
    index_images,
    build_model
)


# ==========================================
# 1. Configuration
# ==========================================

OUTPUT_DIR = ROOT / "outputs" / "predictions"

CLASS_NAMES = [
    "Soil",
    "Bedrock",
    "Sand",
    "Big Rock"
]

COLORS = np.array([
    [149, 100, 60],
    [150, 156, 165],
    [230, 195, 72],
    [198, 56, 56]
], dtype=np.uint8)

IGNORE_INDEX = 255

TEST_SETS = {
    "min1": "masked-gold-min1-100agree",
    "min2": "masked-gold-min2-100agree",
    "min3": "masked-gold-min3-100agree"
}


# ==========================================
# 2. Conversion des masques en couleurs
# ==========================================

def colorize_mask(mask):

    height, width = mask.shape

    colored = np.zeros(
        (height, width, 3),
        dtype=np.uint8
    )

    for class_id, color in enumerate(COLORS):

        colored[mask == class_id] = color

    return colored


# ==========================================
# 3. Chargement du modele
# ==========================================

def load_model():

    print("\nChargement du modele...")

    model = build_model().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("Epoch :", checkpoint["epoch"])

    print(
        "Validation mIoU :",
        f"{checkpoint['best_miou'] * 100:.2f}%"
    )

    return model


# ==========================================
# 4. Prediction
# ==========================================

@torch.inference_mode()
def predict(model, image):

    image = image.unsqueeze(0).to(DEVICE)

    logits = model(image)

    probabilities = torch.softmax(
        logits,
        dim=1
    )

    confidence, prediction = torch.max(
        probabilities,
        dim=1
    )

    prediction = (
        prediction[0]
        .cpu()
        .numpy()
    )

    confidence = (
        confidence[0]
        .cpu()
        .numpy()
    )

    return prediction, confidence


# ==========================================
# 5. Calcul du mIoU individuel
# ==========================================

def calculate_iou(prediction, target):

    valid = target != IGNORE_INDEX

    scores = []

    for class_id in range(4):

        pred_class = (
            (prediction == class_id) & valid
        )

        true_class = (
            (target == class_id) & valid
        )

        intersection = np.logical_and(
            pred_class,
            true_class
        ).sum()

        union = np.logical_or(
            pred_class,
            true_class
        ).sum()

        if union > 0:

            scores.append(
                intersection / union
            )

    if not scores:
        return float("nan")

    return float(np.mean(scores))


# ==========================================
# 6. Visualisation
# ==========================================

def visualize(
    original,
    target,
    prediction,
    confidence,
    name,
    output_dir
):

    ground_truth = colorize_mask(target)

    predicted_mask = colorize_mask(
        prediction
    )

    overlay = (
        0.55 * original.astype(np.float32)
        + 0.45 * predicted_mask.astype(np.float32)
    ).astype(np.uint8)

    miou = calculate_iou(
        prediction,
        target
    )

    valid = target != IGNORE_INDEX

    if valid.any():

        accuracy = (
            prediction[valid] == target[valid]
        ).mean()

    else:

        accuracy = float("nan")

    # Carte des erreurs
    errors = np.zeros(
        (*target.shape, 3),
        dtype=np.uint8
    )

    errors[
        valid & (prediction == target)
    ] = [34, 197, 94]

    errors[
        valid & (prediction != target)
    ] = [220, 38, 38]

    # Creation de la figure
    fig, axes = plt.subplots(
        2, 3,
        figsize=(18, 12)
    )

    axes[0, 0].imshow(original)
    axes[0, 0].set_title("Original image")

    axes[0, 1].imshow(ground_truth)
    axes[0, 1].set_title("Ground truth")

    axes[0, 2].imshow(predicted_mask)
    axes[0, 2].set_title("Predicted mask")

    axes[1, 0].imshow(overlay)
    axes[1, 0].set_title("Segmentation overlay")

    im = axes[1, 1].imshow(
        confidence,
        cmap="viridis",
        vmin=0,
        vmax=1
    )

    axes[1, 1].set_title(
        "Maximum softmax probability"
    )

    fig.colorbar(
        im,
        ax=axes[1, 1],
        fraction=0.046,
        pad=0.04
    )

    axes[1, 2].imshow(errors)

    axes[1, 2].set_title(
        "Correct (green) / Error (red)"
    )

    for ax in axes.flat:
        ax.axis("off")

    legend = [

        Patch(
            facecolor=color / 255,
            label=class_name
        )

        for color, class_name in zip(
            COLORS,
            CLASS_NAMES
        )
    ]

    legend.append(
        Patch(
            facecolor="black",
            label="Unlabeled"
        )
    )

    fig.legend(
        handles=legend,
        loc="lower center",
        ncol=5,
        fontsize=12
    )

    fig.suptitle(

        f"AI4Mars - U-Net + ResNet34\n"
        f"{name}\n"
        f"Image mIoU: {miou * 100:.2f}% | "
        f"Accuracy: {accuracy * 100:.2f}%",

        fontsize=15

    )

    fig.tight_layout(
        rect=[0, 0.06, 1, 0.91]
    )

    fig.savefig(
        output_dir / f"{name}_prediction.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    return miou, accuracy


# ==========================================
# 7. Programme principal
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--samples",
        type=int,
        default=20
    )

    parser.add_argument(
        "--test",
        choices=["min1", "min2", "min3"],
        default="min3"
    )

    args = parser.parse_args()

    if args.samples < 1:
        parser.error("--samples doit etre positif")

    random.seed(42)

    print("=" * 60)
    print("AI4MARS - PREDICTION VISUALIZATION")
    print("=" * 60)

    print("\nDevice :", DEVICE)

    output_dir = OUTPUT_DIR / args.test

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    image_index = index_images()

    dataset = MarsTestDataset(
        TEST_DIR / TEST_SETS[args.test],
        image_index
    )

    model = load_model()

    sample_count = min(
        args.samples,
        len(dataset)
    )

    indices = random.sample(
        range(len(dataset)),
        sample_count
    )

    print(
        "\nNombre de visualisations :",
        sample_count
    )

    for index in tqdm(
        indices,
        desc="Visualisation"
    ):

        sample = dataset.samples[index]

        image, mask = dataset[index]

        target = mask.numpy()

        prediction, confidence = predict(
            model,
            image
        )

        height, width = target.shape

        with Image.open(
            sample["image_path"]
        ) as img:

            original = np.array(

                img.convert("RGB").resize(
                    (width, height),
                    Image.Resampling.BILINEAR
                )

            )

        miou, accuracy = visualize(
            original,
            target,
            prediction,
            confidence,
            sample["name"],
            output_dir
        )

        tqdm.write(
            f"{sample['name']} | "
            f"mIoU: {miou * 100:.2f}% | "
            f"Accuracy: {accuracy * 100:.2f}%"
        )

    print("\n" + "=" * 60)

    print("VISUALISATION TERMINEE")

    print("\nResultats sauvegardes dans :")

    print(output_dir)


if __name__ == "__main__":

    main()
