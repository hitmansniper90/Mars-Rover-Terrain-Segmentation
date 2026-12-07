
import json
import re
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader

from dataset import get_val_transforms
from model import build_model
from metrics import SegmentationMetrics, print_metrics


# ==========================================
# 1. Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = (
    ROOT / "data" / "raw"
    / "ai4mars-dataset-merged-0.6"
    / "msl" / "ncam"
)

IMAGE_DIR = DATA_ROOT / "images" / "edr"

TEST_DIR = DATA_ROOT / "labels" / "test"

CHECKPOINT_PATH = (
    ROOT / "outputs" / "training"
    / "checkpoints" / "best_model.pth"
)

OUTPUT_DIR = ROOT / "outputs" / "evaluation"

TRAIN_CSV = ROOT / "data" / "processed" / "train.csv"
VAL_CSV = ROOT / "data" / "processed" / "val.csv"

TEST_SETS = [
    "masked-gold-min1-100agree",
    "masked-gold-min2-100agree",
    "masked-gold-min3-100agree"
]

CLASS_NAMES = [
    "Soil",
    "Bedrock",
    "Sand",
    "Big Rock"
]

NUM_CLASSES = 4
IGNORE_INDEX = 255
BATCH_SIZE = 4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".tif", ".tiff", ".bmp"
}


# ==========================================
# 2. Normalisation des noms
# ==========================================

def normalize_name(filename):

    name = Path(str(filename)).stem

    if name.endswith("_merged"):

        name = name[:-7]

    return name.upper()


def get_group(name):

    match = re.search(
        r"_(F\d+)",
        normalize_name(name)
    )

    return match.group(1) if match else None


# ==========================================
# 3. Indexation des images
# ==========================================

def index_images():

    image_index = {}

    for path in IMAGE_DIR.rglob("*"):

        if not path.is_file():
            continue

        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        name = normalize_name(path.name)

        if name in image_index:

            raise RuntimeError(
                f"Image dupliquee : {name}"
            )

        image_index[name] = path

    print(
        "\nImages indexees :",
        len(image_index)
    )

    return image_index


# ==========================================
# 4. Dataset de test
# ==========================================

class MarsTestDataset(Dataset):

    def __init__(
        self,
        mask_dir,
        image_index
    ):

        self.samples = []

        self.transform = get_val_transforms()

        missing_images = []

        for mask_path in sorted(
            mask_dir.rglob("*.png")
        ):

            name = normalize_name(
                mask_path.name
            )

            if name not in image_index:

                missing_images.append(name)
                continue

            self.samples.append({

                "name": name,

                "image_path":
                    image_index[name],

                "mask_path":
                    mask_path

            })

        print(
            "\nDataset :", mask_dir.name
        )

        print(
            "Images appariees :",
            len(self.samples)
        )

        print(
            "Images manquantes :",
            len(missing_images)
        )

        if missing_images:

            print(
                "Exemples manquants :",
                missing_images[:5]
            )

            raise RuntimeError(
                "Certaines images de test "
                "sont introuvables."
            )

        if not self.samples:

            raise RuntimeError(
                "Dataset de test vide"
            )

        names = [
            s["name"] for s in self.samples
        ]

        if len(names) != len(set(names)):

            raise RuntimeError(
                "Masques de test dupliques"
            )

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        sample = self.samples[index]

        with Image.open(
            sample["image_path"]
        ) as img:

            image = np.array(
                img.convert("RGB")
            )

        with Image.open(
            sample["mask_path"]
        ) as img:

            mask = np.array(img)

        if mask.ndim != 2:

            raise ValueError(
                "Masque non compatible : "
                + str(sample["mask_path"])
            )

        if image.shape[:2] != mask.shape:

            raise ValueError(
                "Dimensions image/masque "
                "incompatibles"
            )

        valid_classes = [
            0, 1, 2, 3, 255
        ]

        if not np.isin(
            mask,
            valid_classes
        ).all():

            raise ValueError(
                "Classes invalides dans "
                + str(sample["mask_path"])
            )

        transformed = self.transform(

            image=image,

            mask=mask

        )

        image = transformed[
            "image"
        ].float()

        mask = transformed[
            "mask"
        ].long()

        return image, mask


# ==========================================
# 5. Verification des fuites de donnees
# ==========================================

def check_data_leakage(datasets):

    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)

    train_names = {

        normalize_name(name)

        for name in train_df["name"]

    }

    val_names = {

        normalize_name(name)

        for name in val_df["name"]

    }

    train_groups = {

        get_group(name)

        for name in train_names

    } - {None}

    val_groups = {

        get_group(name)

        for name in val_names

    } - {None}

    print("\nVERIFICATION DATA LEAKAGE")
    print("-" * 60)

    report = {}

    all_test_names = []

    for dataset_name, dataset in datasets.items():

        test_names = {

            sample["name"]

            for sample in dataset.samples

        }

        all_test_names.append(test_names)

        test_groups = {

            get_group(name)

            for name in test_names

        } - {None}

        train_overlap = (
            train_names & test_names
        )

        val_overlap = (
            val_names & test_names
        )

        train_group_overlap = (
            train_groups & test_groups
        )

        val_group_overlap = (
            val_groups & test_groups
        )

        print("\n", dataset_name)

        print(
            "Images communes Train/Test :",
            len(train_overlap)
        )

        print(
            "Images communes Val/Test :",
            len(val_overlap)
        )

        print(
            "Groupes communs Train/Test :",
            len(train_group_overlap)
        )

        print(
            "Groupes communs Val/Test :",
            len(val_group_overlap)
        )

        report[dataset_name] = {

            "train_test_overlap":
                sorted(train_overlap),

            "val_test_overlap":
                sorted(val_overlap),

            "train_test_group_overlap":
                sorted(train_group_overlap),

            "val_test_group_overlap":
                sorted(val_group_overlap)

        }

    same_images = all(

        names == all_test_names[0]

        for names in all_test_names

    )

    print(
        "\nMemes images dans les 3 tests :",
        same_images
    )

    report["same_images"] = same_images

    with open(
        OUTPUT_DIR / "leakage_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    for dataset_name in datasets:

        result = report[dataset_name]

        if (
            result["train_test_overlap"]
            or result["val_test_overlap"]
        ):

            raise RuntimeError(
                "Fuite exacte de donnees "
                "detectee. Evaluation arretee."
            )

        if (
            result["train_test_group_overlap"]
            or result["val_test_group_overlap"]
        ):

            print(
                "\nATTENTION : groupes communs "
                "detectes pour",
                dataset_name
            )

            print(
                "Independance des scenes "
                "a verifier."
            )

    print(
        "\nAucun doublon exact "
        "de nom detecte."
    )


# ==========================================
# 6. Evaluation du modele
# ==========================================

@torch.inference_mode()
def evaluate(model, loader):

    model.eval()

    metrics = SegmentationMetrics(
        device=DEVICE
    )

    total_pixels = 0
    annotated_pixels = 0

    start_time = time.perf_counter()

    if DEVICE.type == "cuda":

        torch.cuda.synchronize()

        start_time = time.perf_counter()

    for images, masks in tqdm(
        loader,
        desc="Evaluation"
    ):

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        masks = masks.to(
            DEVICE,
            non_blocking=True
        )

        total_pixels += masks.numel()

        annotated_pixels += (
            masks != IGNORE_INDEX
        ).sum().item()

        # Inference en FP32
        outputs = model(images)

        if not torch.isfinite(outputs).all():

            raise RuntimeError(
                "Predictions non valides"
            )

        metrics.update(
            outputs,
            masks
        )

    if DEVICE.type == "cuda":

        torch.cuda.synchronize()

    duration = (
        time.perf_counter() - start_time
    )

    results = metrics.compute()

    cm = results["confusion_matrix"]

    if annotated_pixels == 0:

        raise RuntimeError(
            "Aucun pixel annote"
        )

    assert (
        cm.sum().item()
        == annotated_pixels
    ), "Nombre de pixels incoherent"

    accuracy_check = (
        cm.diag().sum().item()
        / annotated_pixels
    )

    assert math.isclose(

        accuracy_check,

        results["pixel_accuracy"],

        abs_tol=1e-8

    ), "Pixel Accuracy incoherente"

    results["total_pixels"] = total_pixels

    results["annotated_pixels"] = (
        annotated_pixels
    )

    results["annotation_ratio"] = (

        annotated_pixels / total_pixels

    )

    results["duration_seconds"] = duration

    results["images_per_second"] = (

        len(loader.dataset) / duration

    )

    return results


# ==========================================
# 7. Matrice de confusion
# ==========================================

def plot_confusion_matrix(
    matrix,
    output_dir,
    normalized=False
):

    matrix = matrix.numpy()

    if normalized:

        row_sums = matrix.sum(
            axis=1,
            keepdims=True
        )

        matrix = np.divide(

            matrix,

            row_sums,

            out=np.zeros_like(
                matrix,
                dtype=float
            ),

            where=row_sums != 0

        ) * 100

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    im = ax.imshow(
        matrix,
        cmap="Blues"
    )

    fig.colorbar(im, ax=ax)

    ax.set_xticks(
        range(NUM_CLASSES)
    )

    ax.set_yticks(
        range(NUM_CLASSES)
    )

    ax.set_xticklabels(
        CLASS_NAMES
    )

    ax.set_yticklabels(
        CLASS_NAMES
    )

    ax.set_xlabel(
        "Predicted class"
    )

    ax.set_ylabel(
        "Ground truth class"
    )

    title = (

        "Normalized Confusion Matrix"

        if normalized

        else "Confusion Matrix"

    )

    ax.set_title(title)

    threshold = matrix.max() / 2

    for i in range(NUM_CLASSES):

        for j in range(NUM_CLASSES):

            value = matrix[i, j]

            text = (

                f"{value:.2f}%"

                if normalized

                else f"{value:,}"

            )

            ax.text(

                j, i, text,

                ha="center",

                va="center",

                color=(

                    "white"

                    if value > threshold

                    else "black"

                )

            )

    filename = (

        "confusion_matrix_normalized.png"

        if normalized

        else "confusion_matrix.png"

    )

    fig.tight_layout()

    fig.savefig(

        output_dir / filename,

        dpi=200

    )

    plt.close(fig)


# ==========================================
# 8. Graphique des IoU par classe
# ==========================================

def plot_class_iou(
    results,
    output_dir
):

    values = np.array(

        results["iou_per_class"]

    ) * 100

    colors = [

        "#95643c",
        "#969ca5",
        "#e6c348",
        "#c63838"

    ]

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    bars = ax.bar(

        CLASS_NAMES,

        values,

        color=colors

    )

    ax.set_ylim(0, 110)

    ax.set_ylabel("IoU (%)")

    ax.set_title(
        "Intersection over Union per class"
    )

    for bar, value in zip(
        bars, values
    ):

        if np.isfinite(value):

            ax.text(

                bar.get_x()
                + bar.get_width() / 2,

                value + 1,

                f"{value:.2f}%",

                ha="center"

            )

    ax.grid(
        axis="y",
        alpha=0.3
    )

    fig.tight_layout()

    fig.savefig(

        output_dir / "iou_per_class.png",

        dpi=200

    )

    plt.close(fig)


# ==========================================
# 9. Sauvegarde des resultats
# ==========================================

def save_results(
    results,
    output_dir
):

    output_dir.mkdir(

        parents=True,

        exist_ok=True

    )

    serializable = results.copy()

    serializable["confusion_matrix"] = (

        results["confusion_matrix"].tolist()

    )

    # Conversion des NaN en null JSON
    def clean(value):

        if isinstance(value, dict):

            return {

                key: clean(item)

                for key, item in value.items()

            }

        if isinstance(value, list):

            return [

                clean(item)

                for item in value

            ]

        if isinstance(value, float):

            if not math.isfinite(value):

                return None

        return value

    with open(

        output_dir / "metrics.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(

            clean(serializable),

            file,

            indent=4,

            allow_nan=False

        )

    class_df = pd.DataFrame({

        "class": CLASS_NAMES,

        "iou": results["iou_per_class"],

        "dice": results["dice_per_class"],

        "precision":
            results["precision_per_class"],

        "recall":
            results["recall_per_class"]

    })

    class_df.to_csv(

        output_dir / "class_metrics.csv",

        index=False

    )

    matrix_df = pd.DataFrame(

        results["confusion_matrix"].numpy(),

        index=CLASS_NAMES,

        columns=CLASS_NAMES

    )

    matrix_df.to_csv(

        output_dir / "confusion_matrix.csv"

    )

    plot_confusion_matrix(

        results["confusion_matrix"],

        output_dir,

        normalized=False

    )

    plot_confusion_matrix(

        results["confusion_matrix"],

        output_dir,

        normalized=True

    )

    plot_class_iou(

        results,

        output_dir

    )


# ==========================================
# 10. Comparaison des datasets
# ==========================================

def plot_comparison(summary):

    df = pd.DataFrame(summary)

    x = np.arange(len(df))

    width = 0.25

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.bar(

        x - width,

        df["pixel_accuracy"] * 100,

        width,

        label="Accuracy"

    )

    ax.bar(

        x,

        df["mean_iou"] * 100,

        width,

        label="mIoU"

    )

    ax.bar(

        x + width,

        df["mean_dice"] * 100,

        width,

        label="Dice"

    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        df["dataset"]
    )

    ax.set_ylim(0, 105)

    ax.set_ylabel("Score (%)")

    ax.set_title(
        "AI4Mars Official Test Results"
    )

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.3
    )

    fig.tight_layout()

    fig.savefig(

        OUTPUT_DIR / "test_comparison.png",

        dpi=200

    )

    plt.close(fig)


# ==========================================
# 11. Programme principal
# ==========================================

def main():

    print("=" * 60)

    print("AI4MARS - OFFICIAL TEST EVALUATION")

    print("=" * 60)

    print("\nDevice :", DEVICE)

    if DEVICE.type == "cuda":

        print(

            "GPU :",

            torch.cuda.get_device_name(0)

        )

    OUTPUT_DIR.mkdir(

        parents=True,

        exist_ok=True

    )

    if not CHECKPOINT_PATH.exists():

        raise FileNotFoundError(

            CHECKPOINT_PATH

        )

    # Indexation des images
    image_index = index_images()

    # Construction des datasets
    datasets = {}

    for test_name in TEST_SETS:

        mask_dir = TEST_DIR / test_name

        if not mask_dir.exists():

            raise FileNotFoundError(
                mask_dir
            )

        datasets[test_name] = (

            MarsTestDataset(

                mask_dir,

                image_index

            )

        )

    # Verification des fuites
    check_data_leakage(datasets)

    # Chargement du meilleur modele
    print("\nChargement du checkpoint...")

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

    print(

        "Epoch du meilleur modele :",

        checkpoint["epoch"]

    )

    print(

        "Meilleur mIoU de validation :",

        f"{checkpoint['best_miou'] * 100:.2f}%"

    )

    # Liberation des etats inutiles
    checkpoint_epoch = checkpoint["epoch"]

    del checkpoint

    summary = []

    # Evaluation des trois ensembles
    for i, test_name in enumerate(
        TEST_SETS
    ):

        print("\n" + "=" * 60)

        print("TEST :", test_name)

        print("=" * 60)

        dataset = datasets[test_name]

        loader = DataLoader(

            dataset,

            batch_size=BATCH_SIZE,

            shuffle=False,

            num_workers=0,

            pin_memory=(
                DEVICE.type == "cuda"
            )

        )

        results = evaluate(

            model,

            loader

        )

        results["checkpoint_epoch"] = (
            checkpoint_epoch
        )

        print_metrics(results)

        print(

            "\nPixels annotes :",

            results["annotated_pixels"]

        )

        print(

            "Taux d'annotation :",

            f"{results['annotation_ratio'] * 100:.2f}%"

        )

        print(

            "Duree totale :",

            f"{results['duration_seconds']:.2f} s"

        )

        print(

            "Debit evaluation :",

            f"{results['images_per_second']:.2f} images/s"

        )

        short_name = f"min{i + 1}"

        test_output = (

            OUTPUT_DIR / short_name

        )

        save_results(

            results,

            test_output

        )

        summary.append({

            "dataset": short_name,

            "images": len(dataset),

            "checkpoint_epoch":
                checkpoint_epoch,

            "pixel_accuracy":
                results["pixel_accuracy"],

            "mean_iou":
                results["mean_iou"],

            "mean_dice":
                results["mean_dice"],

            "soil_iou":
                results["iou_per_class"][0],

            "bedrock_iou":
                results["iou_per_class"][1],

            "sand_iou":
                results["iou_per_class"][2],

            "big_rock_iou":
                results["iou_per_class"][3],

            "annotation_ratio":
                results["annotation_ratio"],

            "annotated_pixels":
                results["annotated_pixels"],

            "images_per_second":
                results["images_per_second"]

        })

    # Sauvegarde du rapport global
    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(

        OUTPUT_DIR / "test_summary.csv",

        index=False

    )

    plot_comparison(summary)

    print("\n" + "=" * 60)

    print("RESUME FINAL")

    print("=" * 60)

    display_df = summary_df[[

        "dataset",

        "pixel_accuracy",

        "mean_iou",

        "mean_dice"

    ]].copy()

    for column in [

        "pixel_accuracy",

        "mean_iou",

        "mean_dice"

    ]:

        display_df[column] = (

            display_df[column] * 100

        ).round(2)

    print(

        display_df.to_string(

            index=False

        )

    )

    print("\nEVALUATION TERMINEE")

    print("\nResultats sauvegardes dans :")

    print(OUTPUT_DIR)


if __name__ == "__main__":

    main()
