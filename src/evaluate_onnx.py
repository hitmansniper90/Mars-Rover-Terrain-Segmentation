
import json
import time
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import segmentation_models_pytorch as smp
import onnxruntime as ort

from PIL import Image


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = (
    ROOT / "data" / "raw"
    / "ai4mars-dataset-merged-0.6"
    / "msl" / "ncam"
)

IMAGE_DIR = DATASET_DIR / "images" / "edr"
TEST_DIR = DATASET_DIR / "labels" / "test"

CHECKPOINT = (
    ROOT / "outputs" / "training"
    / "checkpoints" / "best_model.pth"
)

ONNX_FP32 = (
    ROOT / "outputs" / "onnx"
    / "mars_terrain.onnx"
)

ONNX_FP16 = (
    ROOT / "outputs" / "onnx"
    / "mars_terrain_fp16.onnx"
)

OUTPUT_DIR = ROOT / "outputs" / "evaluation_onnx"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 256
NUM_CLASSES = 4
IGNORE_INDEX = 255
WARMUP_RUNS = 20

CLASSES = [
    "Soil",
    "Bedrock",
    "Sand",
    "Big Rock"
]

TEST_SETS = [
    "masked-gold-min1-100agree",
    "masked-gold-min2-100agree",
    "masked-gold-min3-100agree"
]

MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)

DEVICE = torch.device("cuda:0")

torch.set_float32_matmul_precision("highest")

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False


# ============================================================
# 2. VERIFICATION DE L'ENVIRONNEMENT
# ============================================================

def check_environment():

    print("\nEnvironnement")

    print("PyTorch :", torch.__version__)
    print("ONNX Runtime :", ort.__version__)
    print("CUDA disponible :", torch.cuda.is_available())

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA indisponible dans PyTorch"
        )

    print(
        "GPU :",
        torch.cuda.get_device_name(0)
    )

    providers = ort.get_available_providers()

    print("Providers ONNX :", providers)

    if "CUDAExecutionProvider" not in providers:

        raise RuntimeError(
            "CUDAExecutionProvider indisponible"
        )

    for path in [
        CHECKPOINT,
        ONNX_FP32,
        ONNX_FP16
    ]:

        if not path.is_file():

            raise FileNotFoundError(path)


# ============================================================
# 3. NORMALISATION DES NOMS
# ============================================================

def normalize_name(filename):

    return Path(filename).stem.removesuffix(
        "_merged"
    )


# ============================================================
# 4. INDEXATION DU TEST OFFICIEL
# ============================================================

def load_test_dataset():

    image_index = defaultdict(list)

    for path in IMAGE_DIR.rglob("*"):

        if (
            path.is_file()
            and path.suffix.lower()
            in {".jpg", ".jpeg", ".png"}
        ):

            name = normalize_name(path.name)

            image_index[name].append(path)

    records = {}

    mask_sets = {}

    print("\nImages indexees :", len(image_index))

    for set_name in TEST_SETS:

        directory = TEST_DIR / set_name

        if not directory.is_dir():

            raise FileNotFoundError(directory)

        names = set()

        for mask_path in sorted(
            directory.rglob("*.png")
        ):

            name = normalize_name(
                mask_path.name
            )

            if name in names:

                raise RuntimeError(
                    f"Masque duplique : {name}"
                )

            names.add(name)

            candidates = image_index.get(
                name,
                []
            )

            if len(candidates) != 1:

                raise RuntimeError(
                    f"Association image invalide : {name}"
                )

            if name not in records:

                records[name] = {
                    "name": name,
                    "image_path": candidates[0],
                    "masks": {}
                }

            records[name]["masks"][set_name] = (
                mask_path
            )

        mask_sets[set_name] = names

        print(
            f"{set_name} : {len(names)} images"
        )

    reference = mask_sets[TEST_SETS[0]]

    for set_name in TEST_SETS:

        if mask_sets[set_name] != reference:

            raise RuntimeError(
                "Les ensembles de test different"
            )

    if len(records) != 322:

        raise RuntimeError(
            f"Nombre inattendu : {len(records)}"
        )

    print(
        "Images uniques :",
        len(records)
    )

    return [
        records[name]
        for name in sorted(records)
    ]


# ============================================================
# 5. PRETRAITEMENT DES IMAGES
# ============================================================

def preprocess_image(path):

    with Image.open(path) as image:

        image = np.asarray(
            image.convert("RGB")
        )

    image = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    image = image.astype(
        np.float32
    ) / 255.0

    image = (image - MEAN) / STD

    image = np.transpose(
        image,
        (2, 0, 1)
    )

    image = np.expand_dims(
        image,
        axis=0
    )

    return np.ascontiguousarray(
        image,
        dtype=np.float32
    )


# ============================================================
# 6. PRETRAITEMENT DES MASQUES
# ============================================================

def preprocess_mask(path):

    with Image.open(path) as image:

        mask = np.asarray(image)

    if mask.ndim != 2:

        raise ValueError(
            f"Masque invalide : {path}"
        )

    if not np.isin(
        mask,
        [0, 1, 2, 3, 255]
    ).all():

        raise ValueError(
            f"Classes invalides : {path}"
        )

    mask = cv2.resize(
        mask.astype(np.uint8),
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_NEAREST
    )

    return mask.astype(np.int64)


# ============================================================
# 7. CHARGEMENT DU MODELE PYTORCH
# ============================================================

def load_pytorch_model():

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=NUM_CLASSES,
        activation=None
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)

    model.eval()

    print(
        "Checkpoint epoch :",
        checkpoint.get("epoch", "Unknown")
    )

    print(
        "Parametres :",
        sum(p.numel() for p in model.parameters())
    )

    return model


# ============================================================
# 8. CREATION DES SESSIONS ONNX
# ============================================================

def create_onnx_session(path, use_tf32):

    options = ort.SessionOptions()

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    providers = [
        (
            "CUDAExecutionProvider",
            {
                "device_id": 0,
                "use_tf32": int(use_tf32)
            }
        ),
        "CPUExecutionProvider"
    ]

    session = ort.InferenceSession(
        str(path),
        sess_options=options,
        providers=providers
    )

    if (
        "CUDAExecutionProvider"
        not in session.get_providers()
    ):

        raise RuntimeError(
            "Session ONNX sans CUDA"
        )

    session.disable_fallback()

    print(
        "Providers actifs :",
        session.get_providers()
    )

    return session


# ============================================================
# 9. INFERENCE PYTORCH
# ============================================================

@torch.inference_mode()
def infer_pytorch(model, image):

    tensor = torch.from_numpy(
        image
    ).to(DEVICE)

    logits = model(tensor)

    return logits.cpu().numpy()


# ============================================================
# 10. INFERENCE ONNX
# ============================================================

def infer_onnx(session, image):

    input_name = (
        session.get_inputs()[0].name
    )

    output_name = (
        session.get_outputs()[0].name
    )

    logits = session.run(
        [output_name],
        {input_name: image}
    )[0]

    return logits


# ============================================================
# 11. VALIDATION DES SORTIES
# ============================================================

def validate_logits(logits):

    expected = (
        1,
        NUM_CLASSES,
        IMAGE_SIZE,
        IMAGE_SIZE
    )

    if logits.shape != expected:

        raise RuntimeError(
            f"Shape inattendue : {logits.shape}"
        )

    if not np.isfinite(logits).all():

        raise RuntimeError(
            "NaN ou Inf dans les logits"
        )


# ============================================================
# 12. MATRICE DE CONFUSION
# ============================================================

def update_confusion_matrix(
    matrix,
    prediction,
    target
):

    valid = target != IGNORE_INDEX

    target = target[valid]
    prediction = prediction[valid]

    if target.size == 0:

        return matrix

    indices = (
        NUM_CLASSES * target
        + prediction
    )

    counts = np.bincount(
        indices,
        minlength=NUM_CLASSES ** 2
    )

    matrix += counts.reshape(
        NUM_CLASSES,
        NUM_CLASSES
    )

    return matrix


# ============================================================
# 13. CALCUL DES METRIQUES
# ============================================================

def safe_divide(numerator, denominator):

    numerator = np.asarray(
        numerator,
        dtype=np.float64
    )

    denominator = np.asarray(
        denominator,
        dtype=np.float64
    )

    result = np.full(
        numerator.shape,
        np.nan,
        dtype=np.float64
    )

    np.divide(
        numerator,
        denominator,
        out=result,
        where=denominator != 0
    )

    return result


def calculate_metrics(matrix):

    matrix = matrix.astype(np.float64)

    tp = np.diag(matrix)

    fp = matrix.sum(axis=0) - tp

    fn = matrix.sum(axis=1) - tp

    iou = safe_divide(
        tp,
        tp + fp + fn
    )

    dice = safe_divide(
        2 * tp,
        2 * tp + fp + fn
    )

    precision = safe_divide(
        tp,
        tp + fp
    )

    recall = safe_divide(
        tp,
        tp + fn
    )

    accuracy = (
        tp.sum() / matrix.sum()
        if matrix.sum() > 0
        else np.nan
    )

    per_class = {}

    for i, name in enumerate(CLASSES):

        per_class[name] = {
            "iou": float(iou[i]),
            "dice": float(dice[i]),
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "support": int(matrix[i].sum()),
            "true_positive": int(tp[i]),
            "false_positive": int(fp[i]),
            "false_negative": int(fn[i])
        }

    return {
        "pixel_accuracy": float(accuracy),

        "mean_iou": float(
            np.nanmean(iou)
        ),

        "mean_dice": float(
            np.nanmean(dice)
        ),

        "mean_precision": float(
            np.nanmean(precision)
        ),

        "mean_recall": float(
            np.nanmean(recall)
        ),

        "labeled_pixels": int(
            matrix.sum()
        ),

        "per_class": per_class,

        "confusion_matrix": (
            matrix.astype(np.int64).tolist()
        )
    }


# ============================================================
# 14. STATISTIQUES DE LATENCE
# ============================================================

def latency_statistics(latencies):

    values = np.asarray(
        latencies,
        dtype=np.float64
    )

    mean = float(values.mean())

    return {
        "mean_ms": mean,

        "median_ms": float(
            np.median(values)
        ),

        "std_ms": float(
            values.std()
        ),

        "min_ms": float(
            values.min()
        ),

        "max_ms": float(
            values.max()
        ),

        "p95_ms": float(
            np.percentile(values, 95)
        ),

        "p99_ms": float(
            np.percentile(values, 99)
        ),

        "fps": float(
            1000 / mean
        )
    }


# ============================================================
# 15. EVALUATION D'UN MOTEUR
# ============================================================

def evaluate_engine(
    engine_name,
    infer_function,
    records,
    reference_predictions=None
):

    print("\n" + "=" * 65)
    print("EVALUATION :", engine_name)
    print("=" * 65)

    matrices = {
        name: np.zeros(
            (NUM_CLASSES, NUM_CLASSES),
            dtype=np.int64
        )
        for name in TEST_SETS
    }

    empty_masks = {
        name: 0
        for name in TEST_SETS
    }

    agreement = {
        name: {
            "matching_pixels": 0,
            "total_pixels": 0
        }
        for name in TEST_SETS
    }

    predictions = {}

    latencies = []

    matching_pixels = 0
    total_pixels = 0

    warmup_image = preprocess_image(
        records[0]["image_path"]
    )

    print(
        f"Warmup : {WARMUP_RUNS} iterations"
    )

    for _ in range(WARMUP_RUNS):

        logits = infer_function(
            warmup_image
        )

        validate_logits(logits)

    torch.cuda.synchronize()

    start_total = time.perf_counter()

    for index, record in enumerate(records):

        name = record["name"]

        image = preprocess_image(
            record["image_path"]
        )

        torch.cuda.synchronize()

        start = time.perf_counter()

        logits = infer_function(image)

        torch.cuda.synchronize()

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        latencies.append(elapsed)

        validate_logits(logits)

        prediction = np.argmax(
            logits[0],
            axis=0
        ).astype(np.uint8)

        if reference_predictions is None:

            predictions[name] = prediction

        else:

            reference = reference_predictions[name]

            matching_pixels += int(
                (prediction == reference).sum()
            )

            total_pixels += prediction.size

        # Une prediction pour les trois masques
        for set_name in TEST_SETS:

            target = preprocess_mask(
                record["masks"][set_name]
            )

            valid = target != IGNORE_INDEX

            if not valid.any():

                empty_masks[set_name] += 1

                continue

            update_confusion_matrix(
                matrices[set_name],
                prediction,
                target
            )

            if reference_predictions is not None:

                reference = reference_predictions[name]

                agreement[set_name][
                    "matching_pixels"
                ] += int(
                    (
                        prediction[valid]
                        == reference[valid]
                    ).sum()
                )

                agreement[set_name][
                    "total_pixels"
                ] += int(valid.sum())

        if (
            (index + 1) % 25 == 0
            or index + 1 == len(records)
        ):

            print(
                f"{index + 1}/{len(records)} | "
                f"Latency : {elapsed:.3f} ms"
            )

    duration = (
        time.perf_counter() - start_total
    )

    results = {}

    for set_name in TEST_SETS:

        metrics = calculate_metrics(
            matrices[set_name]
        )

        metrics["empty_masks"] = (
            empty_masks[set_name]
        )

        metrics["images"] = len(records)

        metrics["evaluated_images"] = (
            len(records) - empty_masks[set_name]
        )

        metrics["annotation_ratio"] = (
            metrics["labeled_pixels"]
            / (
                len(records)
                * IMAGE_SIZE
                * IMAGE_SIZE
            )
        )

        if reference_predictions is not None:

            counts = agreement[set_name]

            metrics[
                "pytorch_agreement_labeled"
            ] = (
                counts["matching_pixels"]
                / counts["total_pixels"]
                if counts["total_pixels"]
                else None
            )

        results[set_name] = metrics

        print("\n", set_name)

        print(
            f"Accuracy : "
            f"{100 * metrics['pixel_accuracy']:.4f}%"
        )

        print(
            f"Mean IoU : "
            f"{100 * metrics['mean_iou']:.4f}%"
        )

        print(
            f"Mean Dice : "
            f"{100 * metrics['mean_dice']:.4f}%"
        )

        for class_name, values in (
            metrics["per_class"].items()
        ):

            print(
                f"  {class_name:10s} | "
                f"IoU : {100 * values['iou']:.4f}%"
            )

    performance = latency_statistics(
        latencies
    )

    print("\nPerformances")

    print(
        f"Mean latency : "
        f"{performance['mean_ms']:.4f} ms"
    )

    print(
        f"P95 latency : "
        f"{performance['p95_ms']:.4f} ms"
    )

    print(
        f"FPS : {performance['fps']:.2f}"
    )

    report = {
        "engine": engine_name,
        "test_sets": results,
        "performance": performance,
        "duration_seconds": duration
    }

    if reference_predictions is not None:

        score = (
            matching_pixels / total_pixels
        )

        report[
            "pytorch_agreement_all_pixels"
        ] = score

        report[
            "different_pixels"
        ] = total_pixels - matching_pixels

        print(
            f"Agreement with PyTorch : "
            f"{100 * score:.8f}%"
        )

    return report, predictions


# ============================================================
# 16. MATRICES DE CONFUSION
# ============================================================

def plot_confusion_matrix(
    matrix,
    engine_name,
    set_name
):

    matrix = np.asarray(
        matrix,
        dtype=np.float64
    )

    row_sums = matrix.sum(
        axis=1,
        keepdims=True
    )

    normalized = np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(matrix),
        where=row_sums != 0
    )

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    image = ax.imshow(
        normalized,
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    fig.colorbar(image, ax=ax)

    ax.set_xticks(
        range(NUM_CLASSES)
    )

    ax.set_yticks(
        range(NUM_CLASSES)
    )

    ax.set_xticklabels(
        CLASSES,
        rotation=30,
        ha="right"
    )

    ax.set_yticklabels(CLASSES)

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Ground truth")

    ax.set_title(
        f"{engine_name}\n{set_name}"
    )

    for i in range(NUM_CLASSES):

        for j in range(NUM_CLASSES):

            value = normalized[i, j]

            ax.text(
                j,
                i,
                (
                    f"{100 * value:.2f}%"
                    if row_sums[i, 0] > 0
                    else "N/A"
                ),
                ha="center",
                va="center",
                color=(
                    "white"
                    if value > 0.5
                    else "black"
                )
            )

    fig.tight_layout()

    filename = (
        f"confusion_{engine_name}_{set_name}.png"
    )

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ============================================================
# 17. COMPARAISON DES MOTEURS
# ============================================================

def build_summary(reports):

    records = []

    baseline = reports["PyTorch_FP32"]

    for engine_name, report in reports.items():

        for set_name, metrics in (
            report["test_sets"].items()
        ):

            reference = baseline[
                "test_sets"
            ][set_name]

            row = {
                "engine": engine_name,

                "test_set": set_name,

                "images": metrics["images"],

                "empty_masks": (
                    metrics["empty_masks"]
                ),

                "labeled_pixels": (
                    metrics["labeled_pixels"]
                ),

                "annotation_ratio_percent": (
                    100 * metrics["annotation_ratio"]
                ),

                "accuracy_percent": (
                    100 * metrics["pixel_accuracy"]
                ),

                "miou_percent": (
                    100 * metrics["mean_iou"]
                ),

                "dice_percent": (
                    100 * metrics["mean_dice"]
                ),

                "precision_percent": (
                    100 * metrics["mean_precision"]
                ),

                "recall_percent": (
                    100 * metrics["mean_recall"]
                ),

                "miou_delta_pp": (
                    100 * (
                        metrics["mean_iou"]
                        - reference["mean_iou"]
                    )
                ),

                "mean_latency_ms": (
                    report["performance"]["mean_ms"]
                ),

                "p95_latency_ms": (
                    report["performance"]["p95_ms"]
                ),

                "fps": (
                    report["performance"]["fps"]
                )
            }

            for name, values in (
                metrics["per_class"].items()
            ):

                key = name.lower().replace(
                    " ",
                    "_"
                )

                row[f"iou_{key}_percent"] = (
                    100 * values["iou"]
                )

                row[f"iou_delta_{key}_pp"] = (
                    100 * (
                        values["iou"]
                        - reference["per_class"][name]["iou"]
                    )
                )

                row[f"precision_{key}_percent"] = (
                    100 * values["precision"]
                )

                row[f"recall_{key}_percent"] = (
                    100 * values["recall"]
                )

            score = metrics.get(
                "pytorch_agreement_labeled"
            )

            row["agreement_labeled_percent"] = (
                100 * score
                if score is not None
                else 100.0
                if engine_name == "PyTorch_FP32"
                else None
            )

            records.append(row)

    return pd.DataFrame(records)


# ============================================================
# 18. GRAPHIQUES COMPARATIFS
# ============================================================

def plot_comparison(summary):

    engines = summary[
        "engine"
    ].unique().tolist()

    x = np.arange(len(TEST_SETS))

    width = 0.8 / len(engines)

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    for index, engine in enumerate(engines):

        subset = summary[
            summary["engine"] == engine
        ].set_index("test_set")

        values = [
            subset.loc[name, "miou_percent"]
            for name in TEST_SETS
        ]

        offset = (
            index - (len(engines) - 1) / 2
        ) * width

        bars = ax.bar(
            x + offset,
            values,
            width,
            label=engine
        )

        ax.bar_label(
            bars,
            fmt="%.2f",
            fontsize=8,
            padding=3
        )

    ax.set_xticks(x)

    ax.set_xticklabels(
        ["Min1", "Min2", "Min3"]
    )

    ax.set_ylabel("Mean IoU (%)")

    ax.set_title(
        "AI4Mars - Segmentation Quality Comparison"
    )

    ax.set_ylim(0, 110)

    ax.legend()

    ax.grid(
        axis="y",
        alpha=0.25
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "miou_comparison.png",
        dpi=200
    )

    plt.close(fig)

    # Comparaison des latences

    performance = summary.drop_duplicates(
        "engine"
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    bars = ax.bar(
        performance["engine"],
        performance["mean_latency_ms"]
    )

    ax.bar_label(
        bars,
        fmt="%.2f ms",
        padding=3
    )

    ax.set_ylabel("Latency (ms)")

    ax.set_title(
        "Inference Latency Comparison"
    )

    ax.set_ylim(
        0,
        performance["mean_latency_ms"].max()
        * 1.2
    )

    ax.tick_params(
        axis="x",
        rotation=15
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "latency_comparison.png",
        dpi=200
    )

    plt.close(fig)

    # Comparaison des FPS

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    bars = ax.bar(
        performance["engine"],
        performance["fps"]
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3
    )

    ax.set_ylabel("Inference FPS")

    ax.set_title(
        "Inference Throughput Comparison"
    )

    ax.set_ylim(
        0,
        performance["fps"].max() * 1.2
    )

    ax.tick_params(
        axis="x",
        rotation=15
    )

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / "fps_comparison.png",
        dpi=200
    )

    plt.close(fig)

    # Comparaison des classes par ensemble

    for set_name in TEST_SETS:

        subset = summary[
            summary["test_set"] == set_name
        ]

        fig, ax = plt.subplots(
            figsize=(12, 6)
        )

        x = np.arange(NUM_CLASSES)

        for index, engine in enumerate(engines):

            row = subset[
                subset["engine"] == engine
            ].iloc[0]

            values = [
                row["iou_soil_percent"],
                row["iou_bedrock_percent"],
                row["iou_sand_percent"],
                row["iou_big_rock_percent"]
            ]

            offset = (
                index - (len(engines) - 1) / 2
            ) * width

            bars = ax.bar(
                x + offset,
                values,
                width,
                label=engine
            )

            ax.bar_label(
                bars,
                fmt="%.2f",
                fontsize=7,
                padding=2
            )

        ax.set_xticks(x)
        ax.set_xticklabels(CLASSES)

        ax.set_ylabel("IoU (%)")

        ax.set_title(
            f"Per-Class IoU - {set_name}"
        )

        ax.set_ylim(0, 110)

        ax.legend()

        ax.grid(
            axis="y",
            alpha=0.25
        )

        fig.tight_layout()

        fig.savefig(
            OUTPUT_DIR / f"class_iou_{set_name}.png",
            dpi=200
        )

        plt.close(fig)


# ============================================================
# 19. EXPORT JSON
# ============================================================

def clean_json(value):

    if isinstance(value, dict):

        return {
            key: clean_json(item)
            for key, item in value.items()
        }

    if isinstance(value, list):

        return [
            clean_json(item)
            for item in value
        ]

    if isinstance(
        value,
        (float, np.floating)
    ):

        return (
            float(value)
            if np.isfinite(value)
            else None
        )

    if isinstance(value, np.integer):

        return int(value)

    return value


# ============================================================
# 20. PROGRAMME PRINCIPAL
# ============================================================

def main():

    start = time.perf_counter()

    print("=" * 65)
    print("MARS TERRAIN AI")
    print("OFFICIAL ONNX EVALUATION")
    print("=" * 65)

    print("\n[1/7] Verification environnement")

    check_environment()

    print("\n[2/7] Chargement du test officiel")

    records = load_test_dataset()

    reports = {}

    # --------------------------------------------------------
    # PYTORCH FP32
    # --------------------------------------------------------

    print("\n[3/7] Evaluation PyTorch FP32")

    model = load_pytorch_model()

    report, reference_predictions = evaluate_engine(
        "PyTorch_FP32",
        lambda image: infer_pytorch(
            model,
            image
        ),
        records
    )

    reports["PyTorch_FP32"] = report

    del model

    torch.cuda.empty_cache()

    # --------------------------------------------------------
    # ONNX FP32
    # --------------------------------------------------------

    print("\n[4/7] Evaluation ONNX FP32")

    session = create_onnx_session(
        ONNX_FP32,
        use_tf32=False
    )

    report, _ = evaluate_engine(
        "ONNX_FP32",
        lambda image: infer_onnx(
            session,
            image
        ),
        records,
        reference_predictions
    )

    reports["ONNX_FP32"] = report

    del session

    # --------------------------------------------------------
    # ONNX TF32
    # --------------------------------------------------------

    print("\n[5/7] Evaluation ONNX TF32")

    session = create_onnx_session(
        ONNX_FP32,
        use_tf32=True
    )

    report, _ = evaluate_engine(
        "ONNX_TF32",
        lambda image: infer_onnx(
            session,
            image
        ),
        records,
        reference_predictions
    )

    reports["ONNX_TF32"] = report

    del session

    # --------------------------------------------------------
    # ONNX FP16
    # --------------------------------------------------------

    print("\n[6/7] Evaluation ONNX FP16")

    session = create_onnx_session(
        ONNX_FP16,
        use_tf32=False
    )

    report, _ = evaluate_engine(
        "ONNX_FP16",
        lambda image: infer_onnx(
            session,
            image
        ),
        records,
        reference_predictions
    )

    reports["ONNX_FP16"] = report

    del session

    # --------------------------------------------------------
    # RAPPORTS
    # --------------------------------------------------------

    print("\n[7/7] Generation des rapports")

    summary = build_summary(reports)

    summary.to_csv(
        OUTPUT_DIR / "evaluation_summary.csv",
        index=False
    )

    for engine_name, report in reports.items():

        for set_name, metrics in (
            report["test_sets"].items()
        ):

            plot_confusion_matrix(
                metrics["confusion_matrix"],
                engine_name,
                set_name
            )

    plot_comparison(summary)

    elapsed = time.perf_counter() - start

    final_report = {
        "project": "Mars Terrain AI",

        "dataset": "NASA JPL AI4Mars",

        "architecture": "U-Net ResNet34",

        "image_size": IMAGE_SIZE,

        "num_classes": NUM_CLASSES,

        "ignore_index": IGNORE_INDEX,

        "gpu": torch.cuda.get_device_name(0),

        "pytorch_version": torch.__version__,

        "onnxruntime_version": ort.__version__,

        "test_images": len(records),

        "test_sets": TEST_SETS,

        "warmup_runs": WARMUP_RUNS,

        "timing_scope": (
            "Batch 1 inference including input/output "
            "transfers and synchronization, excluding "
            "preprocessing and metric computation."
        ),

        "dataset_limitations": [
            "Original dataset partitions retained.",
            "One exact duplicate between train and validation.",
            "38 acquisition group overlaps with official test.",
            "458 perceptual similarity candidate pairs.",
            "Geographic independence is not established.",
            "Official test results were previously inspected."
        ],

        "results": reports,

        "elapsed_seconds": elapsed
    }

    with open(
        OUTPUT_DIR / "evaluation_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            clean_json(final_report),
            file,
            indent=4,
            allow_nan=False
        )

    # --------------------------------------------------------
    # AFFICHAGE FINAL
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("FINAL COMPARISON")
    print("=" * 65)

    columns = [
        "engine",
        "test_set",
        "accuracy_percent",
        "miou_percent",
        "dice_percent",
        "miou_delta_pp",
        "iou_big_rock_percent",
        "mean_latency_ms",
        "fps"
    ]

    print(
        summary[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nPERFORMANCE SUMMARY")

    for name, report in reports.items():

        performance = report["performance"]

        print(
            f"{name:15s} | "
            f"{performance['mean_ms']:.4f} ms | "
            f"{performance['fps']:.2f} FPS"
        )

    print(
        f"\nTotal duration : "
        f"{elapsed / 60:.2f} min"
    )

    print("Reports :", OUTPUT_DIR)

    print("\nEVALUATION COMPLETE")


if __name__ == "__main__":

    main()
