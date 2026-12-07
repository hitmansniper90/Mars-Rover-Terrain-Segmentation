
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import onnxruntime as ort
import segmentation_models_pytorch as smp

from PIL import Image


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    ROOT / "outputs" / "training"
    / "checkpoints" / "best_model.pth"
)

ONNX_PATH = (
    ROOT / "outputs" / "onnx"
    / "mars_terrain.onnx"
)

IMAGE_DIR = (
    ROOT / "data" / "raw"
    / "ai4mars-dataset-merged-0.6"
    / "msl" / "ncam" / "images" / "edr"
)

REPORT_PATH = (
    ROOT / "outputs" / "onnx"
    / "validation_report.json"
)

IMAGE_SIZE = 256
NUM_IMAGES = 20
NUM_CLASSES = 4

MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)

torch.manual_seed(42)

rng = np.random.default_rng(42)


# ============================================================
# 2. CONFIGURATION FP32 STRICTE
# ============================================================

if not torch.cuda.is_available():
    raise RuntimeError("CUDA indisponible")

torch.set_float32_matmul_precision("highest")

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

torch.backends.cudnn.benchmark = False

print("PyTorch TF32 Matmul :",
      torch.backends.cuda.matmul.allow_tf32)

print("PyTorch TF32 cuDNN :",
      torch.backends.cudnn.allow_tf32)


# ============================================================
# 3. CHARGEMENT PYTORCH
# ============================================================

def load_model(device):

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=NUM_CLASSES,
        activation=None
    )

    # Checkpoint local de confiance uniquement
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.to(device)
    model.eval()

    return model


# ============================================================
# 4. SESSIONS ONNX
# ============================================================

def create_onnx_session(use_tf32):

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
        str(ONNX_PATH),
        sess_options=options,
        providers=providers
    )

    if "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError("ONNX CUDA non actif")

    session.disable_fallback()

    print("\nONNX providers :", session.get_providers())

    cuda_options = session.get_provider_options().get(
        "CUDAExecutionProvider", {}
    )

    print("TF32 demande :", use_tf32)
    print("TF32 effectif :", cuda_options.get("use_tf32"))

    return session


# ============================================================
# 5. CHARGEMENT DES IMAGES
# ============================================================

def select_images():

    extensions = {
        ".jpg", ".jpeg", ".png",
        ".tif", ".tiff", ".bmp"
    }

    images = sorted([
        path
        for path in IMAGE_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in extensions
    ])

    if not images:
        raise RuntimeError(
            f"Aucune image dans {IMAGE_DIR}"
        )

    count = min(NUM_IMAGES, len(images))

    indices = rng.choice(
        len(images),
        size=count,
        replace=False
    )

    selected = [
        images[int(index)]
        for index in indices
    ]

    print(f"\nImages disponibles : {len(images)}")
    print(f"Images selectionnees : {count}")

    return selected


def preprocess(path):

    with Image.open(path) as image:
        image = np.array(image.convert("RGB"))

    image = cv2.resize(
        image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    image = image.astype(np.float32) / 255.0

    image = (image - MEAN) / STD

    image = image.transpose(2, 0, 1)

    image = np.expand_dims(image, axis=0)

    return np.ascontiguousarray(
        image,
        dtype=np.float32
    )


# ============================================================
# 6. INFERENCE
# ============================================================

def predict_pytorch(model, image, device):

    tensor = torch.from_numpy(image).to(device)

    with torch.inference_mode():

        output = model(tensor)

    return output.cpu().numpy()


def predict_onnx(session, image):

    return session.run(
        ["logits"],
        {"image": image}
    )[0]


# ============================================================
# 7. COMPARAISON
# ============================================================

def compare(reference, prediction):

    if reference.shape != prediction.shape:
        raise RuntimeError("Dimensions incompatibles")

    if not np.isfinite(reference).all():
        raise RuntimeError("Reference non finie")

    if not np.isfinite(prediction).all():
        raise RuntimeError("Prediction non finie")

    difference = np.abs(
        reference - prediction
    )

    mask_ref = np.argmax(reference, axis=1)
    mask_pred = np.argmax(prediction, axis=1)

    agreement = np.mean(
        mask_ref == mask_pred
    ) * 100

    return {
        "max_error": float(difference.max()),
        "mean_error": float(difference.mean()),
        "mask_agreement": float(agreement),
        "different_pixels": int(
            np.sum(mask_ref != mask_pred)
        ),
        "allclose": bool(
            np.allclose(
                reference,
                prediction,
                rtol=1e-3,
                atol=1e-3
            )
        )
    }


# ============================================================
# 8. RAPPORT GLOBAL
# ============================================================

def summarize(results):

    return {
        "images": len(results),

        "max_absolute_error": max(
            item["max_error"]
            for item in results
        ),

        "mean_absolute_error": float(
            np.mean([
                item["mean_error"]
                for item in results
            ])
        ),

        "mean_mask_agreement": float(
            np.mean([
                item["mask_agreement"]
                for item in results
            ])
        ),

        "minimum_mask_agreement": min(
            item["mask_agreement"]
            for item in results
        ),

        "total_different_pixels": sum(
            item["different_pixels"]
            for item in results
        ),

        "allclose_passed_images": sum(
            item["allclose"]
            for item in results
        )
    }


# ============================================================
# 9. PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 65)
    print("MARS TERRAIN AI - ADVANCED ONNX VALIDATION")
    print("=" * 65)

    print("GPU :", torch.cuda.get_device_name(0))

    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()

    print("\nChargement des modeles...")

    model_cpu = load_model("cpu")
    model_cuda = load_model("cuda")

    session_tf32 = create_onnx_session(True)

    session_fp32 = create_onnx_session(False)

    images = select_images()

    results = {
        "pytorch_cuda_fp32": [],
        "onnx_cuda_tf32": [],
        "onnx_cuda_fp32": []
    }

    image_reports = []

    for index, path in enumerate(images, start=1):

        image = preprocess(path)

        reference = predict_pytorch(
            model_cpu,
            image,
            "cpu"
        )

        pytorch_cuda = predict_pytorch(
            model_cuda,
            image,
            "cuda"
        )

        onnx_tf32 = predict_onnx(
            session_tf32,
            image
        )

        onnx_fp32 = predict_onnx(
            session_fp32,
            image
        )

        comparisons = {
            "pytorch_cuda_fp32": compare(
                reference, pytorch_cuda
            ),

            "onnx_cuda_tf32": compare(
                reference, onnx_tf32
            ),

            "onnx_cuda_fp32": compare(
                reference, onnx_fp32
            )
        }

        for key, value in comparisons.items():

            results[key].append(value)

        image_reports.append({
            "image": str(path.relative_to(ROOT)),
            "comparisons": comparisons
        })

        print(
            f"[{index:02d}/{len(images)}] "
            f"{path.name}"
        )

        for key, value in comparisons.items():

            print(
                f"  {key:22s} | "
                f"Accord : "
                f"{value['mask_agreement']:.5f}% | "
                f"Erreur : "
                f"{value['mean_error']:.8f}"
            )

    print("\n" + "=" * 65)
    print("RESULTATS GLOBAUX")
    print("=" * 65)

    report = {}

    for name, values in results.items():

        summary = summarize(values)

        report[name] = summary

        print(f"\n{name}")

        for key, value in summary.items():

            if isinstance(value, float):

                print(f"  {key}: {value:.8f}")

            else:

                print(f"  {key}: {value}")

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            {
                "reference": "PyTorch CPU FP32",
                "seed": 42,
                "summary": report,
                "per_image": image_reports
            },
            file,
            indent=4
        )

    print(f"\nRapport sauvegarde : {REPORT_PATH}")

    print("\nVALIDATION TERMINEE")


if __name__ == "__main__":

    main()
