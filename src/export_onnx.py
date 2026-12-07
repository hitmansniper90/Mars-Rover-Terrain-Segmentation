
import time
import json
from pathlib import Path

import numpy as np
import torch
import onnx
import onnxruntime as ort
import segmentation_models_pytorch as smp


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    ROOT / "outputs" / "training"
    / "checkpoints" / "best_model.pth"
)

EXPORT_DIR = ROOT / "outputs" / "onnx"

ONNX_PATH = EXPORT_DIR / "mars_terrain.onnx"

IMAGE_SIZE = 256
NUM_CLASSES = 4
OPSET_VERSION = 17

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

EXPORT_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(42)


# ============================================================
# 2. CHARGEMENT DU MODELE PYTORCH
# ============================================================

def load_model():

    print("\n[1/6] Chargement du modele PyTorch")

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=NUM_CLASSES,
        activation=None
    )

    # Charger uniquement notre checkpoint de confiance
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()
    model.to(DEVICE)

    print(f"Checkpoint : {CHECKPOINT_PATH}")
    print(f"Epoch : {checkpoint.get('epoch')}")
    print(f"Device : {DEVICE}")

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    print(f"Parametres : {parameters:,}")

    return model


# ============================================================
# 3. EXPORT ONNX
# ============================================================

def export_model(model, dummy_input):

    print("\n[2/6] Export vers ONNX")

    start = time.perf_counter()

    with torch.inference_mode():

        torch.onnx.export(
            model,
            dummy_input,
            str(ONNX_PATH),

            export_params=True,
            opset_version=OPSET_VERSION,
            do_constant_folding=True,

            input_names=["image"],
            output_names=["logits"],

            dynamic_axes={
                "image": {0: "batch_size"},
                "logits": {0: "batch_size"}
            },

            dynamo=False
        )

    duration = time.perf_counter() - start

    print(f"Export termine en {duration:.2f} s")
    print(f"Fichier : {ONNX_PATH}")


# ============================================================
# 4. VALIDATION DE LA STRUCTURE ONNX
# ============================================================

def validate_onnx():

    print("\n[3/6] Validation du fichier ONNX")

    model = onnx.load(str(ONNX_PATH))

    onnx.checker.check_model(model)

    print("Structure ONNX valide")
    print(f"Version IR : {model.ir_version}")

    for opset in model.opset_import:
        print(f"Opset : {opset.version}")

    print(f"Noeuds : {len(model.graph.node)}")


# ============================================================
# 5. INITIALISATION ONNX RUNTIME
# ============================================================

def create_session():

    print("\n[4/6] Initialisation ONNX Runtime")

    # Facilite le chargement des DLL CUDA et cuDNN
    # fournies par PyTorch sous Windows.
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()

    available = ort.get_available_providers()

    print(f"Providers disponibles : {available}")

    providers = ["CPUExecutionProvider"]

    if "CUDAExecutionProvider" in available:

        providers = [
            "CUDAExecutionProvider",
            "CPUExecutionProvider"
        ]

    options = ort.SessionOptions()

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    try:

        session = ort.InferenceSession(
            str(ONNX_PATH),
            sess_options=options,
            providers=providers
        )

    except Exception as error:

        print(f"Erreur initialisation GPU : {error}")
        print("Tentative en mode CPU")

        session = ort.InferenceSession(
            str(ONNX_PATH),
            sess_options=options,
            providers=["CPUExecutionProvider"]
        )

    print(f"Providers actifs : {session.get_providers()}")

    if "CUDAExecutionProvider" not in session.get_providers():

        print("ATTENTION : CUDA non actif dans ONNX Runtime")

    print("\nEntrees du modele :")

    for item in session.get_inputs():

        print(
            f"  {item.name} | "
            f"{item.shape} | {item.type}"
        )

    print("\nSorties du modele :")

    for item in session.get_outputs():

        print(
            f"  {item.name} | "
            f"{item.shape} | {item.type}"
        )

    return session


# ============================================================
# 6. COMPARAISON PYTORCH / ONNX
# ============================================================

def compare_predictions(model, session, dummy_input):

    print("\n[5/6] Comparaison PyTorch / ONNX")

    with torch.inference_mode():

        pytorch_output = (
            model(dummy_input)
            .cpu()
            .numpy()
        )

    onnx_output = session.run(
        ["logits"],
        {
            "image": dummy_input.cpu().numpy()
        }
    )[0]

    print(f"PyTorch shape : {pytorch_output.shape}")
    print(f"ONNX shape    : {onnx_output.shape}")

    if pytorch_output.shape != onnx_output.shape:

        raise RuntimeError(
            "Dimensions de sortie incompatibles"
        )

    if not np.isfinite(onnx_output).all():

        raise RuntimeError(
            "La sortie ONNX contient des NaN ou Inf"
        )

    difference = np.abs(
        pytorch_output - onnx_output
    )

    max_error = float(difference.max())
    mean_error = float(difference.mean())

    pytorch_mask = np.argmax(
        pytorch_output,
        axis=1
    )

    onnx_mask = np.argmax(
        onnx_output,
        axis=1
    )

    agreement = float(
        np.mean(pytorch_mask == onnx_mask) * 100
    )

    numerical_match = bool(
        np.allclose(
            pytorch_output,
            onnx_output,
            rtol=1e-3,
            atol=1e-3
        )
    )

    print(f"Erreur maximale : {max_error:.8f}")
    print(f"Erreur moyenne  : {mean_error:.8f}")
    print(f"Accord des masques : {agreement:.6f}%")

    print(
        f"Equivalence numerique : "
        f"{numerical_match}"
    )

    if numerical_match and agreement >= 99.9:

        print("VALIDATION NUMERIQUE REUSSIE")

    else:

        print("ATTENTION : differences a analyser")

    return {
        "max_absolute_error": max_error,
        "mean_absolute_error": mean_error,
        "mask_agreement_percent": agreement,
        "numerical_match": numerical_match
    }


# ============================================================
# 7. RAPPORT FINAL
# ============================================================

def save_report(session, comparison):

    print("\n[6/6] Rapport final")

    checkpoint_size = (
        CHECKPOINT_PATH.stat().st_size / 1024**2
    )

    onnx_size = (
        ONNX_PATH.stat().st_size / 1024**2
    )

    reduction = (
        1 - onnx_size / checkpoint_size
    ) * 100

    report = {
        "architecture": "U-Net + ResNet34",
        "input_size": [3, IMAGE_SIZE, IMAGE_SIZE],
        "num_classes": NUM_CLASSES,
        "opset_version": OPSET_VERSION,
        "pytorch_version": torch.__version__,
        "onnx_version": onnx.__version__,
        "onnxruntime_version": ort.__version__,
        "providers": session.get_providers(),
        "checkpoint_size_mb": checkpoint_size,
        "onnx_size_mb": onnx_size,
        "file_size_reduction_percent": reduction,
        "validation": comparison
    }

    report_path = EXPORT_DIR / "export_report.json"

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print(f"Checkpoint PyTorch : {checkpoint_size:.2f} MB")
    print(f"Modele ONNX        : {onnx_size:.2f} MB")
    print(f"Reduction fichier  : {reduction:.2f}%")

    print(f"\nRapport : {report_path}")


# ============================================================
# 8. PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 60)
    print("MARS TERRAIN AI - ONNX EXPORT")
    print("=" * 60)

    print(f"PyTorch : {torch.__version__}")
    print(f"ONNX : {onnx.__version__}")
    print(f"ONNX Runtime : {ort.__version__}")

    if DEVICE.type == "cuda":

        print(
            f"GPU : {torch.cuda.get_device_name(0)}"
        )

    model = load_model()

    dummy_input = torch.randn(
        1,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
        device=DEVICE
    )

    export_model(model, dummy_input)

    validate_onnx()

    session = create_session()

    comparison = compare_predictions(
        model,
        session,
        dummy_input
    )

    save_report(session, comparison)

    print("\n" + "=" * 60)
    print("EXPORT ONNX TERMINE")
    print("=" * 60)


if __name__ == "__main__":

    main()
