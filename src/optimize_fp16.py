
import gc
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import onnx
import onnxruntime as ort

from PIL import Image
from onnxconverter_common import float16


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

ONNX_DIR = ROOT / "outputs" / "onnx"

FP32_PATH = ONNX_DIR / "mars_terrain.onnx"

FP16_PATH = ONNX_DIR / "mars_terrain_fp16.onnx"

REPORT_PATH = ONNX_DIR / "fp16_report.json"

IMAGE_DIR = (
    ROOT / "data" / "raw"
    / "ai4mars-dataset-merged-0.6"
    / "msl" / "ncam" / "images" / "edr"
)

IMAGE_SIZE = 256
NUM_IMAGES = 20

WARMUP_RUNS = 20
BENCHMARK_RUNS = 100

SEED = 42

MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)

ONNX_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CONVERSION FP16
# ============================================================

def convert_fp16():

    print("\n[1/6] Conversion ONNX FP32 vers FP16")

    if not FP32_PATH.exists():
        raise FileNotFoundError(FP32_PATH)

    start = time.perf_counter()

    model = onnx.load(str(FP32_PATH))

    model_fp16 = float16.convert_float_to_float16(
        model,
        keep_io_types=True
    )

    onnx.save(
        model_fp16,
        str(FP16_PATH)
    )

    elapsed = time.perf_counter() - start

    print(f"Conversion : {elapsed:.2f} s")
    print(f"Fichier : {FP16_PATH}")


# ============================================================
# 3. VALIDATION DE LA STRUCTURE
# ============================================================

def validate_structure():

    print("\n[2/6] Validation de la structure ONNX")

    onnx.checker.check_model(str(FP16_PATH))

    model = onnx.load(str(FP16_PATH))

    fp16_weights = sum(
        initializer.data_type == onnx.TensorProto.FLOAT16
        for initializer in model.graph.initializer
    )

    fp32_weights = sum(
        initializer.data_type == onnx.TensorProto.FLOAT
        for initializer in model.graph.initializer
    )

    print("Structure ONNX valide")
    print(f"Noeuds : {len(model.graph.node)}")
    print(f"Tenseurs FP16 : {fp16_weights}")
    print(f"Tenseurs FP32 : {fp32_weights}")

    if fp16_weights == 0:
        raise RuntimeError("Conversion FP16 non effective")


# ============================================================
# 4. CREATION DES SESSIONS CUDA
# ============================================================

def create_session(path, tf32=False):

    options = ort.SessionOptions()

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    providers = [
        (
            "CUDAExecutionProvider",
            {
                "device_id": 0,
                "use_tf32": int(tf32)
            }
        ),
        "CPUExecutionProvider"
    ]

    session = ort.InferenceSession(
        str(path),
        sess_options=options,
        providers=providers
    )

    if "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError("CUDA non actif")

    session.disable_fallback()

    print("Providers :", session.get_providers())

    print(
        "TF32 :",
        session.get_provider_options()
        .get("CUDAExecutionProvider", {})
        .get("use_tf32")
    )

    return session


# ============================================================
# 5. PREPARATION DES IMAGES
# ============================================================

def prepare_images():

    print("\n[3/6] Preparation des images")

    extensions = {
        ".jpg", ".jpeg", ".png",
        ".bmp", ".tif", ".tiff"
    }

    paths = sorted([
        path for path in IMAGE_DIR.rglob("*")
        if path.is_file()
        and path.suffix.lower() in extensions
    ])

    if not paths:
        raise RuntimeError("Aucune image trouvee")

    rng = np.random.default_rng(SEED)

    indices = rng.choice(
        len(paths),
        size=min(NUM_IMAGES, len(paths)),
        replace=False
    )

    inputs = []

    for index in indices:

        path = paths[int(index)]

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

        image = np.ascontiguousarray(
            image,
            dtype=np.float32
        )

        inputs.append(image)

    print(f"Images preparees : {len(inputs)}")

    return inputs


# ============================================================
# 6. INFERENCE
# ============================================================

def predict(session, image):

    output = session.run(
        ["logits"],
        {"image": image}
    )[0]

    return output


# ============================================================
# 7. VALIDATION NUMERIQUE
# ============================================================

def validate_predictions(inputs):

    print("\n[4/6] Validation FP32 / FP16")

    session_fp32 = create_session(
        FP32_PATH,
        tf32=False
    )

    references = [
        predict(session_fp32, image)
        for image in inputs
    ]

    del session_fp32
    gc.collect()

    session_fp16 = create_session(
        FP16_PATH,
        tf32=False
    )

    mean_errors = []
    max_errors = []
    agreements = []

    total_pixels = 0
    different_pixels = 0

    class_total = np.zeros(4, dtype=np.int64)
    class_different = np.zeros(4, dtype=np.int64)

    for index, image in enumerate(inputs):

        output_fp32 = references[index]

        output_fp16 = predict(
            session_fp16,
            image
        )

        if output_fp32.shape != output_fp16.shape:
            raise RuntimeError("Dimensions incompatibles")

        if not np.isfinite(output_fp32).all():
            raise RuntimeError("Reference non finie")

        if not np.isfinite(output_fp16).all():
            raise RuntimeError("Sortie FP16 non finie")

        difference = np.abs(
            output_fp32 - output_fp16
        )

        mask_fp32 = np.argmax(
            output_fp32,
            axis=1
        )

        mask_fp16 = np.argmax(
            output_fp16,
            axis=1
        )

        different = mask_fp32 != mask_fp16

        agreement = float(
            np.mean(~different) * 100
        )

        mean_errors.append(
            float(difference.mean())
        )

        max_errors.append(
            float(difference.max())
        )

        agreements.append(agreement)

        total_pixels += mask_fp32.size

        different_pixels += int(
            different.sum()
        )

        for class_id in range(4):

            class_mask = mask_fp32 == class_id

            class_total[class_id] += int(
                class_mask.sum()
            )

            class_different[class_id] += int(
                (class_mask & different).sum()
            )

        print(
            f"[{index + 1:02d}/{len(inputs)}] "
            f"Accord : {agreement:.6f}% | "
            f"Erreur : {difference.mean():.8f}"
        )

    class_names = [
        "Soil",
        "Bedrock",
        "Sand",
        "Big Rock"
    ]

    class_agreement = {}

    for index, name in enumerate(class_names):

        count = int(class_total[index])

        class_agreement[name] = (
            float(
                100 * (
                    1 - class_different[index] / count
                )
            )
            if count > 0 else None
        )

    report = {
        "images": len(inputs),
        "total_pixels": total_pixels,
        "different_pixels": different_pixels,
        "mean_absolute_error": float(
            np.mean(mean_errors)
        ),
        "max_absolute_error": max(max_errors),
        "mean_mask_agreement": float(
            np.mean(agreements)
        ),
        "minimum_mask_agreement": min(agreements),
        "class_agreement_percent": class_agreement
    }

    print("\nRESULTATS DE VALIDATION")

    print(json.dumps(report, indent=4))

    if report["mean_mask_agreement"] >= 99.9:
        print("\nOBJECTIF GLOBAL ATTEINT")
    else:
        print("\nATTENTION : differences a analyser")

    del session_fp16
    gc.collect()

    return report


# ============================================================
# 8. BENCHMARK
# ============================================================

def benchmark(name, path, inputs, tf32=False):

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    session = create_session(
        path,
        tf32=tf32
    )

    for index in range(WARMUP_RUNS):

        output = predict(
            session,
            inputs[index % len(inputs)]
        )

        if not np.isfinite(output).all():
            raise RuntimeError("Sortie non finie")

    times = []

    for index in range(BENCHMARK_RUNS):

        image = inputs[index % len(inputs)]

        start = time.perf_counter()

        output = predict(session, image)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        times.append(elapsed)

    times = np.asarray(times)

    result = {
        "engine": name,
        "mean_ms": float(times.mean()),
        "median_ms": float(np.median(times)),
        "min_ms": float(times.min()),
        "max_ms": float(times.max()),
        "p95_ms": float(
            np.percentile(times, 95)
        ),
        "fps": float(1000 / times.mean())
    }

    print(json.dumps(result, indent=4))

    del session
    gc.collect()

    return result


# ============================================================
# 9. RAPPORT FINAL
# ============================================================

def save_report(validation, benchmarks):

    print("\n[6/6] Rapport final")

    fp32_size = FP32_PATH.stat().st_size / 1024**2

    fp16_size = FP16_PATH.stat().st_size / 1024**2

    reduction = (
        1 - fp16_size / fp32_size
    ) * 100

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "onnxruntime": ort.__version__,
        "cuda": torch.version.cuda,
        "image_size": IMAGE_SIZE,
        "batch_size": 1,
        "seed": SEED,
        "warmup_runs": WARMUP_RUNS,
        "benchmark_runs": BENCHMARK_RUNS,
        "fp32_size_mb": fp32_size,
        "fp16_size_mb": fp16_size,
        "size_reduction_percent": reduction,
        "validation": validation,
        "benchmarks": benchmarks
    }

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print(f"FP32 : {fp32_size:.2f} MB")
    print(f"FP16 : {fp16_size:.2f} MB")
    print(f"Reduction : {reduction:.2f}%")

    print("\nCOMPARAISON DES PERFORMANCES")

    for result in sorted(
        benchmarks,
        key=lambda item: item["mean_ms"]
    ):

        print(
            f"{result['engine']:22s} | "
            f"{result['mean_ms']:8.3f} ms | "
            f"{result['fps']:8.2f} FPS"
        )

    print(f"\nRapport : {REPORT_PATH}")


# ============================================================
# 10. PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 60)
    print("MARS TERRAIN AI - FP16 OPTIMIZATION")
    print("=" * 60)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponible")

    print("GPU :", torch.cuda.get_device_name(0))

    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()

    convert_fp16()

    validate_structure()

    inputs = prepare_images()

    validation = validate_predictions(inputs)

    print("\n[5/6] Benchmark des performances")

    benchmarks = [
        benchmark(
            "ONNX CUDA FP32",
            FP32_PATH,
            inputs,
            tf32=False
        ),

        benchmark(
            "ONNX CUDA TF32",
            FP32_PATH,
            inputs,
            tf32=True
        ),

        benchmark(
            "ONNX CUDA FP16",
            FP16_PATH,
            inputs,
            tf32=False
        )
    ]

    save_report(
        validation,
        benchmarks
    )

    print("\nOPTIMISATION FP16 TERMINEE")


if __name__ == "__main__":

    main()
