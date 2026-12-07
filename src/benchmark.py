
import gc
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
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

OUTPUT_DIR = ROOT / "outputs" / "benchmark"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 256
NUM_CLASSES = 4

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

torch.manual_seed(SEED)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA indisponible")

torch.backends.cudnn.benchmark = False


# ============================================================
# 2. PREPARATION DES IMAGES
# ============================================================

def prepare_images():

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
        size=min(20, len(paths)),
        replace=False
    )

    inputs = []

    for index in indices:

        with Image.open(paths[int(index)]) as image:

            image = np.array(
                image.convert("RGB")
            )

        image = cv2.resize(
            image,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_LINEAR
        )

        image = image.astype(np.float32) / 255.0

        image = (image - MEAN) / STD

        image = image.transpose(2, 0, 1)

        image = np.expand_dims(image, axis=0)

        inputs.append(
            np.ascontiguousarray(
                image,
                dtype=np.float32
            )
        )

    print(f"Images preparees : {len(inputs)}")

    return inputs


# ============================================================
# 3. CHARGEMENT PYTORCH
# ============================================================

def load_pytorch_model(device, fp16=False):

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

    model.eval()
    model.to(device)

    if fp16:
        model.half()

    return model


# ============================================================
# 4. CONFIGURATION TF32
# ============================================================

def configure_tf32(enabled):

    torch.set_float32_matmul_precision(
        "high" if enabled else "highest"
    )

    torch.backends.cuda.matmul.allow_tf32 = enabled

    torch.backends.cudnn.allow_tf32 = enabled


# ============================================================
# 5. SESSION ONNX RUNTIME
# ============================================================

def create_onnx_session(device, tf32=False):

    options = ort.SessionOptions()

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    if device == "cuda":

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

    else:

        providers = ["CPUExecutionProvider"]

    session = ort.InferenceSession(
        str(ONNX_PATH),
        sess_options=options,
        providers=providers
    )

    if device == "cuda":

        if (
            "CUDAExecutionProvider"
            not in session.get_providers()
        ):
            raise RuntimeError("ONNX CUDA non actif")

    session.disable_fallback()

    print("Providers :", session.get_providers())

    return session


# ============================================================
# 6. STATISTIQUES DE LATENCE
# ============================================================

def compute_statistics(times):

    times = np.asarray(
        times,
        dtype=np.float64
    )

    mean = float(times.mean())

    return {
        "mean_ms": mean,
        "median_ms": float(np.median(times)),
        "min_ms": float(times.min()),
        "max_ms": float(times.max()),
        "p95_ms": float(np.percentile(times, 95)),
        "std_ms": float(times.std()),
        "fps": float(1000 / mean)
    }


# ============================================================
# 7. MOTEUR DE BENCHMARK
# ============================================================

def run_benchmark(name, inference_function, inputs):

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    print(f"Warmup : {WARMUP_RUNS}")

    for index in range(WARMUP_RUNS):

        output = inference_function(
            inputs[index % len(inputs)]
        )

        if not np.isfinite(output).all():
            raise RuntimeError("Sortie non finie")

    print(f"Benchmark : {BENCHMARK_RUNS}")

    times = []

    for index in range(BENCHMARK_RUNS):

        image = inputs[index % len(inputs)]

        start = time.perf_counter()

        output = inference_function(image)

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        times.append(elapsed)

    statistics = compute_statistics(times)

    statistics["engine"] = name

    print(
        f"Mean   : {statistics['mean_ms']:.4f} ms"
    )

    print(
        f"Median : {statistics['median_ms']:.4f} ms"
    )

    print(
        f"P95    : {statistics['p95_ms']:.4f} ms"
    )

    print(
        f"FPS    : {statistics['fps']:.2f}"
    )

    return statistics


# ============================================================
# 8. BENCHMARK PYTORCH
# ============================================================

def benchmark_pytorch(
    name,
    inputs,
    device,
    tf32=False,
    fp16=False
):

    configure_tf32(tf32)

    model = load_pytorch_model(
        device=device,
        fp16=fp16
    )

    def inference(image):

        tensor = torch.from_numpy(image)

        dtype = (
            torch.float16
            if fp16
            else torch.float32
        )

        tensor = tensor.to(
            device=device,
            dtype=dtype
        )

        with torch.inference_mode():

            output = model(tensor)

        return output.cpu().numpy()

    result = run_benchmark(
        name,
        inference,
        inputs
    )

    del inference
    del model

    gc.collect()
    torch.cuda.empty_cache()

    return result


# ============================================================
# 9. BENCHMARK ONNX RUNTIME
# ============================================================

def benchmark_onnx(
    name,
    inputs,
    device,
    tf32=False
):

    session = create_onnx_session(
        device=device,
        tf32=tf32
    )

    def inference(image):

        return session.run(
            ["logits"],
            {"image": image}
        )[0]

    result = run_benchmark(
        name,
        inference,
        inputs
    )

    del inference
    del session

    gc.collect()
    torch.cuda.empty_cache()

    return result


# ============================================================
# 10. SAUVEGARDE DES RESULTATS
# ============================================================

def save_results(results):

    reference = next(
        item["mean_ms"]
        for item in results
        if item["engine"] == "PyTorch CPU FP32"
    )

    for item in results:

        item["speedup_vs_cpu"] = (
            reference / item["mean_ms"]
        )

    dataframe = pd.DataFrame(results)

    dataframe = dataframe.sort_values(
        "mean_ms"
    )

    csv_path = OUTPUT_DIR / "benchmark_results.csv"

    dataframe.to_csv(
        csv_path,
        index=False
    )

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "pytorch": torch.__version__,
        "onnxruntime": ort.__version__,
        "cuda": torch.version.cuda,
        "batch_size": 1,
        "image_size": IMAGE_SIZE,
        "warmup_runs": WARMUP_RUNS,
        "benchmark_runs": BENCHMARK_RUNS,
        "seed": SEED,
        "results": results
    }

    json_path = OUTPUT_DIR / "benchmark_report.json"

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print("\n" + "=" * 80)
    print("RESULTATS FINAUX")
    print("=" * 80)

    columns = [
        "engine",
        "mean_ms",
        "median_ms",
        "p95_ms",
        "fps",
        "speedup_vs_cpu"
    ]

    print(
        dataframe[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}"
        )
    )

    print("\nCSV :", csv_path)
    print("JSON :", json_path)


# ============================================================
# 11. PROGRAMME PRINCIPAL
# ============================================================

def main():

    print("=" * 65)
    print("MARS TERRAIN AI - INFERENCE BENCHMARK")
    print("=" * 65)

    print("PyTorch :", torch.__version__)
    print("CUDA :", torch.version.cuda)
    print("ONNX Runtime :", ort.__version__)
    print("GPU :", torch.cuda.get_device_name(0))

    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()

    inputs = prepare_images()

    results = []

    results.append(
        benchmark_pytorch(
            "PyTorch CPU FP32",
            inputs,
            device="cpu"
        )
    )

    results.append(
        benchmark_pytorch(
            "PyTorch CUDA FP32",
            inputs,
            device="cuda",
            tf32=False
        )
    )

    results.append(
        benchmark_pytorch(
            "PyTorch CUDA TF32",
            inputs,
            device="cuda",
            tf32=True
        )
    )

    results.append(
        benchmark_pytorch(
            "PyTorch CUDA FP16",
            inputs,
            device="cuda",
            fp16=True
        )
    )

    results.append(
        benchmark_onnx(
            "ONNX CPU FP32",
            inputs,
            device="cpu"
        )
    )

    results.append(
        benchmark_onnx(
            "ONNX CUDA FP32",
            inputs,
            device="cuda",
            tf32=False
        )
    )

    results.append(
        benchmark_onnx(
            "ONNX CUDA TF32",
            inputs,
            device="cuda",
            tf32=True
        )
    )

    save_results(results)

    print("\nBENCHMARK TERMINE")


if __name__ == "__main__":

    main()
