# MARS TERRAIN AI

**Martian terrain semantic segmentation | Deep learning | GPU-accelerated inference**

A research-oriented portfolio prototype for rover terrain perception using Curiosity Navcam imagery from NASA/JPL AI4Mars. It combines a U-Net segmentation network, ONNX deployment and an interactive Streamlit dashboard. It is not a validated autonomous navigation system.

## Architecture

```mermaid
flowchart TD
    A[Curiosity Navcam image] --> B[RGB conversion and resize 256 x 256]
    B --> C[ImageNet normalization]
    C --> D[U-Net with ResNet34 encoder]
    D --> E[PyTorch FP32]
    D --> F[ONNX FP32 / TF32 / FP16]
    E --> G[Class mask and softmax confidence]
    F --> G
    G --> H[Streamlit dashboard and exports]
```

| Class ID | Terrain |
|---|---|
| 0 | Soil |
| 1 | Bedrock |
| 2 | Sand |
| 3 | Big Rock |
| 255 | Unlabeled (ignored during training and evaluation) |

## Application Dashboard

![Mars Terrain AI Dashboard](docs/images/dashboard.png)

## Dataset and training

- Dataset: AI4Mars, MSL Navcam, merged 0.6 dataset.
- 15,901 valid development samples: 12,810 training and 3,091 validation images.
- Approximate acquisition-group split, seed 42.
- U-Net with ImageNet-pretrained ResNet34 encoder; 24,436,804 parameters.
- Input: 256 × 256 RGB; batch size 4.
- Class-weighted training and combined cross-entropy/Dice loss.
- Best validation mIoU: **82.26%**, epoch 15.

![Training mIoU](outputs/training/miou_curve.png)

## Evaluation

Reported results on the three official annotation-agreement subsets (322 images each; the subsets contain the same images with different annotation masks).

| Engine | Min1 mIoU | Min2 mIoU | Min3 mIoU |
|---|---:|---:|---:|
| PyTorch FP32 | 67.81% | 72.72% | 82.54% |
| ONNX FP32 | 67.81% | 72.72% | 82.54% |
| ONNX TF32 | 67.81% | 72.72% | 82.55% |
| ONNX FP16 | 67.82% | 72.72% | 82.57% |

![Engine accuracy comparison](outputs/evaluation_onnx/miou_comparison.png)

FP16 per-class IoU on Min3: Soil 98.00%, Bedrock 93.91%, Sand 96.52%, Big Rock 41.84%. Small differences between engines are not evidence of improved accuracy.

## GPU inference optimization

Measured on an NVIDIA GeForce RTX 3060 Laptop GPU (6 GB VRAM), Windows, Python 3.12.1, PyTorch 2.7.1 CUDA 12.8 and ONNX Runtime GPU 1.22.0.

| Engine | Mean latency (ms) | Estimated inference FPS |
|---|---:|---:|
| PyTorch FP32 | 21.76 | 45.95 |
| ONNX FP32 | 19.40 | 51.54 |
| ONNX TF32 | 17.26 | 57.94 |
| ONNX FP16 | 16.46 | 60.77 |

![Latency comparison](outputs/evaluation_onnx/latency_comparison.png)

In a separate warmed-up microbenchmark (batch 1, 20 warm-up runs and 100 timed runs), ONNX FP16 achieved 5.336 ms mean latency (187.42 estimated inference FPS). These measurements are not end-to-end video or dashboard throughput and should not be directly compared across protocols.

FP16 reduces ONNX model size from 93.22 MiB to 46.64 MiB (49.96% reduction). On a 20-image numerical validation sample, FP16 and ONNX FP32 predicted the same class for 99.9615% of pixels. This is agreement, not ground-truth accuracy.

## Installation (Windows / NVIDIA GPU)

Download the repository ZIP from GitHub and extract it. Open PowerShell in the extracted project directory. Git is not required.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

A compatible NVIDIA driver and CUDA 12 / cuDNN 9 runtime dependencies are required for CUDA inference. The requirements are based on the working development environment; a clean installation has not yet been independently verified.

### Model files

Model distribution is planned through GitHub Releases, subject to redistribution rights verification. Place the corresponding files at these paths before launching the application:

```text
outputs/training/checkpoints/best_model.pth
outputs/onnx/mars_terrain.onnx
outputs/onnx/mars_terrain_fp16.onnx
```

Only load trusted PyTorch checkpoints. FP32 and TF32 use the same FP32 ONNX file.

### Run the dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501 and upload a Martian terrain image. Select an inference engine, inspect the predicted mask, overlay and confidence map, and export the results as PNG or CSV.

## Reproduce the research pipeline

Obtain the AI4Mars dataset from its original publisher and extract it under `data/raw/ai4mars-dataset-merged-0.6/`. The raw dataset and generated split files are not included in this repository.

Run the following scripts from the project root using the configured Python environment:

```powershell
python src/analyze_dataset.py
python src/split_dataset.py
python src/train.py
python src/evaluate.py
python src/export_onnx.py
python src/validate_onnx.py
python src/benchmark.py
python src/optimize_fp16.py
python src/evaluate_onnx.py
python src/audit_dataset.py
```

Check script configuration and output paths before running. Training may overwrite existing experiment artifacts; back them up first.

## Scientific limitations

- The dataset audit found no exact filename overlap between development and official test sets, but 30 training/test and 8 validation/test acquisition-group overlaps, plus perceptual near-duplicate candidates. Geographic independence is not established.
- One exact duplicate pair was identified between training and validation. The baseline was not retrained on a cleaned split.
- The official test results should therefore be interpreted with caution, not as a fully independent generalization estimate.
- Big Rock is underrepresented and remains the most difficult class.
- Unlabeled pixels are ignored in evaluation; higher agreement subsets cover fewer pixels.
- Sky and rover components may be incorrectly assigned to terrain classes. Softmax confidence is not calibrated.
- No real rover deployment, safety certification or autonomous navigation validation has been performed.

## Roadmap

- Stricter scene-disjoint dataset partitioning and retraining.
- Improved rare-class segmentation.
- TensorRT and NVIDIA Jetson deployment.
- ROS 2 / Gazebo integration and video inference.

## Acknowledgments and licensing

Dataset: [NASA/JPL AI4Mars](https://github.com/nasa-jpl/AI4Mars). This independent project is not affiliated with or endorsed by NASA or JPL.

Code license and model/data redistribution terms must be finalized before public release. Third-party datasets, libraries and pretrained weights retain their respective terms.
