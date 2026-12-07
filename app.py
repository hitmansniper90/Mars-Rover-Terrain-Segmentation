
import io
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import segmentation_models_pytorch as smp
import plotly.express as px
import onnxruntime as ort

from PIL import Image


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

CHECKPOINT_PATH = (
    ROOT / "outputs" / "training"
    / "checkpoints" / "best_model.pth"
)

ONNX_DIR = ROOT / "outputs" / "onnx"
ENGINES = ["ONNX CUDA FP16", "ONNX CUDA TF32", "ONNX CUDA FP32", "PyTorch Reference"]

IMAGE_SIZE = 256
NUM_CLASSES = 4

CLASS_NAMES = [
    "Soil",
    "Bedrock",
    "Sand",
    "Big Rock"
]

CLASS_COLORS = np.array([
    [148, 102, 60],
    [153, 157, 167],
    [229, 195, 75],
    [199, 53, 53]
], dtype=np.uint8)

HEX_COLORS = [
    "#94663C",
    "#999DA7",
    "#E5C34B",
    "#C73535"
]

MEAN = np.array(
    [0.485, 0.456, 0.406],
    dtype=np.float32
)

STD = np.array(
    [0.229, 0.224, 0.225],
    dtype=np.float32
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. CONFIGURATION STREAMLIT
# ============================================================

st.set_page_config(
    page_title="Mars Terrain AI",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: #E5E7EB;
}

[data-testid="stSidebar"] {
    background-color: #111827;
}

[data-testid="stMetric"] {
    background-color: #172033;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #293548;
}

[data-testid="stMetricValue"] {
    color: #F59E0B;
}

h1, h2, h3 {
    color: #F1F5F9;
}

.stButton > button {
    background-color: #C2410C;
    color: white;
    border-radius: 8px;
    border: none;
    width: 100%;
}

.stDownloadButton > button {
    border-radius: 8px;
    width: 100%;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. CHARGEMENT DU MODELE
# ============================================================

@st.cache_resource
def load_model(engine):

    if engine != "PyTorch Reference":
        path = ONNX_DIR / ("mars_terrain_fp16.onnx" if engine == ENGINES[0] else "mars_terrain.onnx")
        if not path.exists():
            raise FileNotFoundError(path)
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("ONNX CUDA unavailable. Select PyTorch Reference for CPU inference.")
        session = ort.InferenceSession(str(path), providers=[("CUDAExecutionProvider", {"device_id": 0, "use_tf32": int(engine == ENGINES[1])}), "CPUExecutionProvider"])
        if session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("ONNX CUDA initialization failed.")
        return session, {"epoch": None, "best_miou": None}

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint introuvable : {CHECKPOINT_PATH}"
        )

    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=NUM_CLASSES,
        activation=None
    )

    # Charger uniquement un checkpoint de confiance
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(DEVICE)
    model.eval()

    metadata = {
        "epoch": checkpoint.get("epoch"),
        "best_miou": checkpoint.get("best_miou")
    }

    return model, metadata


# ============================================================
# 4. PRETRAITEMENT
# ============================================================

def preprocess_image(image):

    image = image.convert("RGB")
    original = np.array(image)

    resized = cv2.resize(
        original,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_LINEAR
    )

    normalized = resized.astype(np.float32) / 255.0

    normalized = (normalized - MEAN) / STD

    tensor = torch.from_numpy(
        normalized.transpose(2, 0, 1)
    ).float()

    tensor = tensor.unsqueeze(0)

    return original, tensor


# ============================================================
# 5. INFERENCE
# ============================================================

def predict(model, image, engine):
    original, tensor = preprocess_image(image)
    height, width = original.shape[:2]
    if engine == "PyTorch Reference" and DEVICE.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    if engine == "PyTorch Reference":
        with torch.inference_mode():
            logits = model(tensor.to(DEVICE)).cpu().numpy()
    else:
        logits = model.run(None, {model.get_inputs()[0].name: np.ascontiguousarray(tensor.numpy(), dtype=np.float32)})[0]
    inference_time = (time.perf_counter() - start) * 1000
    logits = logits.astype(np.float32, copy=False)
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities = exp / exp.sum(axis=1, keepdims=True)
    prediction = probabilities.argmax(axis=1)[0].astype(np.uint8)
    confidence = probabilities.max(axis=1)[0]
    prediction = cv2.resize(prediction, (width, height), interpolation=cv2.INTER_NEAREST)
    confidence = cv2.resize(confidence, (width, height), interpolation=cv2.INTER_NEAREST)
    return original, prediction, confidence, inference_time


# ============================================================
# 6. VISUALISATION
# ============================================================

def create_colored_mask(prediction):

    return CLASS_COLORS[prediction]


def create_overlay(
    original,
    colored_mask,
    confidence,
    opacity,
    threshold
):

    overlay = cv2.addWeighted(
        original,
        1.0 - opacity,
        colored_mask,
        opacity,
        0
    )

    # Masquer les predictions sous le seuil
    low_confidence = confidence < threshold

    overlay[low_confidence] = original[
        low_confidence
    ]

    return overlay


def create_confidence_map(confidence):

    confidence_uint8 = (
        np.clip(confidence, 0, 1) * 255
    ).astype(np.uint8)

    heatmap = cv2.applyColorMap(
        confidence_uint8,
        cv2.COLORMAP_VIRIDIS
    )

    return cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )


# ============================================================
# 7. STATISTIQUES
# ============================================================

def compute_statistics(prediction):

    total_pixels = prediction.size

    results = []

    for class_id, class_name in enumerate(CLASS_NAMES):

        pixels = int(
            np.sum(prediction == class_id)
        )

        percentage = (
            pixels / total_pixels
        ) * 100

        results.append({
            "Classe": class_name,
            "Pixels": pixels,
            "Pourcentage": percentage
        })

    return pd.DataFrame(results)


# ============================================================
# 8. EXPORT DES IMAGES
# ============================================================

def image_to_bytes(array):

    image = Image.fromarray(array)

    buffer = io.BytesIO()

    image.save(buffer, format="PNG")

    return buffer.getvalue()


# ============================================================
# 9. TITRE PRINCIPAL
# ============================================================

st.title("🚀 MARS TERRAIN AI")

st.caption(
    "Autonomous Rover Perception System | "
    "Semantic Segmentation | NASA AI4Mars"
)

st.divider()


# ============================================================
# 10. CHARGEMENT DU RESEAU
# ============================================================

with st.sidebar:
    st.header("⚙️ Control Panel")
    engine = st.selectbox("Inference Engine", ENGINES, index=0)

try:

    with st.spinner("Chargement du réseau neuronal..."):

        model, metadata = load_model(engine)

except Exception as error:

    st.error(f"Erreur de chargement : {error}")
    st.stop()


# ============================================================
# 11. BARRE LATERALE
# ============================================================

with st.sidebar:

    st.subheader("System Status")
    st.write(f"Engine: {engine}")
    if engine != "PyTorch Reference":
        st.caption("Providers: " + ", ".join(model.get_providers()))
        st.caption("CPU fallback for individual operators is possible.")

    if DEVICE.type == "cuda":

        st.success("GPU CUDA actif")

        st.write(
            torch.cuda.get_device_name(0)
        )

        gpu_memory = (
            torch.cuda.get_device_properties(0)
            .total_memory / 1024**3
        )

        st.write(
            f"VRAM : {gpu_memory:.2f} GB"
        )

    else:

        st.warning("Mode CPU")

    st.divider()

    st.subheader("Model Information")

    st.write("Architecture : U-Net")
    st.write("Encoder : ResNet34")
    st.write("Dataset : NASA AI4Mars")
    st.write("Classes : 4")
    st.write("Input : 256 × 256")

    if metadata["epoch"] is not None:

        st.write(
            f"Best epoch : {metadata['epoch']}"
        )

    if metadata["best_miou"] is not None:

        miou = float(metadata["best_miou"])

        if miou <= 1:
            miou *= 100

        st.write(
            f"Validation mIoU : {miou:.2f}%"
        )

    st.divider()

    st.subheader("Display Settings")

    opacity = st.slider(
        "Overlay opacity",
        min_value=0,
        max_value=100,
        value=55
    ) / 100

    threshold = st.slider(
        "Confidence threshold",
        min_value=0,
        max_value=100,
        value=70
    ) / 100

    st.divider()

    st.subheader("Terrain Classes")

    for name, color in zip(
        CLASS_NAMES,
        HEX_COLORS
    ):

        st.markdown(
            f"""
            <div style="
                display:flex;
                align-items:center;
                margin-bottom:12px;
            ">
                <div style="
                    width:22px;
                    height:22px;
                    background:{color};
                    border-radius:4px;
                    margin-right:12px;
                "></div>
                {name}
            </div>
            """,
            unsafe_allow_html=True
        )


# ============================================================
# 12. IMPORTATION D'UNE IMAGE
# ============================================================

st.subheader("📡 Rover Image Acquisition")

uploaded_file = st.file_uploader(
    "Import a Martian terrain image",
    type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"]
)

if uploaded_file is None:

    st.info(
        "Importe une image du rover Curiosity "
        "pour lancer la segmentation."
    )

    st.stop()


# ============================================================
# 13. EXECUTION DE L'INFERENCE
# ============================================================

file_bytes = uploaded_file.getvalue()

try:

    image = Image.open(
        io.BytesIO(file_bytes)
    ).convert("RGB")

except Exception as error:

    st.error(f"Image invalide : {error}")
    st.stop()


# Eviter une nouvelle inference lors du changement
# de l'opacite ou du seuil de confiance.

if (
    "image_bytes" not in st.session_state
    or st.session_state["image_bytes"] != file_bytes
    or "prediction_result" not in st.session_state
    or st.session_state.get("prediction_engine") != engine
):

    with st.spinner("Analyse du terrain martien..."):

        st.session_state["prediction_result"] = predict(
            model,
            image,
            engine
        )

        st.session_state["image_bytes"] = file_bytes
        st.session_state["prediction_engine"] = engine


(
    original,
    prediction,
    confidence,
    inference_time
) = st.session_state["prediction_result"]


colored_mask = create_colored_mask(prediction)

overlay = create_overlay(
    original,
    colored_mask,
    confidence,
    opacity,
    threshold
)

confidence_map = create_confidence_map(
    confidence
)

statistics = compute_statistics(
    prediction
)


# ============================================================
# 14. INDICATEURS DE PERFORMANCE
# ============================================================

st.divider()

st.subheader("📊 Inference Dashboard")

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric(
    "Inference Time",
    f"{inference_time:.2f} ms"
)

col2.metric(
    "Mean Confidence",
    f"{confidence.mean() * 100:.2f}%"
)

col3.metric(
    "Classes Detected",
    f"{len(np.unique(prediction))}/4"
)

col4.metric(
    "Pixels Above Threshold",
    f"{np.mean(confidence >= threshold) * 100:.2f}%"
)


col5.metric("Estimated Inference FPS", f"{1000 / max(inference_time, 1e-9):.1f}")
st.caption("Single-image model latency including transfers; excludes preprocessing, softmax and display. Not a sustained benchmark.")

# ============================================================
# 15. AFFICHAGE DES RESULTATS
# ============================================================

st.divider()

st.subheader("🛰️ Terrain Segmentation")

col1, col2 = st.columns(2)

with col1:

    st.markdown("### Original Image")

    st.image(
        original,
        use_container_width=True
    )

with col2:

    st.markdown("### Predicted Mask")

    st.image(
        colored_mask,
        use_container_width=True
    )


col3, col4 = st.columns(2)

with col3:

    st.markdown("### Segmentation Overlay")

    st.image(
        overlay,
        use_container_width=True
    )

with col4:

    st.markdown("### Confidence Map")

    st.image(
        confidence_map,
        use_container_width=True
    )

    st.caption(
        "Violet : faible confiance | "
        "Jaune : forte confiance"
    )


# ============================================================
# 16. DISTRIBUTION DES CLASSES
# ============================================================

st.divider()

st.subheader("📈 Terrain Composition")

col1, col2 = st.columns(2)

with col1:

    fig = px.pie(
        statistics,
        names="Classe",
        values="Pixels",
        hole=0.55,
        color="Classe",
        color_discrete_map=dict(
            zip(CLASS_NAMES, HEX_COLORS)
        )
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        margin=dict(
            t=20,
            b=20,
            l=20,
            r=20
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

with col2:

    fig = px.bar(
        statistics,
        x="Pourcentage",
        y="Classe",
        orientation="h",
        color="Classe",
        color_discrete_map=dict(
            zip(CLASS_NAMES, HEX_COLORS)
        ),
        text_auto=".2f"
    )

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1120",
        plot_bgcolor="#0B1120",
        showlegend=False,
        xaxis_title="Pourcentage (%)",
        yaxis_title=""
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

st.dataframe(
    statistics.style.format({
        "Pourcentage": "{:.2f}%"
    }),
    use_container_width=True,
    hide_index=True
)

st.caption(
    "Distribution calculee sur toutes les predictions, "
    "y compris les pixels de faible confiance."
)


# ============================================================
# 17. EXPORTATION
# ============================================================

st.divider()

st.subheader("💾 Export Results")

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.download_button(
        "Download Mask",
        data=image_to_bytes(colored_mask),
        file_name="segmentation_mask.png",
        mime="image/png"
    )

with col2:

    st.download_button(
        "Download Overlay",
        data=image_to_bytes(overlay),
        file_name="segmentation_overlay.png",
        mime="image/png"
    )

with col3:

    st.download_button(
        "Download Confidence",
        data=image_to_bytes(confidence_map),
        file_name="confidence_map.png",
        mime="image/png"
    )

with col4:

    st.download_button(
        "Download Statistics",
        data=statistics.to_csv(index=False),
        file_name="terrain_statistics.csv",
        mime="text/csv"
    )

st.download_button(
    "Download Raw Class Mask",
    data=image_to_bytes(prediction),
    file_name="class_ids.png",
    mime="image/png"
)


# ============================================================
# 18. INFORMATIONS SCIENTIFIQUES
# ============================================================

st.divider()

with st.expander("Scientific limitations"):

    st.write("""
    - The model predicts four terrain classes.
    - Sky and rover components may be misclassified.
    - Softmax confidence is not calibrated.
    - Confidence does not represent ground-truth accuracy.
    - Big Rock remains the most challenging class.
    - This prototype is not a validated navigation system.
    """)

st.caption(
    "MARS TERRAIN AI | PyTorch / ONNX Runtime | U-Net + ResNet34 | "
    "NASA/JPL AI4Mars Dataset"
)
