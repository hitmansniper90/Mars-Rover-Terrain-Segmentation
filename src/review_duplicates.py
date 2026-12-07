
import hashlib
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from PIL import Image
from skimage.metrics import structural_similarity


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

AUDIT_DIR = ROOT / "outputs" / "audit"

REVIEW_DIR = ROOT / "outputs" / "review"

REVIEW_DIR.mkdir(parents=True, exist_ok=True)

PAIRS_CSV = AUDIT_DIR / "near_duplicates.csv"

HASHES_CSV = AUDIT_DIR / "image_hashes.csv"

DECISIONS_CSV = REVIEW_DIR / "review_decisions.csv"

st.set_page_config(
    page_title="Mars Terrain AI - Duplicate Review",
    page_icon="🔍",
    layout="wide"
)

DECISION_COLUMNS = [
    "pair_id",
    "split_a",
    "name_a",
    "group_a",
    "split_b",
    "name_b",
    "group_b",
    "hamming_distance",
    "ssim",
    "exact_file",
    "exact_pixels",
    "decision",
    "comment",
    "reviewed_at"
]


# ============================================================
# 2. STYLE
# ============================================================

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 2rem;
    }

    [data-testid="stMetric"] {
        border: 1px solid #444444;
        border-radius: 10px;
        padding: 15px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 3. CHARGEMENT DES DONNEES
# ============================================================

def resolve_path(path):

    path = Path(str(path))

    if path.is_absolute():
        return path

    return ROOT / path


def make_pair_id(row):

    identifier = (
        f"{row['split_a']}|"
        f"{row['name_a']}|"
        f"{row['split_b']}|"
        f"{row['name_b']}"
    )

    return hashlib.sha256(
        identifier.encode("utf-8")
    ).hexdigest()


@st.cache_data
def load_data():

    pairs = pd.read_csv(PAIRS_CSV)

    hashes = pd.read_csv(
        HASHES_CSV,
        dtype={
            "phash": str,
            "file_sha256": str,
            "pixel_sha256": str
        }
    )

    if hashes.duplicated(
        ["split", "name"]
    ).any():

        raise ValueError(
            "Identifiants dupliques dans image_hashes.csv"
        )

    pairs["pair_id"] = pairs.apply(
        make_pair_id,
        axis=1
    )

    pairs["comparison"] = (
        pairs["split_a"]
        + " / "
        + pairs["split_b"]
    )

    pairs = pairs.sort_values(
        "hamming_distance"
    ).reset_index(drop=True)

    index = {}

    for row in hashes.to_dict("records"):

        key = (
            row["split"],
            row["name"]
        )

        index[key] = row

    return pairs, index


def load_decisions():

    if DECISIONS_CSV.exists():

        return pd.read_csv(
            DECISIONS_CSV,
            keep_default_na=False
        )

    return pd.DataFrame(
        columns=DECISION_COLUMNS
    )


# ============================================================
# 4. CHARGEMENT DES IMAGES
# ============================================================

@st.cache_data(max_entries=32)
def load_image(path):

    path = resolve_path(path)

    if not path.exists():

        raise FileNotFoundError(path)

    with Image.open(path) as image:

        return np.asarray(
            image.convert("RGB")
        )


# ============================================================
# 5. CALCUL DU SSIM
# ============================================================

def calculate_ssim(image_a, image_b):

    gray_a = cv2.cvtColor(
        image_a,
        cv2.COLOR_RGB2GRAY
    )

    gray_b = cv2.cvtColor(
        image_b,
        cv2.COLOR_RGB2GRAY
    )

    gray_a = cv2.resize(
        gray_a,
        (512, 512),
        interpolation=cv2.INTER_AREA
    )

    gray_b = cv2.resize(
        gray_b,
        (512, 512),
        interpolation=cv2.INTER_AREA
    )

    score, similarity_map = structural_similarity(
        gray_a,
        gray_b,
        data_range=255,
        full=True
    )

    difference = np.clip(
        1.0 - similarity_map,
        0,
        1
    )

    difference = (
        difference * 255
    ).astype(np.uint8)

    heatmap = cv2.applyColorMap(
        difference,
        cv2.COLORMAP_JET
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )

    return float(score), heatmap


# ============================================================
# 6. SAUVEGARDE DES DECISIONS
# ============================================================

def save_decision(record):

    decisions = load_decisions()

    decisions = decisions[
        decisions["pair_id"] != record["pair_id"]
    ]

    decisions = pd.concat(
        [
            decisions,
            pd.DataFrame([record])
        ],
        ignore_index=True
    )

    decisions = decisions.reindex(
        columns=DECISION_COLUMNS
    )

    temporary_path = DECISIONS_CSV.with_suffix(
        ".tmp"
    )

    decisions.to_csv(
        temporary_path,
        index=False
    )

    temporary_path.replace(
        DECISIONS_CSV
    )


# ============================================================
# 7. INITIALISATION
# ============================================================

st.title("MARS TERRAIN AI")

st.subheader(
    "Dataset Duplicate Review System"
)

st.caption(
    "AI4Mars - Scientific Dataset Audit"
)

if not PAIRS_CSV.exists():

    st.error(
        f"Fichier introuvable : {PAIRS_CSV}"
    )

    st.stop()

if not HASHES_CSV.exists():

    st.error(
        f"Fichier introuvable : {HASHES_CSV}"
    )

    st.stop()

pairs, image_index = load_data()

decisions = load_decisions()

reviewed_ids = set(
    decisions["pair_id"]
) & set(pairs["pair_id"])

total_pairs = len(pairs)

reviewed_count = len(reviewed_ids)

remaining = total_pairs - reviewed_count

progress = (
    reviewed_count / total_pairs
    if total_pairs else 0
)

if "position" not in st.session_state:

    st.session_state.position = 0


# ============================================================
# 8. TABLEAU DE BORD
# ============================================================

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Candidate pairs",
    total_pairs
)

col2.metric(
    "Reviewed",
    reviewed_count
)

col3.metric(
    "Remaining",
    remaining
)

col4.metric(
    "Progress",
    f"{progress * 100:.2f}%"
)

st.progress(progress)

st.divider()


# ============================================================
# 9. FILTRES
# ============================================================

st.sidebar.header("Review filters")

comparison = st.sidebar.selectbox(
    "Partition comparison",
    [
        "All",
        "train / val",
        "train / test",
        "val / test"
    ]
)

distance = st.sidebar.selectbox(
    "Hamming distance",
    ["All"] + sorted(
        pairs["hamming_distance"]
        .unique().tolist()
    )
)

review_status = st.sidebar.selectbox(
    "Review status",
    [
        "Pending",
        "All",
        "Reviewed"
    ]
)

show_heatmap = st.sidebar.checkbox(
    "Show difference heatmap",
    value=True
)

filtered = pairs.copy()

if comparison != "All":

    filtered = filtered[
        filtered["comparison"] == comparison
    ]

if distance != "All":

    filtered = filtered[
        filtered["hamming_distance"] == distance
    ]

if review_status == "Pending":

    filtered = filtered[
        ~filtered["pair_id"].isin(reviewed_ids)
    ]

elif review_status == "Reviewed":

    filtered = filtered[
        filtered["pair_id"].isin(reviewed_ids)
    ]

filtered = filtered.reset_index(drop=True)

filter_key = (
    comparison,
    distance,
    review_status
)

if st.session_state.get(
    "previous_filters"
) != filter_key:

    st.session_state.position = 0

    st.session_state.previous_filters = filter_key

st.sidebar.metric(
    "Filtered pairs",
    len(filtered)
)

if not decisions.empty:

    st.sidebar.subheader("Review statistics")

    statistics = (
        decisions["decision"]
        .value_counts()
    )

    for label, count in statistics.items():

        st.sidebar.write(
            f"{label}: {count}"
        )

    st.sidebar.download_button(
        "Export review decisions",
        decisions.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="review_decisions.csv",
        mime="text/csv"
    )

if filtered.empty:

    st.success(
        "No pairs matching the current filters."
    )

    st.stop()


# ============================================================
# 10. NAVIGATION
# ============================================================

st.session_state.position = max(
    0,
    min(
        st.session_state.position,
        len(filtered) - 1
    )
)

nav1, nav2, nav3 = st.columns(
    [1, 3, 1]
)

with nav1:

    if st.button(
        "Previous",
        disabled=(
            st.session_state.position == 0
        ),
        use_container_width=True
    ):

        st.session_state.position -= 1

        st.rerun()

with nav2:

    st.markdown(
        f"### Pair "
        f"{st.session_state.position + 1} "
        f"/ {len(filtered)}"
    )

with nav3:

    if st.button(
        "Next",
        disabled=(
            st.session_state.position
            == len(filtered) - 1
        ),
        use_container_width=True
    ):

        st.session_state.position += 1

        st.rerun()

row = filtered.iloc[
    st.session_state.position
]

record_a = image_index[
    (row["split_a"], row["name_a"])
]

record_b = image_index[
    (row["split_b"], row["name_b"])
]


# ============================================================
# 11. ANALYSE DE LA PAIRE
# ============================================================

try:

    image_a = load_image(
        record_a["path"]
    )

    image_b = load_image(
        record_b["path"]
    )

except Exception as error:

    st.error(str(error))

    st.stop()

exact_file = (
    record_a["file_sha256"]
    == record_b["file_sha256"]
)

exact_pixels = (
    record_a["pixel_sha256"]
    == record_b["pixel_sha256"]
)

same_group = (
    record_a["group"]
    == record_b["group"]
)

ssim_score, heatmap = calculate_ssim(
    image_a,
    image_b
)

st.markdown(
    f"## {row['comparison'].upper()}"
)

m1, m2, m3, m4 = st.columns(4)

m1.metric(
    "Hamming distance",
    int(row["hamming_distance"])
)

m2.metric(
    "SSIM",
    f"{ssim_score:.4f}"
)

m3.metric(
    "Exact file",
    "YES" if exact_file else "NO"
)

m4.metric(
    "Exact pixels",
    "YES" if exact_pixels else "NO"
)

if exact_file or exact_pixels:

    st.error(
        "Confirmed exact duplicate according "
        "to the dataset audit."
    )

elif same_group:

    st.warning(
        "Both images belong to the same "
        "acquisition group."
    )

else:

    st.info(
        "Perceptual similarity candidate. "
        "Manual verification required."
    )


# ============================================================
# 12. AFFICHAGE DES IMAGES
# ============================================================

col_a, col_b = st.columns(2)

with col_a:

    st.markdown(
        f"### Image A - {row['split_a'].upper()}"
    )

    st.image(
        image_a,
        use_container_width=True
    )

    st.code(
        row["name_a"],
        language=None
    )

    st.write(
        "Group:",
        record_a["group"]
    )

    st.write(
        "Resolution:",
        f"{image_a.shape[1]} x {image_a.shape[0]}"
    )

    st.caption(
        record_a["path"]
    )

with col_b:

    st.markdown(
        f"### Image B - {row['split_b'].upper()}"
    )

    st.image(
        image_b,
        use_container_width=True
    )

    st.code(
        row["name_b"],
        language=None
    )

    st.write(
        "Group:",
        record_b["group"]
    )

    st.write(
        "Resolution:",
        f"{image_b.shape[1]} x {image_b.shape[0]}"
    )

    st.caption(
        record_b["path"]
    )


# ============================================================
# 13. CARTE DES DIFFERENCES
# ============================================================

if show_heatmap:

    with st.expander(
        "Structural difference heatmap",
        expanded=True
    ):

        h1, h2 = st.columns([1, 1])

        with h1:

            st.image(
                heatmap,
                caption="Structural differences",
                use_container_width=True
            )

        with h2:

            st.markdown(
                """
                **Interpretation**

                - Blue: low structural difference.
                - Green: intermediate difference.
                - Red: high structural difference.

                The images are resized to 512 x 512
                before SSIM calculation.

                SSIM is sensitive to camera movement,
                image alignment and illumination.

                It must not be used alone to confirm
                dataset leakage.
                """
            )


# ============================================================
# 14. SIGNATURES NUMERIQUES
# ============================================================

with st.expander("Digital signatures"):

    st.dataframe(
        pd.DataFrame([
            {
                "Signature": "File SHA-256",
                "Image A": record_a["file_sha256"],
                "Image B": record_b["file_sha256"],
                "Identical": exact_file
            },
            {
                "Signature": "Pixel SHA-256",
                "Image A": record_a["pixel_sha256"],
                "Image B": record_b["pixel_sha256"],
                "Identical": exact_pixels
            },
            {
                "Signature": "Perceptual hash",
                "Image A": record_a["phash"],
                "Image B": record_b["phash"],
                "Identical": (
                    record_a["phash"]
                    == record_b["phash"]
                )
            }
        ]),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 15. CLASSIFICATION MANUELLE
# ============================================================

st.divider()

st.subheader("Scientific review decision")

OPTIONS = [
    "UNDECIDED",
    "EXACT_DUPLICATE",
    "NEAR_DUPLICATE",
    "SAME_SCENE",
    "DIFFERENT_SCENE",
    "UNCERTAIN"
]

DESCRIPTIONS = {
    "UNDECIDED": "Select a decision",

    "EXACT_DUPLICATE":
        "Exact duplicate - identical file or pixels",

    "NEAR_DUPLICATE":
        "Near duplicate - almost identical image",

    "SAME_SCENE":
        "Same scene - related viewpoint or acquisition",

    "DIFFERENT_SCENE":
        "Different scene - false positive",

    "UNCERTAIN":
        "Uncertain - additional review required"
}

previous = decisions[
    decisions["pair_id"] == row["pair_id"]
]

default_decision = "UNDECIDED"

default_comment = ""

if exact_file or exact_pixels:

    default_decision = "EXACT_DUPLICATE"

if not previous.empty:

    previous_row = previous.iloc[0]

    default_decision = previous_row["decision"]

    default_comment = previous_row["comment"]

if default_decision not in OPTIONS:

    default_decision = "UNDECIDED"

with st.form(
    key=f"review_{row['pair_id']}"
):

    decision = st.radio(
        "Classification",
        OPTIONS,
        index=OPTIONS.index(default_decision),
        format_func=lambda value: DESCRIPTIONS[value]
    )

    comment = st.text_area(
        "Scientific observations",
        value=default_comment,
        placeholder=(
            "Describe similarities, rocks, "
            "camera viewpoint or terrain features..."
        )
    )

    submitted = st.form_submit_button(
        "Save decision and continue",
        type="primary",
        use_container_width=True
    )

if submitted:

    if decision == "UNDECIDED":

        st.warning(
            "Select a classification first."
        )

    elif (
        (exact_file or exact_pixels)
        and decision != "EXACT_DUPLICATE"
    ):

        st.error(
            "The audit confirms an exact duplicate. "
            "Select EXACT_DUPLICATE."
        )

    elif (
        decision == "EXACT_DUPLICATE"
        and not (exact_file or exact_pixels)
    ):

        st.error(
            "Exact duplication is not confirmed "
            "by the available signatures. "
            "Select NEAR_DUPLICATE, SAME_SCENE "
            "or UNCERTAIN instead."
        )

    else:

        save_decision({
            "pair_id": row["pair_id"],

            "split_a": row["split_a"],
            "name_a": row["name_a"],
            "group_a": record_a["group"],

            "split_b": row["split_b"],
            "name_b": row["name_b"],
            "group_b": record_b["group"],

            "hamming_distance": int(
                row["hamming_distance"]
            ),

            "ssim": ssim_score,

            "exact_file": exact_file,

            "exact_pixels": exact_pixels,

            "decision": decision,

            "comment": comment,

            "reviewed_at": datetime.now()
                .isoformat(timespec="seconds")
        })

        if review_status != "Pending":

            st.session_state.position += 1

        st.rerun()


# ============================================================
# 16. HISTORIQUE
# ============================================================

with st.expander("Review history"):

    if decisions.empty:

        st.info(
            "No saved decisions yet."
        )

    else:

        st.dataframe(
            decisions[
                [
                    "split_a",
                    "name_a",
                    "split_b",
                    "name_b",
                    "hamming_distance",
                    "ssim",
                    "decision",
                    "comment"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

st.divider()

st.caption(
    "MARS TERRAIN AI | Dataset Integrity Module | "
    "AI4Mars - NASA JPL"
)
