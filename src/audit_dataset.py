
import hashlib
import json
import re
import time

from collections import defaultdict
from pathlib import Path
from itertools import combinations

import cv2
import numpy as np
import pandas as pd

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

TRAIN_CSV = ROOT / "data/processed/train.csv"
VAL_CSV = ROOT / "data/processed/val.csv"

OUTPUT_DIR = ROOT / "outputs" / "audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASSES = {
    0: "Soil",
    1: "Bedrock",
    2: "Sand",
    3: "Big Rock"
}

VALID_LABELS = {0, 1, 2, 3, 255}

EXTENSIONS = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff"
}

PHASH_THRESHOLD = 5

EXPECTED_TEST_SETS = {
    "masked-gold-min1-100agree",
    "masked-gold-min2-100agree",
    "masked-gold-min3-100agree"
}

EXPECTED_TEST_IMAGES = 322

PAIR_COLUMNS = [
    "split_a",
    "name_a",
    "split_b",
    "name_b",
    "hamming_distance"
]


# ============================================================
# 2. FONCTIONS UTILITAIRES
# ============================================================

def normalize_name(filename):

    name = Path(filename).stem

    # Correction du suffixe des masques officiels
    name = name.removesuffix("_merged")

    return name


def extract_group(name):

    match = re.search(r"_(F\d+)", name)

    return match.group(1) if match else None


def resolve_path(path):

    path = Path(str(path))

    if path.is_absolute():
        return path

    return ROOT / path


def relative_path(path):

    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def save_json(data, filename):

    path = OUTPUT_DIR / filename

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("Rapport :", path)


# ============================================================
# 3. CHARGEMENT TRAIN / VALIDATION
# ============================================================

def load_split(csv_path, split_name):

    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    df = pd.read_csv(csv_path)

    required = {
        "name",
        "image_path",
        "mask_path",
        "group"
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Colonnes manquantes : {missing}"
        )

    if df.empty:
        raise RuntimeError(
            f"Partition vide : {split_name}"
        )

    df["split"] = split_name

    df["name"] = df["name"].map(
        normalize_name
    )

    df["image_path"] = df["image_path"].map(
        resolve_path
    )

    df["mask_path"] = df["mask_path"].map(
        resolve_path
    )

    df["computed_group"] = df["name"].map(
        extract_group
    )

    if df["computed_group"].isna().any():
        raise ValueError(
            f"Groupes non identifies : {split_name}"
        )

    if not (
        df["group"] == df["computed_group"]
    ).all():

        raise ValueError(
            f"Groupes incoherents : {split_name}"
        )

    return df


# ============================================================
# 4. INDEXATION DU TEST OFFICIEL
# ============================================================

def load_test():

    if not IMAGE_DIR.is_dir():
        raise FileNotFoundError(IMAGE_DIR)

    if not TEST_DIR.is_dir():
        raise FileNotFoundError(TEST_DIR)

    image_index = defaultdict(list)

    for path in IMAGE_DIR.rglob("*"):

        if (
            path.is_file()
            and path.suffix.lower() in EXTENSIONS
        ):

            name = normalize_name(path.name)

            image_index[name].append(path)

    test_records = {}

    missing = []

    mask_sets = defaultdict(set)

    mask_counts = defaultdict(int)

    duplicate_masks = []

    print("\nIndexation du test officiel")

    print(
        "Images indexees :",
        sum(len(v) for v in image_index.values())
    )

    for mask_path in sorted(
        TEST_DIR.rglob("*.png")
    ):

        # Correction principale :
        # image.JPG correspond a image_merged.png

        name = normalize_name(mask_path.name)

        set_name = str(
            mask_path.parent.relative_to(TEST_DIR)
        )

        mask_counts[set_name] += 1

        if name in mask_sets[set_name]:

            duplicate_masks.append(
                str(mask_path)
            )

        mask_sets[set_name].add(name)

        if name not in image_index:

            missing.append(str(mask_path))
            continue

        candidates = image_index[name]

        if len(candidates) != 1:

            raise RuntimeError(
                f"Image ambigue : {name}"
            )

        if name not in test_records:

            test_records[name] = {
                "name": name,
                "image_path": candidates[0],
                "group": extract_group(name),
                "split": "test",
                "mask_paths": []
            }

        test_records[name]["mask_paths"].append(
            mask_path
        )

    for set_name, names in sorted(
        mask_sets.items()
    ):

        print(
            f"{set_name} : "
            f"{len(names)} images | "
            f"{mask_counts[set_name]} masques"
        )

    print(
        "Masques sans image :",
        len(missing)
    )

    save_json(
        missing,
        "missing_test_images.json"
    )

    save_json(
        duplicate_masks,
        "duplicate_test_masks.json"
    )

    if missing:

        raise RuntimeError(
            f"{len(missing)} masques sans image"
        )

    if duplicate_masks:

        raise RuntimeError(
            "Masques dupliques dans un ensemble"
        )

    if not test_records:

        raise RuntimeError(
            "Test officiel vide"
        )

    df = pd.DataFrame(
        list(test_records.values())
    )

    if df["group"].isna().any():

        raise RuntimeError(
            "Groupes test non identifies"
        )

    sets = list(mask_sets.values())

    same_images = all(
        names == sets[0]
        for names in sets
    )

    print(
        "Images test uniques :",
        len(df)
    )

    print(
        "Nombre total de masques :",
        sum(len(p) for p in df["mask_paths"])
    )

    print(
        "Memes images dans les ensembles :",
        same_images
    )

    if set(mask_sets) != EXPECTED_TEST_SETS:

        raise RuntimeError(
            "Ensembles de test inattendus : "
            f"{list(mask_sets)}"
        )

    if not same_images:

        raise RuntimeError(
            "Les ensembles de test ne contiennent "
            "pas les memes images"
        )

    if len(df) != EXPECTED_TEST_IMAGES:

        raise RuntimeError(
            f"Nombre inattendu d'images : {len(df)}"
        )

    return df


# ============================================================
# 5. VERIFICATION DES FICHIERS
# ============================================================

def verify_files(train, val, test):

    missing = []

    for df in [train, val, test]:

        for path in df["image_path"]:

            if not path.is_file():
                missing.append(str(path))

    for df in [train, val]:

        for path in df["mask_path"]:

            if not path.is_file():
                missing.append(str(path))

    for paths in test["mask_paths"]:

        for path in paths:

            if not path.is_file():
                missing.append(str(path))

    save_json(
        missing,
        "missing_files.json"
    )

    if missing:

        raise RuntimeError(
            f"{len(missing)} fichiers manquants"
        )

    print("Tous les fichiers sont disponibles")


# ============================================================
# 6. AUDIT DES NOMS ET GROUPES
# ============================================================

def audit_partitions(splits):

    results = {}

    for name, df in splits.items():

        results[name] = {
            "images": len(df),

            "unique_names": int(
                df["name"].nunique()
            ),

            "duplicate_names": int(
                df["name"].duplicated().sum()
            ),

            "unique_groups": int(
                df["group"].nunique()
            )
        }

    overlaps = {}

    group_records = []

    name_records = []

    for a, b in combinations(splits, 2):

        df_a = splits[a]
        df_b = splits[b]

        common_names = sorted(
            set(df_a["name"])
            & set(df_b["name"])
        )

        common_groups = sorted(
            set(df_a["group"])
            & set(df_b["group"])
        )

        key = f"{a}_vs_{b}"

        overlaps[key] = {
            "common_names": len(common_names),

            "common_groups": len(common_groups),

            "common_name_list": common_names,

            "common_group_list": common_groups,

            "affected_images_a": int(
                df_a["group"]
                .isin(common_groups).sum()
            ),

            "affected_images_b": int(
                df_b["group"]
                .isin(common_groups).sum()
            )
        }

        for name in common_names:

            name_records.append({
                "comparison": key,
                "name": name
            })

        for group in common_groups:

            group_records.append({
                "comparison": key,
                "group": group,

                "images_a": int(
                    (df_a["group"] == group).sum()
                ),

                "images_b": int(
                    (df_b["group"] == group).sum()
                )
            })

        print(
            f"{key:15s} | "
            f"Noms communs : {len(common_names)} | "
            f"Groupes communs : {len(common_groups)}"
        )

    pd.DataFrame(
        group_records,
        columns=[
            "comparison",
            "group",
            "images_a",
            "images_b"
        ]
    ).to_csv(
        OUTPUT_DIR / "group_overlaps.csv",
        index=False
    )

    pd.DataFrame(
        name_records,
        columns=[
            "comparison",
            "name"
        ]
    ).to_csv(
        OUTPUT_DIR / "name_overlaps.csv",
        index=False
    )

    return {
        "partitions": results,
        "overlaps": overlaps
    }


# ============================================================
# 7. SIGNATURE SHA-256 DES FICHIERS
# ============================================================

def file_sha256(path):

    sha = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            sha.update(block)

    return sha.hexdigest()


# ============================================================
# 8. SIGNATURE SHA-256 DES PIXELS
# ============================================================

def pixel_sha256(image):

    sha = hashlib.sha256()

    sha.update(
        str(image.shape).encode("utf-8")
    )

    sha.update(
        str(image.dtype).encode("utf-8")
    )

    sha.update(image.tobytes())

    return sha.hexdigest()


# ============================================================
# 9. PERCEPTUAL HASH
# ============================================================

def perceptual_hash(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY
    )

    resized = cv2.resize(
        gray,
        (32, 32),
        interpolation=cv2.INTER_AREA
    )

    dct = cv2.dct(
        resized.astype(np.float32)
    )

    low_frequency = dct[:8, :8].flatten()

    median = np.median(
        low_frequency[1:]
    )

    bits = low_frequency > median

    # Ignore la composante continue
    bits[0] = False

    value = 0

    for bit in bits:

        value = (
            (value << 1) | int(bit)
        )

    return value


# ============================================================
# 10. CALCUL DES SIGNATURES
# ============================================================

def compute_hashes(splits):

    records = []

    total = sum(
        len(df)
        for df in splits.values()
    )

    processed = 0

    start = time.perf_counter()

    for split_name, df in splits.items():

        print(f"\nAnalyse : {split_name}")

        for row in df.itertuples(index=False):

            path = row.image_path

            with Image.open(path) as image:

                rgb = np.asarray(
                    image.convert("RGB")
                )

            records.append({
                "split": split_name,
                "name": row.name,
                "group": row.group,

                "path": relative_path(path),

                "width": int(rgb.shape[1]),

                "height": int(rgb.shape[0]),

                "file_sha256": file_sha256(path),

                "pixel_sha256": pixel_sha256(rgb),

                "phash": format(
                    perceptual_hash(rgb),
                    "016x"
                )
            })

            processed += 1

            if (
                processed % 500 == 0
                or processed == total
            ):

                elapsed = (
                    time.perf_counter() - start
                )

                print(
                    f"{processed}/{total} | "
                    f"{100 * processed / total:.2f}% | "
                    f"{elapsed:.1f} s"
                )

    hashes = pd.DataFrame(records)

    hashes.to_csv(
        OUTPUT_DIR / "image_hashes.csv",
        index=False
    )

    return hashes


# ============================================================
# 11. DOUBLONS EXACTS ENTRE PARTITIONS
# ============================================================

def find_exact_duplicates(hashes, column):

    records = []

    for signature, group in hashes.groupby(column):

        if group["split"].nunique() < 2:
            continue

        for a, b in combinations(
            group.to_dict("records"),
            2
        ):

            if a["split"] == b["split"]:
                continue

            records.append({
                "split_a": a["split"],
                "name_a": a["name"],
                "split_b": b["split"],
                "name_b": b["name"],
                "signature": signature
            })

    return pd.DataFrame(
        records,
        columns=[
            "split_a",
            "name_a",
            "split_b",
            "name_b",
            "signature"
        ]
    )


# ============================================================
# 12. DISTANCE DE HAMMING
# ============================================================

def hamming_distance(a, b):

    return (a ^ b).bit_count()


# ============================================================
# 13. ARBRE BK
# ============================================================

class BKTree:

    def __init__(self):

        self.root = None

    def add(self, value, index):

        if self.root is None:

            self.root = [
                value,
                [index],
                {}
            ]

            return

        node = self.root

        while True:

            distance = hamming_distance(
                value,
                node[0]
            )

            if distance == 0:

                node[1].append(index)
                return

            if distance not in node[2]:

                node[2][distance] = [
                    value,
                    [index],
                    {}
                ]

                return

            node = node[2][distance]

    def search(self, value, threshold):

        if self.root is None:
            return []

        results = []

        stack = [self.root]

        while stack:

            node = stack.pop()

            distance = hamming_distance(
                value,
                node[0]
            )

            if distance <= threshold:

                for index in node[1]:

                    results.append(
                        (index, distance)
                    )

            low = distance - threshold

            high = distance + threshold

            for edge, child in node[2].items():

                if low <= edge <= high:

                    stack.append(child)

        return results


# ============================================================
# 14. SIMILARITE VISUELLE ENTRE PARTITIONS
# ============================================================

def find_near_duplicates(hashes):

    records = []

    split_names = [
        "train",
        "val",
        "test"
    ]

    for a, b in combinations(split_names, 2):

        print(f"\nSimilarite : {a} / {b}")

        df_a = hashes[
            hashes["split"] == a
        ].reset_index(drop=True)

        df_b = hashes[
            hashes["split"] == b
        ].reset_index(drop=True)

        tree = BKTree()

        rows_a = df_a.to_dict("records")
        rows_b = df_b.to_dict("records")

        for index, row in enumerate(rows_a):

            tree.add(
                int(row["phash"], 16),
                index
            )

        count = 0

        for i, row_b in enumerate(rows_b):

            matches = tree.search(
                int(row_b["phash"], 16),
                PHASH_THRESHOLD
            )

            for index, distance in matches:

                row_a = rows_a[index]

                records.append({
                    "split_a": a,
                    "name_a": row_a["name"],
                    "split_b": b,
                    "name_b": row_b["name"],
                    "hamming_distance": distance
                })

                count += 1

            if (
                (i + 1) % 500 == 0
                or i + 1 == len(rows_b)
            ):

                print(
                    f"  {i + 1}/{len(rows_b)} | "
                    f"Paires : {count}"
                )

        print("Paires candidates :", count)

    df = pd.DataFrame(
        records,
        columns=PAIR_COLUMNS
    )

    return df.sort_values(
        "hamming_distance"
    ).reset_index(drop=True)


# ============================================================
# 15. AUDIT DES ANNOTATIONS
# ============================================================

def audit_masks(mask_records, split_name):

    counts = np.zeros(
        256,
        dtype=np.int64
    )

    invalid_masks = []

    empty_masks = 0

    total_masks = len(mask_records)

    for index, record in enumerate(mask_records):

        path, expected_width, expected_height = record

        with Image.open(path) as image:

            mask = np.asarray(image)

        if (
            mask.ndim != 2
            or not np.issubdtype(
                mask.dtype,
                np.integer
            )
        ):

            invalid_masks.append({
                "path": relative_path(path),
                "reason": "invalid_shape_or_dtype"
            })

            continue

        if mask.shape != (
            expected_height,
            expected_width
        ):

            invalid_masks.append({
                "path": relative_path(path),
                "reason": "image_mask_size_mismatch",
                "mask_shape": list(mask.shape),
                "expected_shape": [
                    expected_height,
                    expected_width
                ]
            })

            continue

        values, frequencies = np.unique(
            mask,
            return_counts=True
        )

        if not set(values.tolist()).issubset(
            VALID_LABELS
        ):

            invalid_masks.append({
                "path": relative_path(path),
                "reason": "invalid_class_values",
                "values": values.tolist()
            })

            continue

        counts[values.astype(int)] += frequencies

        if not np.any(mask != 255):

            empty_masks += 1

        if (
            (index + 1) % 1000 == 0
            or index + 1 == total_masks
        ):

            print(
                f"{split_name} : "
                f"{index + 1}/{total_masks}"
            )

    labeled = int(counts[:4].sum())

    total = int(counts.sum())

    distribution = {}

    for class_id, class_name in CLASSES.items():

        distribution[class_name] = {
            "pixels": int(counts[class_id]),

            "percentage": (
                float(
                    100 * counts[class_id] / labeled
                )
                if labeled else None
            )
        }

    return {
        "masks": total_masks,

        "invalid_masks": len(invalid_masks),

        "invalid_mask_details": invalid_masks,

        "empty_masks": empty_masks,

        "labeled_pixels": labeled,

        "ignored_pixels": int(counts[255]),

        "annotation_ratio_percent": (
            float(100 * labeled / total)
            if total else None
        ),

        "class_distribution": distribution
    }


# ============================================================
# 16. PREPARATION DES MASQUES
# ============================================================

def prepare_mask_records(splits, hashes):

    dimensions = {}

    for row in hashes.itertuples(index=False):

        dimensions[(row.split, row.name)] = (
            row.width,
            row.height
        )

    mask_sets = defaultdict(list)

    for split_name in ["train", "val"]:

        for row in splits[split_name].itertuples(
            index=False
        ):

            width, height = dimensions[
                (split_name, row.name)
            ]

            mask_sets[split_name].append((
                row.mask_path,
                width,
                height
            ))

    for row in splits["test"].itertuples(
        index=False
    ):

        width, height = dimensions[
            ("test", row.name)
        ]

        for path in row.mask_paths:

            set_name = str(
                path.parent.relative_to(TEST_DIR)
            )

            mask_sets[set_name].append((
                path,
                width,
                height
            ))

    return mask_sets


# ============================================================
# 17. STATISTIQUES DES DOUBLONS
# ============================================================

def summarize_pairs(df):

    summary = {}

    for a, b in combinations(
        ["train", "val", "test"],
        2
    ):

        subset = df[
            (
                (df["split_a"] == a)
                & (df["split_b"] == b)
            )
            |
            (
                (df["split_a"] == b)
                & (df["split_b"] == a)
            )
        ]

        names_a = set()

        names_b = set()

        for row in subset.itertuples(index=False):

            if row.split_a == a:

                names_a.add(row.name_a)
                names_b.add(row.name_b)

            else:

                names_a.add(row.name_b)
                names_b.add(row.name_a)

        summary[f"{a}_vs_{b}"] = {
            "pairs": len(subset),
            "affected_images_a": len(names_a),
            "affected_images_b": len(names_b)
        }

    return summary


# ============================================================
# 18. ANALYSE DU RISQUE DE DATA LEAKAGE
# ============================================================

def assess_leakage(
    partition_report,
    file_duplicates,
    pixel_duplicates,
    near_duplicates,
    mask_report
):

    common_names = sum(
        result["common_names"]
        for result in
        partition_report["overlaps"].values()
    )

    common_groups = sum(
        result["common_groups"]
        for result in
        partition_report["overlaps"].values()
    )

    duplicate_names = sum(
        result["duplicate_names"]
        for result in
        partition_report["partitions"].values()
    )

    invalid_masks = sum(
        result["invalid_masks"]
        for result in mask_report.values()
    )

    if (
        common_names > 0
        or len(file_duplicates) > 0
        or len(pixel_duplicates) > 0
    ):

        status = "EXACT_OVERLAP_DETECTED"

        recommendation = (
            "Examiner les doublons exacts, corriger "
            "les partitions et reevaluer le modele. "
            "Un nouvel entrainement peut etre necessaire."
        )

    elif (
        common_groups > 0
        or len(near_duplicates) > 0
    ):

        status = "POTENTIAL_DEPENDENCE"

        recommendation = (
            "Examiner visuellement les paires candidates "
            "et analyser les groupes communs."
        )

    else:

        status = "NO_OVERLAP_DETECTED"

        recommendation = (
            "Aucun chevauchement detecte par les "
            "methodes utilisees. Cela ne prouve pas "
            "une independance geographique complete."
        )

    return {
        "status": status,

        "common_names": common_names,

        "common_groups": common_groups,

        "duplicate_names_within_splits": duplicate_names,

        "identical_file_pairs": len(file_duplicates),

        "identical_pixel_pairs": len(pixel_duplicates),

        "near_duplicate_pairs": len(near_duplicates),

        "invalid_masks": invalid_masks,

        "recommendation": recommendation,

        "limitations": [
            "Les groupes F sont des identifiants approximatifs.",
            "Le pHash ne prouve pas une fuite de donnees.",
            "Des scenes similaires peuvent echapper au pHash.",
            "L'independance geographique n'est pas demontree."
        ]
    }


# ============================================================
# 19. PROGRAMME PRINCIPAL
# ============================================================

def main():

    start = time.perf_counter()

    print("=" * 65)
    print("MARS TERRAIN AI - DATASET AUDIT")
    print("=" * 65)

    # --------------------------------------------------------
    # ETAPE 1 : CHARGEMENT
    # --------------------------------------------------------

    print("\n[1/7] Chargement des partitions")

    train = load_split(
        TRAIN_CSV,
        "train"
    )

    val = load_split(
        VAL_CSV,
        "val"
    )

    test = load_test()

    splits = {
        "train": train,
        "val": val,
        "test": test
    }

    print("\nTrain :", len(train))

    print("Validation :", len(val))

    print("Test :", len(test))

    print(
        "Total :",
        len(train) + len(val) + len(test)
    )

    # --------------------------------------------------------
    # ETAPE 2 : VERIFICATION
    # --------------------------------------------------------

    print("\n[2/7] Verification des fichiers")

    verify_files(
        train,
        val,
        test
    )

    # --------------------------------------------------------
    # ETAPE 3 : AUDIT DES PARTITIONS
    # --------------------------------------------------------

    print("\n[3/7] Audit des noms et groupes")

    partition_report = audit_partitions(
        splits
    )

    save_json(
        partition_report,
        "partition_report.json"
    )

    # --------------------------------------------------------
    # ETAPE 4 : SIGNATURES
    # --------------------------------------------------------

    print("\n[4/7] Calcul des signatures")

    hashes = compute_hashes(
        splits
    )

    # --------------------------------------------------------
    # ETAPE 5 : DOUBLONS EXACTS
    # --------------------------------------------------------

    print("\n[5/7] Recherche des doublons exacts")

    file_duplicates = find_exact_duplicates(
        hashes,
        "file_sha256"
    )

    pixel_duplicates = find_exact_duplicates(
        hashes,
        "pixel_sha256"
    )

    file_duplicates.to_csv(
        OUTPUT_DIR / "file_duplicates.csv",
        index=False
    )

    pixel_duplicates.to_csv(
        OUTPUT_DIR / "pixel_duplicates.csv",
        index=False
    )

    print(
        "Paires de fichiers identiques :",
        len(file_duplicates)
    )

    print(
        "Paires de pixels identiques :",
        len(pixel_duplicates)
    )

    # --------------------------------------------------------
    # ETAPE 6 : SIMILARITES
    # --------------------------------------------------------

    print("\n[6/7] Recherche de similarites")

    near_duplicates = find_near_duplicates(
        hashes
    )

    near_duplicates.to_csv(
        OUTPUT_DIR / "near_duplicates.csv",
        index=False
    )

    print(
        "Paires visuellement similaires :",
        len(near_duplicates)
    )

    # --------------------------------------------------------
    # ETAPE 7 : ANNOTATIONS
    # --------------------------------------------------------

    print("\n[7/7] Audit des annotations")

    mask_report = {}

    mask_sets = prepare_mask_records(
        splits,
        hashes
    )

    for name, records in mask_sets.items():

        print(f"\nAnalyse des masques : {name}")

        mask_report[name] = audit_masks(
            records,
            name
        )

    # --------------------------------------------------------
    # DISTRIBUTION DES CLASSES
    # --------------------------------------------------------

    distribution_records = []

    for split_name, result in mask_report.items():

        for name, values in (
            result["class_distribution"].items()
        ):

            distribution_records.append({
                "split": split_name,
                "class": name,
                "pixels": values["pixels"],
                "percentage": values["percentage"]
            })

    pd.DataFrame(
        distribution_records
    ).to_csv(
        OUTPUT_DIR / "class_distribution.csv",
        index=False
    )

    # --------------------------------------------------------
    # ANALYSE DU RISQUE
    # --------------------------------------------------------

    leakage_report = assess_leakage(
        partition_report,
        file_duplicates,
        pixel_duplicates,
        near_duplicates,
        mask_report
    )

    elapsed = time.perf_counter() - start

    # --------------------------------------------------------
    # RAPPORT FINAL
    # --------------------------------------------------------

    report = {
        "partition_audit": partition_report,

        "duplicate_audit": {

            "identical_file_pairs": len(
                file_duplicates
            ),

            "identical_pixel_pairs": len(
                pixel_duplicates
            ),

            "near_duplicate_pairs": len(
                near_duplicates
            ),

            "phash_threshold": PHASH_THRESHOLD,

            "file_duplicates_by_split": (
                summarize_pairs(file_duplicates)
            ),

            "pixel_duplicates_by_split": (
                summarize_pairs(pixel_duplicates)
            ),

            "near_duplicates_by_split": (
                summarize_pairs(near_duplicates)
            )
        },

        "mask_audit": mask_report,

        "leakage_assessment": leakage_report,

        "elapsed_seconds": elapsed
    }

    save_json(
        report,
        "audit_report.json"
    )

    # --------------------------------------------------------
    # AFFICHAGE DES RESULTATS
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("RESULTATS FINAUX")
    print("=" * 65)

    print("\nPARTITIONS")

    for name, result in (
        partition_report["partitions"].items()
    ):

        print(f"\n{name}")

        print(
            "  Images :",
            result["images"]
        )

        print(
            "  Groupes :",
            result["unique_groups"]
        )

        print(
            "  Noms dupliques :",
            result["duplicate_names"]
        )

    print("\nCHEVAUCHEMENTS")

    for name, result in (
        partition_report["overlaps"].items()
    ):

        print(f"\n{name}")

        print(
            "  Noms communs :",
            result["common_names"]
        )

        print(
            "  Groupes communs :",
            result["common_groups"]
        )

        print(
            "  Images concernees A :",
            result["affected_images_a"]
        )

        print(
            "  Images concernees B :",
            result["affected_images_b"]
        )

    print("\nDOUBLONS")

    print(
        "Doublons fichiers :",
        len(file_duplicates)
    )

    print(
        "Doublons pixels :",
        len(pixel_duplicates)
    )

    print(
        "Similarites candidates :",
        len(near_duplicates)
    )

    for name, result in (
        report["duplicate_audit"]
        ["near_duplicates_by_split"].items()
    ):

        print(
            f"  {name} : "
            f"{result['pairs']} paires"
        )

    print("\nDISTRIBUTION DES CLASSES")

    for name, result in mask_report.items():

        print(f"\n{name}")

        print(
            "  Masques :",
            result["masks"]
        )

        print(
            "  Masques invalides :",
            result["invalid_masks"]
        )

        print(
            "  Masques vides :",
            result["empty_masks"]
        )

        ratio = result[
            "annotation_ratio_percent"
        ]

        if ratio is not None:

            print(
                f"  Pixels annotes : "
                f"{ratio:.4f}%"
            )

        for class_name, values in (
            result["class_distribution"].items()
        ):

            percentage = values["percentage"]

            if percentage is not None:

                print(
                    f"  {class_name:10s} : "
                    f"{percentage:.4f}%"
                )

    print("\n" + "=" * 65)
    print("ANALYSE DU DATA LEAKAGE")
    print("=" * 65)

    print(
        "Statut :",
        leakage_report["status"]
    )

    print(
        "Noms communs :",
        leakage_report["common_names"]
    )

    print(
        "Groupes communs :",
        leakage_report["common_groups"]
    )

    print(
        "Doublons exacts fichiers :",
        leakage_report["identical_file_pairs"]
    )

    print(
        "Doublons exacts pixels :",
        leakage_report["identical_pixel_pairs"]
    )

    print(
        "Similarites candidates :",
        leakage_report["near_duplicate_pairs"]
    )

    print(
        "Masques invalides :",
        leakage_report["invalid_masks"]
    )

    print(
        "\nRecommandation :",
        leakage_report["recommendation"]
    )

    print(
        f"\nDuree totale : "
        f"{elapsed / 60:.2f} min"
    )

    print("Rapports :", OUTPUT_DIR)

    print("\nAUDIT TERMINE")


if __name__ == "__main__":

    main()
