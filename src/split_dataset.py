from pathlib import Path
import pandas as pd
import numpy as np
import json
from sklearn.model_selection import GroupShuffleSplit

# ==========================================
# 1. Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "outputs/statistics/valid_samples.csv"
)

OUTPUT_DIR = ROOT / "data/processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TEST_DIR = (
    ROOT / "data/raw/ai4mars-dataset-merged-0.6"
    / "msl/ncam/labels/test"
)

SEED = 42
VAL_RATIO = 0.20

CLASSES = {
    0: "Soil",
    1: "Bedrock",
    2: "Sand",
    3: "Big Rock"
}

# ==========================================
# 2. Chargement du dataset nettoye
# ==========================================

df = pd.read_csv(INPUT_FILE)

print("=" * 60)
print("AI4MARS - DATASET SPLIT")
print("=" * 60)

print("\nPaires disponibles :", len(df))

assert df["name"].is_unique, "Noms dupliques"
assert (df["labeled_pixels"] > 0).all()

# ==========================================
# 3. Protection du dataset de test
# ==========================================

assert TEST_DIR.is_dir(), "Dossier test introuvable"

test_names = {
    p.stem
    for p in TEST_DIR.rglob("*.png")
}

assert test_names, "Aucun masque de test trouve"

before = len(df)

df = df[
    ~df["name"].isin(test_names)
].copy().reset_index(drop=True)

print("Images de test exclues :", before - len(df))

# ==========================================
# 4. Groupes d'acquisition
# ==========================================

# Utilisation du bloc F des noms de fichiers
# comme identifiant approximatif de groupe.

df["group"] = df["name"].str.extract(
    r"_(F\d+)"
)[0]

if df["group"].isna().any():
    raise ValueError(
        "Certains groupes ne sont pas identifies."
    )

print("Groupes disponibles :", df["group"].nunique())

# ==========================================
# 5. Separation Train / Validation
# ==========================================

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=VAL_RATIO,
    random_state=SEED
)

train_idx, val_idx = next(
    splitter.split(
        df,
        groups=df["group"]
    )
)

train_df = df.iloc[train_idx].copy()
val_df = df.iloc[val_idx].copy()

# ==========================================
# 6. Verification des ensembles
# ==========================================

assert not (
    set(train_df["name"]) &
    set(val_df["name"])
), "Images communes detectees"

assert not (
    set(train_df["group"]) &
    set(val_df["group"])
), "Groupes communs detectes"

assert not (
    set(train_df["name"]) & test_names
)

assert not (
    set(val_df["name"]) & test_names
)

assert len(train_df) + len(val_df) == len(df)

print("\nSeparation reussie !")

print("Train :", len(train_df))
print("Validation :", len(val_df))

print(
    "Train (%) :",
    round(100 * len(train_df) / len(df), 2)
)

print(
    "Validation (%) :",
    round(100 * len(val_df) / len(df), 2)
)

# ==========================================
# 7. Distribution des classes
# ==========================================

def class_distribution(dataframe):

    counts = np.array([
        dataframe[f"class_{c}_pixels"].sum()
        for c in range(4)
    ], dtype=np.float64)

    if np.any(counts == 0):
        raise ValueError(
            "Une classe est absente de cet ensemble."
        )

    frequencies = counts / counts.sum()

    return counts, frequencies


train_counts, train_freq = class_distribution(
    train_df
)

val_counts, val_freq = class_distribution(
    val_df
)

print("\nDistribution des classes :")

for c in range(4):

    print(
        f"{CLASSES[c]:10s} | "
        f"Train : {train_freq[c]*100:.2f}% | "
        f"Validation : {val_freq[c]*100:.2f}%"
    )

# ==========================================
# 8. Calcul des poids des classes
# ==========================================

# Ponderation inverse de la racine
# carree des frequences.

weights = 1.0 / np.sqrt(train_freq)

# Normalisation : poids moyen egal a 1
weights = weights / weights.mean()

print("\nPoids des classes :")

for c in range(4):
    print(f"{CLASSES[c]} : {weights[c]:.4f}")

# ==========================================
# 9. Sauvegarde des ensembles
# ==========================================

train_df.to_csv(
    OUTPUT_DIR / "train.csv",
    index=False
)

val_df.to_csv(
    OUTPUT_DIR / "val.csv",
    index=False
)

# ==========================================
# 10. Sauvegarde des poids
# ==========================================

class_weights = {
    str(c): float(weights[c])
    for c in range(4)
}

with open(
    OUTPUT_DIR / "class_weights.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        class_weights,
        f,
        indent=4
    )

print("\nFichiers sauvegardes dans :")
print(OUTPUT_DIR)

print("\nPreparation terminee !")
