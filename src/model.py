
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

from dataset import create_dataloaders


# ==========================================
# 1. Configuration
# ==========================================

ENCODER_NAME = "resnet34"
ENCODER_WEIGHTS = "imagenet"

IN_CHANNELS = 3
NUM_CLASSES = 4
IGNORE_INDEX = 255


# ==========================================
# 2. Construction du modele U-Net
# ==========================================

def build_model():

    model = smp.Unet(

        encoder_name=ENCODER_NAME,

        encoder_weights=ENCODER_WEIGHTS,

        in_channels=IN_CHANNELS,

        classes=NUM_CLASSES,

        activation=None

    )

    return model


# ==========================================
# 3. Informations sur le modele
# ==========================================

def model_information(model):

    total_params = sum(
        p.numel()
        for p in model.parameters()
    )

    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nInformations du modele :")

    print("Architecture : U-Net")
    print("Encodeur :", ENCODER_NAME)
    print("Preentrainement :", ENCODER_WEIGHTS)

    print(
        f"Parametres totaux : {total_params:,}"
    )

    print(
        f"Parametres entrainables : "
        f"{trainable_params:,}"
    )


# ==========================================
# 4. Test du modele
# ==========================================

if __name__ == "__main__":

    torch.manual_seed(42)

    print("=" * 60)
    print("AI4MARS - U-NET MODEL TEST")
    print("=" * 60)

    # Selection du GPU
    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("\nDevice :", device)

    if device.type == "cuda":

        print(
            "GPU :",
            torch.cuda.get_device_name(0)
        )

        torch.cuda.reset_peak_memory_stats()

    # Construction du modele
    print("\nConstruction du modele...")

    model = build_model()
    model = model.to(device)

    model_information(model)

    # Chargement des donnees
    train_loader, val_loader = (
        create_dataloaders()
    )

    images, masks = next(iter(train_loader))

    images = images.to(device)
    masks = masks.to(device)

    print("\nDimensions des entrees :")
    print(images.shape)

    # Passage avant
    model.eval()

    with torch.no_grad():

        outputs = model(images)

    print("\nDimensions des sorties :")
    print(outputs.shape)

    # Verification des dimensions
    assert outputs.shape == (
        images.shape[0],
        NUM_CLASSES,
        images.shape[2],
        images.shape[3]
    )

    assert torch.isfinite(outputs).all()

    # Probabilites des classes
    probabilities = torch.softmax(
        outputs,
        dim=1
    )

    # Prediction de chaque pixel
    predictions = torch.argmax(
        probabilities,
        dim=1
    )

    print("\nDimensions des predictions :")
    print(predictions.shape)

    print("\nClasses predites :")
    print(torch.unique(predictions))

    # Fonction de perte
    criterion = nn.CrossEntropyLoss(
        ignore_index=IGNORE_INDEX
    )

    assert (masks != IGNORE_INDEX).any(), (
        "Batch sans pixel annote"
    )

    loss = criterion(outputs, masks)

    assert torch.isfinite(loss)

    print(
        "\nLoss initiale :",
        round(loss.item(), 4)
    )

    # Consommation GPU
    if device.type == "cuda":

        memory = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )

        print(
            f"\nMemoire GPU maximale : "
            f"{memory:.2f} MiB"
        )

    print("\nTest du modele termine avec succes !")
