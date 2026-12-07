import torch
import torch.nn as nn
import torch.nn.functional as F

from model import build_model
from dataset import create_dataloaders


# ==========================================
# 1. Configuration
# ==========================================

NUM_CLASSES = 4
IGNORE_INDEX = 255

CLASS_WEIGHTS = [
    0.3985,  # Soil
    0.3469,  # Bedrock
    0.6968,  # Sand
    2.5578   # Big Rock
]


# ==========================================
# 2. Dice Loss
# ==========================================

class DiceLoss(nn.Module):

    def __init__(self, smooth=1e-6):

        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):

        logits = logits.float()

        probabilities = torch.softmax(
            logits, dim=1
        )

        # Ignorer les pixels non annotes
        valid_mask = targets != IGNORE_INDEX

        safe_targets = targets.clone()
        safe_targets[~valid_mask] = 0

        # Conversion One-Hot
        targets_one_hot = F.one_hot(
            safe_targets,
            num_classes=NUM_CLASSES
        )

        targets_one_hot = (
            targets_one_hot
            .permute(0, 3, 1, 2)
            .float()
        )

        valid_mask = valid_mask.unsqueeze(1)

        probabilities = (
            probabilities * valid_mask
        )

        targets_one_hot = (
            targets_one_hot * valid_mask
        )

        # Calcul de l'intersection
        intersection = (
            probabilities * targets_one_hot
        ).sum(dim=(0, 2, 3))

        denominator = (
            probabilities.sum(dim=(0, 2, 3))
            + targets_one_hot.sum(dim=(0, 2, 3))
        )

        dice_score = (
            2.0 * intersection + self.smooth
        ) / (
            denominator + self.smooth
        )

        # Classes presentes dans les annotations
        present_classes = (
            targets_one_hot.sum(dim=(0, 2, 3)) > 0
        )

        if not present_classes.any():

            return logits.sum() * 0.0

        return 1.0 - dice_score[
            present_classes
        ].mean()


# ==========================================
# 3. Combined Loss
# ==========================================

class CombinedLoss(nn.Module):

    def __init__(self, alpha=0.5, beta=0.5):

        super().__init__()

        self.alpha = alpha
        self.beta = beta

        weights = torch.tensor(
            CLASS_WEIGHTS,
            dtype=torch.float32
        )

        self.cross_entropy = nn.CrossEntropyLoss(
            weight=weights,
            ignore_index=IGNORE_INDEX
        )

        self.dice = DiceLoss()

    def forward(self, logits, targets):

        if not (targets != IGNORE_INDEX).any():

            zero = logits.float().sum() * 0.0

            return zero, zero, zero

        ce_loss = self.cross_entropy(
            logits.float(), targets
        )

        dice_loss = self.dice(
            logits, targets
        )

        total_loss = (
            self.alpha * ce_loss
            + self.beta * dice_loss
        )

        return total_loss, ce_loss, dice_loss


# ==========================================
# 4. Test des fonctions de perte
# ==========================================

if __name__ == "__main__":

    torch.manual_seed(42)

    print("=" * 60)
    print("AI4MARS - LOSS FUNCTIONS TEST")
    print("=" * 60)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("\nDevice :", device)

    # Construction du modele
    model = build_model().to(device)

    # Chargement des donnees
    train_loader, val_loader = (
        create_dataloaders()
    )

    images, masks = next(iter(train_loader))

    images = images.to(device)
    masks = masks.to(device)

    # Construction de la fonction de perte
    criterion = CombinedLoss().to(device)

    model.train()
    model.zero_grad(set_to_none=True)

    if device.type == "cuda":

        torch.cuda.reset_peak_memory_stats()

    assert (masks != IGNORE_INDEX).any(), (
        "Batch sans annotation"
    )

    # Forward pass
    with torch.autocast(
        device_type=device.type,
        enabled=(device.type == "cuda")
    ):

        outputs = model(images)

        total_loss, ce_loss, dice_loss = (
            criterion(outputs, masks)
        )

    print("\nDimensions des images :")
    print(images.shape)

    print("\nDimensions des sorties :")
    print(outputs.shape)

    print("\nClasses presentes :")
    print(torch.unique(masks))

    print("\nWeighted Cross Entropy :")
    print(round(ce_loss.item(), 6))

    print("\nDice Loss :")
    print(round(dice_loss.item(), 6))

    print("\nCombined Loss :")
    print(round(total_loss.item(), 6))

    assert torch.isfinite(total_loss).item()

    # Backward pass
    print("\nTest de la retropropagation...")

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=(device.type == "cuda")
    )

    scaler.scale(total_loss).backward()

    gradients_ok = all(
        torch.isfinite(p.grad).all().item()
        for p in model.parameters()
        if p.grad is not None
    )

    has_gradients = any(
        p.grad is not None
        for p in model.parameters()
    )

    print("Gradients presents :", has_gradients)
    print("Gradients valides :", gradients_ok)

    assert has_gradients
    assert gradients_ok

    if device.type == "cuda":

        memory = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )

        print(
            f"\nMemoire GPU maximale : "
            f"{memory:.2f} MiB"
        )

    print("\nTest termine avec succes !")
