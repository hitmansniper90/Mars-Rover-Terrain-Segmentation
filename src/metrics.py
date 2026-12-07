import torch
from model import build_model
from dataset import create_dataloaders


# ==========================================
# 1. Configuration
# ==========================================

NUM_CLASSES = 4
IGNORE_INDEX = 255

CLASS_NAMES = [
    "Soil",
    "Bedrock",
    "Sand",
    "Big Rock"
]


# ==========================================
# 2. Metriques de segmentation
# ==========================================

class SegmentationMetrics:

    def __init__(self, device="cpu"):

        self.device = torch.device(device)

        self.confusion_matrix = torch.zeros(
            (NUM_CLASSES, NUM_CLASSES),
            dtype=torch.int64,
            device=self.device
        )

    # Reinitialisation des metriques
    def reset(self):

        self.confusion_matrix.zero_()

    # Mise a jour de la matrice de confusion
    @torch.no_grad()
    def update(self, predictions, targets):

        # Conversion des logits en predictions
        if predictions.ndim == 4:

            predictions = torch.argmax(
                predictions,
                dim=1
            )

        predictions = predictions.to(
            self.device
        ).long()

        targets = targets.to(
            self.device
        ).long()

        if predictions.shape != targets.shape:
            raise ValueError(
                "Dimensions incompatibles"
            )

        # Ignorer les pixels non annotes
        valid = targets != IGNORE_INDEX

        predictions = predictions[valid]
        targets = targets[valid]

        if targets.numel() == 0:
            return

        if (
            (targets < 0).any()
            or (targets >= NUM_CLASSES).any()
            or (predictions < 0).any()
            or (predictions >= NUM_CLASSES).any()
        ):
            raise ValueError(
                "Identifiant de classe invalide"
            )

        indices = (
            NUM_CLASSES * targets
            + predictions
        )

        matrix = torch.bincount(
            indices,
            minlength=NUM_CLASSES ** 2
        )

        matrix = matrix.reshape(
            NUM_CLASSES,
            NUM_CLASSES
        )

        self.confusion_matrix += matrix

    # Division avec gestion des classes absentes
    @staticmethod
    def safe_divide(numerator, denominator):

        result = torch.full_like(
            numerator,
            float("nan")
        )

        valid = denominator > 0

        result[valid] = (
            numerator[valid]
            / denominator[valid]
        )

        return result

    # Calcul des metriques
    def compute(self):

        cm = self.confusion_matrix.double()

        tp = torch.diag(cm)

        fp = cm.sum(dim=0) - tp

        fn = cm.sum(dim=1) - tp

        # Pixel Accuracy
        accuracy = self.safe_divide(
            tp.sum(),
            cm.sum()
        )

        # Precision
        precision = self.safe_divide(
            tp,
            tp + fp
        )

        # Recall
        recall = self.safe_divide(
            tp,
            tp + fn
        )

        # Intersection over Union
        iou = self.safe_divide(
            tp,
            tp + fp + fn
        )

        # Dice Score
        dice = self.safe_divide(
            2 * tp,
            2 * tp + fp + fn
        )

        # Moyennes des classes definies
        mean_iou = torch.nanmean(iou)

        mean_dice = torch.nanmean(dice)

        return {

            "pixel_accuracy": accuracy.item(),

            "mean_iou": mean_iou.item(),

            "mean_dice": mean_dice.item(),

            "iou_per_class": iou.cpu().tolist(),

            "dice_per_class": dice.cpu().tolist(),

            "precision_per_class":
                precision.cpu().tolist(),

            "recall_per_class":
                recall.cpu().tolist(),

            "confusion_matrix":
                self.confusion_matrix.cpu().clone()

        }


# ==========================================
# 3. Affichage des resultats
# ==========================================

def print_metrics(results):

    print("\nMETRIQUES GLOBALES")
    print("-" * 60)

    print(
        f"Pixel Accuracy : "
        f"{results['pixel_accuracy'] * 100:.2f}%"
    )

    print(
        f"Mean IoU       : "
        f"{results['mean_iou'] * 100:.2f}%"
    )

    print(
        f"Mean Dice      : "
        f"{results['mean_dice'] * 100:.2f}%"
    )

    print("\nMETRIQUES PAR CLASSE")
    print("-" * 60)

    print(
        f"{'Classe':<12}"
        f"{'IoU':>10}"
        f"{'Dice':>10}"
        f"{'Precision':>12}"
        f"{'Recall':>10}"
    )

    for i, name in enumerate(CLASS_NAMES):

        iou = results["iou_per_class"][i]
        dice = results["dice_per_class"][i]
        precision = results["precision_per_class"][i]
        recall = results["recall_per_class"][i]

        print(
            f"{name:<12}"
            f"{iou * 100:>9.2f}%"
            f"{dice * 100:>9.2f}%"
            f"{precision * 100:>11.2f}%"
            f"{recall * 100:>9.2f}%"
        )

    print("\nMATRICE DE CONFUSION")
    print("-" * 60)

    print(results["confusion_matrix"])


# ==========================================
# 4. Tests unitaires
# ==========================================

def test_metrics():

    metrics = SegmentationMetrics()

    targets = torch.tensor([
        [0, 1, 2],
        [3, 255, 0]
    ])

    predictions = torch.tensor([
        [0, 1, 2],
        [3, 1, 0]
    ])

    metrics.update(predictions, targets)

    results = metrics.compute()

    assert results["pixel_accuracy"] == 1.0

    assert results["mean_iou"] == 1.0

    assert results["mean_dice"] == 1.0

    assert (
        results["confusion_matrix"].sum().item()
        == 5
    )

    print("Test prediction parfaite : OK")

    # Test avec erreurs de classification
    metrics.reset()

    targets = torch.tensor([
        [0, 0, 1, 1, 255]
    ])

    predictions = torch.tensor([
        [0, 1, 1, 1, 3]
    ])

    metrics.update(predictions, targets)

    results = metrics.compute()

    assert abs(
        results["pixel_accuracy"] - 0.75
    ) < 1e-6

    assert abs(
        results["mean_iou"] - (0.5 + 2/3)/2
    ) < 1e-6

    assert (
        results["confusion_matrix"].sum().item()
        == 4
    )

    print("Test prediction avec erreurs : OK")

    print("Test pixels non annotes : OK")


# ==========================================
# 5. Test avec le modele U-Net
# ==========================================

if __name__ == "__main__":

    torch.manual_seed(42)

    print("=" * 60)
    print("AI4MARS - SEGMENTATION METRICS TEST")
    print("=" * 60)

    test_metrics()

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("\nDevice :", device)

    # Chargement du modele
    model = build_model().to(device)

    model.eval()

    # Chargement des donnees
    train_loader, val_loader = (
        create_dataloaders()
    )

    metrics = SegmentationMetrics(
        device=device
    )

    print("\nEvaluation de 10 batches...")

    with torch.no_grad():

        for batch_idx, (images, masks) in enumerate(
            val_loader
        ):

            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)

            metrics.update(outputs, masks)

            print(
                f"Batch {batch_idx + 1}/10 : OK"
            )

            if batch_idx + 1 >= 10:
                break

    results = metrics.compute()

    print_metrics(results)

    print("\nTest termine avec succes !")
