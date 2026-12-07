
import argparse
import csv
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

from tqdm import tqdm

from dataset import create_dataloaders
from model import build_model
from losses import CombinedLoss
from metrics import SegmentationMetrics, print_metrics


# ==========================================
# 1. Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

EPOCHS = 20
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
PATIENCE = 5
SEED = 42
IGNORE_INDEX = 255

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

USE_AMP = DEVICE.type == "cuda"


# ==========================================
# 2. Reproductibilite
# ==========================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================
# 3. Entrainement et validation
# ==========================================

def run_epoch(
    model,
    loader,
    criterion,
    optimizer=None,
    scaler=None,
    max_batches=None
):

    training = optimizer is not None

    model.train(training)

    metrics = SegmentationMetrics(
        device=DEVICE
    )

    total_loss = 0.0
    total_ce = 0.0
    total_dice = 0.0
    processed_batches = 0

    limit = len(loader)

    if max_batches is not None:
        limit = min(limit, max_batches)

    description = (
        "Training" if training
        else "Validation"
    )

    progress = tqdm(
        loader,
        total=limit,
        desc=description
    )

    for batch_idx, (images, masks) in enumerate(
        progress
    ):

        if batch_idx >= limit:
            break

        images = images.to(
            DEVICE,
            non_blocking=True
        )

        masks = masks.to(
            DEVICE,
            non_blocking=True
        )

        # Ignorer les batches sans annotation
        if not (masks != IGNORE_INDEX).any():
            continue

        if training:

            optimizer.zero_grad(
                set_to_none=True
            )

        # Forward propagation
        with torch.set_grad_enabled(training):

            with torch.autocast(
                device_type=DEVICE.type,
                enabled=USE_AMP
            ):

                outputs = model(images)

                loss, ce_loss, dice_loss = (
                    criterion(outputs, masks)
                )

            if not torch.isfinite(loss).item():

                raise RuntimeError(
                    "Loss non valide detectee"
                )

            # Backpropagation
            if training:

                scaler.scale(loss).backward()

                scaler.unscale_(optimizer)

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                scaler.step(optimizer)
                scaler.update()

        # Mise a jour des metriques
        metrics.update(
            outputs.detach(),
            masks
        )

        total_loss += loss.item()
        total_ce += ce_loss.item()
        total_dice += dice_loss.item()

        processed_batches += 1

        progress.set_postfix({

            "loss": (
                f"{total_loss / processed_batches:.4f}"
            ),

            "lr": (
                f"{optimizer.param_groups[0]['lr']:.2e}"
                if training else "-"
            )

        })

    progress.close()

    if processed_batches == 0:

        raise RuntimeError(
            "Aucun batch valide"
        )

    results = metrics.compute()

    results["loss"] = (
        total_loss / processed_batches
    )

    results["ce_loss"] = (
        total_ce / processed_batches
    )

    results["dice_loss"] = (
        total_dice / processed_batches
    )

    # Verification de la matrice de confusion
    cm = results["confusion_matrix"]

    if cm.sum().item() == 0:
        raise RuntimeError("Matrice de confusion vide")

    accuracy_check = (
        cm.diag().sum().item()
        / cm.sum().item()
    )

    assert math.isclose(
        accuracy_check,
        results["pixel_accuracy"],
        abs_tol=1e-8
    ), "Incoherence Pixel Accuracy"

    return results


# ==========================================
# 4. Sauvegarde de l'historique
# ==========================================

def save_history(history, output_dir):

    if not history:
        return

    csv_path = (
        output_dir / "training_history.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0].keys())
        )

        writer.writeheader()
        writer.writerows(history)


# ==========================================
# 5. Courbes d'apprentissage
# ==========================================

def plot_history(history, output_dir):

    epochs = [
        row["epoch"] for row in history
    ]

    configurations = [

        (
            "train_loss",
            "val_loss",
            "Training and Validation Loss",
            "Loss",
            "loss_curve.png"
        ),

        (
            "train_miou",
            "val_miou",
            "Training and Validation mIoU",
            "Mean IoU (%)",
            "miou_curve.png"
        ),

        (
            "train_accuracy",
            "val_accuracy",
            "Training and Validation Accuracy",
            "Pixel Accuracy (%)",
            "accuracy_curve.png"
        ),

        (
            "train_dice",
            "val_dice",
            "Training and Validation Dice",
            "Dice Score (%)",
            "dice_curve.png"
        )

    ]

    for train_key, val_key, title, ylabel, name in configurations:

        factor = (
            1 if train_key == "train_loss"
            else 100
        )

        train_values = [
            row[train_key] * factor
            for row in history
        ]

        val_values = [
            row[val_key] * factor
            for row in history
        ]

        plt.figure(figsize=(9, 6))

        plt.plot(
            epochs,
            train_values,
            marker="o",
            label="Training"
        )

        plt.plot(
            epochs,
            val_values,
            marker="s",
            label="Validation"
        )

        plt.title(title)
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)

        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            output_dir / name,
            dpi=200
        )

        plt.close()


# ==========================================
# 6. Programme principal
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke-test",
        action="store_true"
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS
    )

    args = parser.parse_args()

    if args.smoke_test and args.resume:
        parser.error(
            "Smoke test et resume incompatibles"
        )

    set_seed(SEED)

    # Separer les tests du vrai entrainement
    run_name = (
        "smoke_test" if args.smoke_test
        else "training"
    )

    output_dir = ROOT / "outputs" / run_name

    checkpoint_dir = (
        output_dir / "checkpoints"
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    best_path = (
        checkpoint_dir / "best_model.pth"
    )

    last_path = (
        checkpoint_dir / "last_model.pth"
    )

    epochs = (
        1 if args.smoke_test
        else args.epochs
    )

    print("=" * 60)
    print("AI4MARS - U-NET TRAINING")
    print("=" * 60)

    print("\nDevice :", DEVICE)
    print("Mixed Precision :", USE_AMP)
    print("Epochs :", epochs)
    print("Smoke test :", args.smoke_test)

    if DEVICE.type == "cuda":

        print(
            "GPU :",
            torch.cuda.get_device_name(0)
        )

    # Chargement des donnees
    train_loader, val_loader = (
        create_dataloaders()
    )

    # Construction du modele
    model = build_model().to(DEVICE)

    criterion = CombinedLoss().to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=2,
            min_lr=1e-7
        )
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_AMP
    )

    best_miou = -float("inf")
    patience_counter = 0
    start_epoch = 1
    history = []

    # ======================================
    # 7. Reprise de l'entrainement
    # ======================================

    if args.resume:

        if not last_path.exists():

            raise FileNotFoundError(
                "Aucun checkpoint disponible"
            )

        checkpoint = torch.load(
            last_path,
            map_location=DEVICE,
            weights_only=True
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

        start_epoch = (
            checkpoint["epoch"] + 1
        )

        best_miou = checkpoint["best_miou"]

        patience_counter = (
            checkpoint["patience_counter"]
        )

        history = checkpoint["history"]

        print(
            "\nReprise a l'epoch :",
            start_epoch
        )

    elif last_path.exists() and not args.smoke_test:

        raise RuntimeError(
            "Entrainement existant. "
            "Utiliser --resume ou deplacer "
            "le dossier outputs/training."
        )

    if start_epoch > epochs:

        print("Nombre d'epochs deja atteint.")
        return

    # ======================================
    # 8. Boucle d'entrainement
    # ======================================

    for epoch in range(
        start_epoch,
        epochs + 1
    ):

        start_time = time.time()

        print("\n" + "=" * 60)

        print(
            f"EPOCH {epoch}/{epochs}"
        )

        print("=" * 60)

        if DEVICE.type == "cuda":

            torch.cuda.reset_peak_memory_stats()

        current_lr = (
            optimizer.param_groups[0]["lr"]
        )

        # Entrainement
        train_results = run_epoch(

            model,
            train_loader,
            criterion,

            optimizer=optimizer,
            scaler=scaler,

            max_batches=(
                20 if args.smoke_test
                else None
            )

        )

        # Validation
        val_results = run_epoch(

            model,
            val_loader,
            criterion,

            max_batches=(
                10 if args.smoke_test
                else None
            )

        )

        val_miou = val_results["mean_iou"]

        if not math.isfinite(val_miou):

            raise RuntimeError(
                "mIoU de validation non valide"
            )

        scheduler.step(val_miou)

        elapsed = time.time() - start_time

        row = {

            "epoch": epoch,

            "train_loss":
                train_results["loss"],

            "val_loss":
                val_results["loss"],

            "train_miou":
                train_results["mean_iou"],

            "val_miou":
                val_miou,

            "train_accuracy":
                train_results["pixel_accuracy"],

            "val_accuracy":
                val_results["pixel_accuracy"],

            "train_dice":
                train_results["mean_dice"],

            "val_dice":
                val_results["mean_dice"],

            "learning_rate":
                current_lr,

            "duration_seconds":
                elapsed

        }

        history.append(row)

        # Affichage des resultats
        print("\nRESULTATS DE L'EPOCH")

        print(
            f"Train Loss : "
            f"{row['train_loss']:.4f}"
        )

        print(
            f"Validation Loss : "
            f"{row['val_loss']:.4f}"
        )

        print(
            f"Train mIoU : "
            f"{row['train_miou'] * 100:.2f}%"
        )

        print(
            f"Validation mIoU : "
            f"{val_miou * 100:.2f}%"
        )

        print(
            f"Duree : {elapsed / 60:.2f} min"
        )

        print_metrics(val_results)

        if DEVICE.type == "cuda":

            memory = (
                torch.cuda.max_memory_allocated()
                / 1024**2
            )

            print(
                f"Memoire GPU maximale : "
                f"{memory:.2f} MiB"
            )

        # ==================================
        # 9. Early Stopping
        # ==================================

        improved = val_miou > best_miou

        if improved:

            best_miou = val_miou
            patience_counter = 0

        else:

            patience_counter += 1

        # ==================================
        # 10. Sauvegarde des checkpoints
        # ==================================

        checkpoint = {

            "epoch": epoch,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "scheduler_state_dict":
                scheduler.state_dict(),

            "scaler_state_dict":
                scaler.state_dict(),

            "best_miou":
                best_miou,

            "patience_counter":
                patience_counter,

            "history":
                history

        }

        torch.save(
            checkpoint,
            last_path
        )

        if improved:

            torch.save(
                checkpoint,
                best_path
            )

            print(
                "\nNouveau meilleur modele sauvegarde !"
            )

        save_history(
            history,
            output_dir
        )

        plot_history(
            history,
            output_dir
        )

        print(
            f"\nMeilleur mIoU : "
            f"{best_miou * 100:.2f}%"
        )

        print(
            f"Early stopping : "
            f"{patience_counter}/{PATIENCE}"
        )

        if patience_counter >= PATIENCE:

            print("\nEarly stopping active.")
            break

    print("\n" + "=" * 60)

    print("ENTRAINEMENT TERMINE")

    print("=" * 60)

    print(
        f"Meilleur mIoU : "
        f"{best_miou * 100:.2f}%"
    )

    print("\nResultats sauvegardes dans :")

    print(output_dir)


if __name__ == "__main__":

    main()
