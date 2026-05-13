"""
train.py — Loop de entrenamiento del detector de autos.

Uso:
    python train.py

Configuración en config.py. Los pesos de DINOv3 se deben descargar
manualmente desde https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/
y configurar DINOV3_REPO_DIR y DINOV3_WEIGHTS en config.py.
"""

import os
import time
from pathlib import Path

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from model.detector import CarDetector
from loss.losses import DetectionLoss
from data.dataset import build_dataloaders
from config import (
    BATCH_SIZE,
    NUM_EPOCHS,
    LEARNING_RATE,
    WEIGHT_DECAY,
    CHECKPOINT_DIR,
    CHECKPOINT_EVERY,
    LAMBDA_BOX,
    POS_WEIGHT,
)


# ── Directorios de datos (editar según tu estructura) ─────────────────────────
TRAIN_IMAGES = "./dataset/images/train"
TRAIN_LABELS = "./dataset/labels/train"
VAL_IMAGES   = "./dataset/images/val"
VAL_LABELS   = "./dataset/labels/val"


def train_one_epoch(
    model: CarDetector,
    loader: torch.utils.data.DataLoader,
    criterion: DetectionLoss,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
) -> dict[str, float]:
    """Entrena el modelo por una época completa."""
    model.train()

    total_box   = 0.0
    total_class = 0.0
    total_loss  = 0.0
    n_batches   = len(loader)

    for batch_idx, (images, targets) in enumerate(loader):
        images  = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad()

        raw_preds = model(images)
        losses = criterion(raw_preds, targets)

        losses["loss_total"].backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), max_norm=1.0)
        optimizer.step()

        total_box   += losses["loss_box"].item()
        total_class += losses["loss_class"].item()
        total_loss  += losses["loss_total"].item()

        if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == n_batches:
            print(
                f"  Epoch {epoch} [{batch_idx+1}/{n_batches}] "
                f"Lbox={losses['loss_box'].item():.4f}  "
                f"Lclass={losses['loss_class'].item():.4f}  "
                f"Ltotal={losses['loss_total'].item():.4f}"
            )

    return {
        "loss_box":   total_box   / n_batches,
        "loss_class": total_class / n_batches,
        "loss_total": total_loss  / n_batches,
    }


@torch.no_grad()
def validate(
    model: CarDetector,
    loader: torch.utils.data.DataLoader,
    criterion: DetectionLoss,
    device: torch.device,
) -> dict[str, float]:
    """Evalúa el modelo en el conjunto de validación."""
    model.eval()

    total_box   = 0.0
    total_class = 0.0
    total_loss  = 0.0
    n_batches   = len(loader)

    for images, targets in loader:
        images  = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        raw_preds = model(images)
        losses = criterion(raw_preds, targets)

        total_box   += losses["loss_box"].item()
        total_class += losses["loss_class"].item()
        total_loss  += losses["loss_total"].item()

    return {
        "loss_box":   total_box   / n_batches,
        "loss_class": total_class / n_batches,
        "loss_total": total_loss  / n_batches,
    }


def save_checkpoint(
    model: CarDetector,
    optimizer: optim.Optimizer,
    scheduler,
    epoch: int,
    val_loss: float,
    path: Path,
) -> None:
    """Guarda un checkpoint completo."""
    torch.save(
        {
            "epoch": epoch,
            "val_loss": val_loss,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        },
        path,
    )
    print(f"  [Checkpoint] Guardado en {path}")


def load_checkpoint(
    model: CarDetector,
    optimizer: optim.Optimizer,
    scheduler,
    path: Path,
    device: torch.device,
) -> int:
    """Carga un checkpoint y devuelve la época de inicio."""
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    print(f"  [Checkpoint] Cargado desde época {ckpt['epoch']}")
    return ckpt["epoch"] + 1


def main():
    # ── Dispositivo ───────────────────────────────────────────────────────────
    device = torch.device(
        "mps"  if torch.backends.mps.is_available() else
        "cuda" if torch.cuda.is_available() else
        "cpu"
    )
    print(f"[Setup] Dispositivo: {device}")

    # ── Modelo ────────────────────────────────────────────────────────────────
    model = CarDetector().to(device)
    params = model.count_parameters()
    print(
        f"[Setup] Parámetros totales:     {params['total']:,}\n"
        f"        Parámetros entrenables: {params['trainable']:,}\n"
        f"        Parámetros congelados:  {params['frozen']:,}"
    )

    # ── Loss ──────────────────────────────────────────────────────────────────
    criterion = DetectionLoss(lambda_box=LAMBDA_BOX, pos_weight=POS_WEIGHT).to(device)

    # ── Optimizer: solo sobre parámetros entrenables ──────────────────────────
    optimizer = optim.AdamW(
        model.trainable_parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    # ── Scheduler: Cosine Annealing ───────────────────────────────────────────
    scheduler = CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS, eta_min=1e-6)

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, val_loader = build_dataloaders(
        train_images=TRAIN_IMAGES,
        train_labels=TRAIN_LABELS,
        val_images=VAL_IMAGES,
        val_labels=VAL_LABELS,
    )

    # ── Checkpoint dir ────────────────────────────────────────────────────────
    ckpt_dir = Path(CHECKPOINT_DIR)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Reanudar desde checkpoint si existe
    start_epoch = 1
    resume_path = ckpt_dir / "last.pth"
    if resume_path.exists():
        start_epoch = load_checkpoint(model, optimizer, scheduler, resume_path, device)

    # ── Bucle de entrenamiento ────────────────────────────────────────────────
    best_val_loss = float("inf")

    for epoch in range(start_epoch, NUM_EPOCHS + 1):
        t0 = time.time()
        print(f"\n{'='*60}")
        print(f"ÉPOCA {epoch}/{NUM_EPOCHS}  —  lr={scheduler.get_last_lr()[0]:.2e}")
        print(f"{'='*60}")

        train_metrics = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch)
        val_metrics   = validate(model, val_loader, criterion, device)

        scheduler.step()

        elapsed = time.time() - t0
        print(
            f"\n  TRAIN → Lbox={train_metrics['loss_box']:.4f}  "
            f"Lclass={train_metrics['loss_class']:.4f}  "
            f"Ltotal={train_metrics['loss_total']:.4f}"
        )
        print(
            f"  VAL   → Lbox={val_metrics['loss_box']:.4f}  "
            f"Lclass={val_metrics['loss_class']:.4f}  "
            f"Ltotal={val_metrics['loss_total']:.4f}"
        )
        print(f"  Tiempo: {elapsed:.1f}s")

        # Guardar último checkpoint
        save_checkpoint(model, optimizer, scheduler, epoch, val_metrics["loss_total"], resume_path)

        # Guardar mejor modelo
        if val_metrics["loss_total"] < best_val_loss:
            best_val_loss = val_metrics["loss_total"]
            best_path = ckpt_dir / "best.pth"
            save_checkpoint(model, optimizer, scheduler, epoch, best_val_loss, best_path)
            print(f"  [Best] Nuevo mejor modelo con val_loss={best_val_loss:.4f}")

        # Checkpoint periódico
        if epoch % CHECKPOINT_EVERY == 0:
            periodic_path = ckpt_dir / f"epoch_{epoch:03d}.pth"
            save_checkpoint(model, optimizer, scheduler, epoch, val_metrics["loss_total"], periodic_path)

    print(f"\n[Fin] Entrenamiento completo. Mejor val_loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    main()
