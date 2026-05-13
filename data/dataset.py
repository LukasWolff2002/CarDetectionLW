"""
data/dataset.py — Dataset para detección de autos con formato YOLO.

Formato de anotaciones esperado (YOLO txt):
    Un archivo .txt por imagen, mismo nombre de archivo.
    Cada línea: <class_id> <x_center> <y_center> <width> <height>
    Todas las coordenadas normalizadas a [0, 1].
    class_id = 0 (solo clase "auto").

Estructura de directorios esperada:
    dataset/
        images/
            train/  img001.jpg  img002.jpg  ...
            val/    img100.jpg  ...
        labels/
            train/  img001.txt  img002.txt  ...
            val/    img100.txt  ...

El Dataset genera targets en formato [5, H', W'] para la loss:
    Canal 0-3: x_offset, y_offset, w, h (solo en celda responsable)
    Canal 4:   obj_mask (1.0 si hay objeto, 0.0 si no)

La "celda responsable" de un objeto es aquella cuyo centro coincide
con el centro del bounding box ground truth.
"""

import os
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import v2
from PIL import Image

from config import IMAGE_SIZE, GRID_SIZE, BATCH_SIZE, NUM_WORKERS


# ── Transforms ────────────────────────────────────────────────────────────────

def make_train_transform(image_size: int = IMAGE_SIZE) -> v2.Compose:
    """Augmentaciones para entrenamiento."""
    return v2.Compose([
        v2.ToImage(),
        v2.Resize((image_size, image_size), antialias=True),
        v2.RandomHorizontalFlip(p=0.5),
        v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(
            mean=(0.485, 0.456, 0.406),   # ImageNet stats (LVD-1689M weights)
            std=(0.229, 0.224, 0.225),
        ),
    ])


def make_val_transform(image_size: int = IMAGE_SIZE) -> v2.Compose:
    """Transform de validación (sin augmentación)."""
    return v2.Compose([
        v2.ToImage(),
        v2.Resize((image_size, image_size), antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])


# ── Dataset ───────────────────────────────────────────────────────────────────

class CarDetectionDataset(Dataset):
    """
    Dataset de detección de autos en formato YOLO.

    Args:
        images_dir (str | Path): Directorio con las imágenes.
        labels_dir (str | Path): Directorio con los archivos .txt de anotaciones.
        transform: Transform de torchvision a aplicar a las imágenes.
        grid_size (int): Tamaño del feature map (default: 16).
    """

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def __init__(
        self,
        images_dir: str | Path,
        labels_dir: str | Path,
        transform=None,
        grid_size: int = GRID_SIZE,
    ):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.transform  = transform
        self.grid_size  = grid_size

        # Listar todas las imágenes con anotación disponible
        self.samples = self._collect_samples()

        if len(self.samples) == 0:
            raise ValueError(
                f"No se encontraron imágenes en {images_dir}. "
                "Verifica que el directorio existe y contiene imágenes."
            )

    def _collect_samples(self) -> list[tuple[Path, Path]]:
        """Devuelve lista de (image_path, label_path) con anotación existente."""
        samples = []
        for img_path in sorted(self.images_dir.iterdir()):
            if img_path.suffix.lower() not in self.EXTENSIONS:
                continue
            label_path = self.labels_dir / (img_path.stem + ".txt")
            if label_path.exists():
                samples.append((img_path, label_path))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path, label_path = self.samples[idx]

        # ── Cargar imagen ─────────────────────────────────────────────────────
        image = Image.open(img_path).convert("RGB")

        # Guardar dimensiones originales antes del transform
        # (los bboxes ya vienen normalizados en YOLO, no necesitamos escalar)
        if self.transform is not None:
            image = self.transform(image)  # [3, H, W]

        # ── Cargar anotaciones ────────────────────────────────────────────────
        boxes = self._load_labels(label_path)  # Lista de [x, y, w, h] en [0,1]

        # ── Construir target [5, H', W'] ─────────────────────────────────────
        target = self._build_target(boxes)

        return image, target

    def _load_labels(self, label_path: Path) -> list[list[float]]:
        """
        Lee el archivo YOLO y devuelve lista de bboxes [x, y, w, h].
        Ignora el class_id (siempre 0 = auto).
        """
        boxes = []
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                # parts[0] = class_id (ignorado, siempre "auto")
                x, y, w, h = map(float, parts[1:5])
                boxes.append([x, y, w, h])
        return boxes

    def _build_target(self, boxes: list[list[float]]) -> torch.Tensor:
        """
        Construye el target [5, grid_size, grid_size] a partir de una lista de boxes.

        Para cada bounding box:
          - Determinar la celda responsable: (col, row) = int(x * G), int(y * G)
          - En esa celda asignar:
              canal 0: x_offset = x * G - col  (posición dentro de la celda)
              canal 1: y_offset = y * G - row
              canal 2: w  (ancho relativo a la imagen)
              canal 3: h  (alto relativo a la imagen)
              canal 4: 1.0 (hay objeto)

        Args:
            boxes: Lista de [x_center, y_center, width, height] en [0, 1].

        Returns:
            target: Tensor [5, grid_size, grid_size].
        """
        G = self.grid_size
        target = torch.zeros(5, G, G, dtype=torch.float32)

        for (x, y, w, h) in boxes:
            # Celda responsable
            col = min(int(x * G), G - 1)
            row = min(int(y * G), G - 1)

            # Solo asignar si la celda no tiene ya un objeto (tomar el primero)
            if target[4, row, col] == 0.0:
                target[0, row, col] = x * G - col   # x_offset en [0, 1]
                target[1, row, col] = y * G - row   # y_offset en [0, 1]
                target[2, row, col] = w              # w relativo
                target[3, row, col] = h              # h relativo
                target[4, row, col] = 1.0            # obj_mask

        return target


# ── DataLoaders ───────────────────────────────────────────────────────────────

def build_dataloaders(
    train_images: str,
    train_labels: str,
    val_images:   str,
    val_labels:   str,
    batch_size:   int = BATCH_SIZE,
    num_workers:  int = NUM_WORKERS,
    image_size:   int = IMAGE_SIZE,
    grid_size:    int = GRID_SIZE,
) -> tuple[DataLoader, DataLoader]:
    """
    Construye los DataLoaders de entrenamiento y validación.

    Args:
        train_images: Directorio de imágenes de entrenamiento.
        train_labels: Directorio de etiquetas de entrenamiento.
        val_images:   Directorio de imágenes de validación.
        val_labels:   Directorio de etiquetas de validación.
        batch_size:   Tamaño del batch.
        num_workers:  Workers del DataLoader.
        image_size:   Lado de la imagen cuadrada.
        grid_size:    Tamaño del feature map.

    Returns:
        (train_loader, val_loader)
    """
    train_dataset = CarDetectionDataset(
        images_dir=train_images,
        labels_dir=train_labels,
        transform=make_train_transform(image_size),
        grid_size=grid_size,
    )

    val_dataset = CarDetectionDataset(
        images_dir=val_images,
        labels_dir=val_labels,
        transform=make_val_transform(image_size),
        grid_size=grid_size,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    print(f"[Dataset] Train: {len(train_dataset)} muestras | Val: {len(val_dataset)} muestras")
    return train_loader, val_loader
