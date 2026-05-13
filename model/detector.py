"""
model/detector.py — Modelo completo: DINOv3Encoder + AnchorFreeDecoder.

Pipeline:
    Imagen [B, 3, 256, 256]
        ↓ DINOv3Encoder (frozen backbone + proyección entrenable)
    Feature Map [B, 256, 16, 16]
        ↓ AnchorFreeDecoder (Conv 3×3 → Conv 1×1)
    Predicciones brutas [B, 5, 16, 16]
"""

import torch
import torch.nn as nn

from model.encoder import DINOv3Encoder
from model.decoder import AnchorFreeDecoder, decode_predictions
from config import (
    DINOV3_REPO_DIR,
    DINOV3_WEIGHTS,
    FEATURE_DIM,
    GRID_SIZE,
    CONF_THRESHOLD,
    NMS_IOU_THRESHOLD,
)


class CarDetector(nn.Module):
    """
    Detector anchor-free de autos usando DINOv3 ViT-B/16 como encoder.

    Parámetros entrenables: proyección del encoder (Conv 1×1) + decoder completo.
    Parámetros congelados: backbone de DINOv3.

    Args:
        repo_dir (str): Ruta al repositorio clonado de dinov3.
        weights (str): Ruta o URL a los pesos del ViT-B/16.
        feature_dim (int): Canales internos (default: 256).
        grid_size (int): Tamaño del feature map (default: 16).
    """

    def __init__(
        self,
        repo_dir: str = DINOV3_REPO_DIR,
        weights: str = DINOV3_WEIGHTS,
        feature_dim: int = FEATURE_DIM,
        grid_size: int = GRID_SIZE,
    ):
        super().__init__()

        self.grid_size = grid_size

        self.encoder = DINOv3Encoder(
            repo_dir=repo_dir,
            weights=weights,
            feature_dim=feature_dim,
            grid_size=grid_size,
        )

        self.decoder = AnchorFreeDecoder(
            feature_dim=feature_dim,
            num_outputs=5,
            hidden_dim=feature_dim,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass completo.

        Args:
            x: Imágenes [B, 3, 256, 256], normalizadas con ImageNet stats.

        Returns:
            raw_preds: Predicciones brutas [B, 5, 16, 16].
                       Se pasan directamente a las funciones de loss.
        """
        features  = self.encoder(x)      # [B, 256, 16, 16]
        raw_preds = self.decoder(features)  # [B, 5, 16, 16]
        return raw_preds

    @torch.no_grad()
    def predict(
        self,
        x: torch.Tensor,
        conf_threshold: float = CONF_THRESHOLD,
        nms_iou_threshold: float = NMS_IOU_THRESHOLD,
    ) -> list[list[dict]]:
        """
        Inferencia con post-procesamiento: sigmoid → filtrado → NMS.

        Args:
            x: Imágenes [B, 3, H, W].
            conf_threshold: Umbral de confianza para filtrar predicciones.
            nms_iou_threshold: Umbral IoU para NMS.

        Returns:
            Lista de listas de dicts. Para cada imagen en el batch, una lista
            de bounding boxes detectadas:
                [{"x": float, "y": float, "w": float, "h": float, "conf": float}]
            Las coordenadas están en [0, 1] relativas a la imagen.
        """
        self.eval()
        raw_preds = self.forward(x)  # [B, 5, 16, 16]

        # Decodificar a coordenadas absolutas [0, 1]
        decoded = decode_predictions(raw_preds, self.grid_size)  # [B, 16, 16, 5]

        results = []
        B = x.shape[0]

        for b in range(B):
            pred_map = decoded[b]  # [16, 16, 5]
            conf_map = pred_map[..., 4]  # [16, 16]

            # Filtrar celdas con confianza suficiente
            mask = conf_map >= conf_threshold
            boxes_raw = pred_map[mask]  # [N, 5]

            if boxes_raw.shape[0] == 0:
                results.append([])
                continue

            # Construir tensores para torchvision NMS
            # Formato torchvision: [x1, y1, x2, y2]
            xc = boxes_raw[:, 0]
            yc = boxes_raw[:, 1]
            w  = boxes_raw[:, 2]
            h  = boxes_raw[:, 3]
            scores = boxes_raw[:, 4]

            x1 = xc - w / 2
            y1 = yc - h / 2
            x2 = xc + w / 2
            y2 = yc + h / 2
            boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=1)

            # NMS
            keep = _nms(boxes_xyxy, scores, nms_iou_threshold)
            kept = boxes_raw[keep]

            image_results = []
            for det in kept:
                image_results.append({
                    "x": det[0].item(),
                    "y": det[1].item(),
                    "w": det[2].item(),
                    "h": det[3].item(),
                    "conf": det[4].item(),
                })
            results.append(image_results)

        return results

    def trainable_parameters(self):
        """Retorna solo los parámetros que se deben pasar al optimizer."""
        return [p for p in self.parameters() if p.requires_grad]

    def count_parameters(self) -> dict:
        """Resumen de parámetros totales vs entrenables."""
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total": total,
            "trainable": trainable,
            "frozen": total - trainable,
        }


def _nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    """
    Non-Maximum Suppression simple (sin depender de torchvision).

    Args:
        boxes:  [N, 4] en formato [x1, y1, x2, y2].
        scores: [N] confianza de cada caja.
        iou_threshold: Cajas con IoU > umbral se suprimen.

    Returns:
        Índices de las cajas a conservar.
    """
    if boxes.numel() == 0:
        return torch.tensor([], dtype=torch.long)

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)

    _, order = scores.sort(descending=True)
    keep = []

    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)

        if order.numel() == 1:
            break

        rest = order[1:]
        inter_x1 = x1[rest].clamp(min=x1[i].item())
        inter_y1 = y1[rest].clamp(min=y1[i].item())
        inter_x2 = x2[rest].clamp(max=x2[i].item())
        inter_y2 = y2[rest].clamp(max=y2[i].item())

        inter_area = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)
        union_area = areas[i] + areas[rest] - inter_area
        iou = inter_area / union_area.clamp(min=1e-6)

        order = rest[iou <= iou_threshold]

    return torch.tensor(keep, dtype=torch.long)
