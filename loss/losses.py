"""
loss/losses.py — Funciones de loss para el detector anchor-free.

    Lbox   : Pérdida L2 (MSE) sobre (x, y, w, h) — solo en celdas positivas.
    Lclass : Pérdida BCE sobre la confianza — en TODAS las celdas.
    Ltotal : λ·Lbox + Lclass

Formato del ground truth (target):
    Tensor [B, 5, H', W'] donde cada canal es:
        0: x_offset   — x del centro relativo a la celda [0, 1]
        1: y_offset   — y del centro relativo a la celda [0, 1]
        2: w          — ancho relativo a la imagen [0, 1]
        3: h          — alto relativo a la imagen [0, 1]
        4: obj_mask   — 1.0 si hay objeto en esta celda, 0.0 si no

Formato del raw_preds (salida del decoder):
    Tensor [B, 5, H', W'] con valores sin activar (logits para conf,
    valores sin restricción para x, y, w, h).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import LAMBDA_BOX, POS_WEIGHT


class DetectionLoss(nn.Module):
    """
    Loss combinada para el detector anchor-free.

    Lbox (L2 / MSE):
        Se calcula únicamente en celdas donde obj_mask == 1.
        Se aplica sobre (x, y, w, h) con sigmoid previo para
        interpretar las predicciones como probabilidades/offsets.

    Lclass (BCE):
        Se calcula en todas las celdas.
        Usa pos_weight para compensar el fuerte desbalanceo entre
        celdas positivas y negativas.

    Args:
        lambda_box (float): Peso de Lbox en la loss total.
        pos_weight (float): Peso de la clase positiva en BCE.
    """

    def __init__(
        self,
        lambda_box: float = LAMBDA_BOX,
        pos_weight: float = POS_WEIGHT,
    ):
        super().__init__()

        self.lambda_box = lambda_box

        # pos_weight > 1 penaliza más los falsos negativos (no detectar un auto)
        self.register_buffer(
            "pos_weight",
            torch.tensor([pos_weight])
        )

    def forward(
        self,
        raw_preds: torch.Tensor,
        targets: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Calcula Lbox, Lclass y Ltotal.

        Args:
            raw_preds: Predicciones brutas del decoder [B, 5, H', W'].
            targets:   Ground truth [B, 5, H', W'].

        Returns:
            Dict con:
                "loss_box"   : Lbox  (L2, solo celdas positivas)
                "loss_class" : Lclass (BCE, todas las celdas)
                "loss_total" : λ·Lbox + Lclass
        """
        # ── Separar canales ──────────────────────────────────────────────────
        pred_box  = raw_preds[:, :4, :, :]   # [B, 4, H', W'] — x, y, w, h
        pred_conf = raw_preds[:, 4,  :, :]   # [B, H', W']    — confianza (logit)

        gt_box    = targets[:, :4, :, :]     # [B, 4, H', W'] — valores [0, 1]
        obj_mask  = targets[:, 4,  :, :]     # [B, H', W']    — 0.0 / 1.0

        # ── Lbox: MSE solo en celdas positivas ───────────────────────────────
        loss_box = self._lbox(pred_box, gt_box, obj_mask)

        # ── Lclass: BCE en todas las celdas ──────────────────────────────────
        loss_class = self._lclass(pred_conf, obj_mask)

        # ── Loss total ────────────────────────────────────────────────────────
        loss_total = self.lambda_box * loss_box + loss_class

        return {
            "loss_box":   loss_box,
            "loss_class": loss_class,
            "loss_total": loss_total,
        }

    def _lbox(
        self,
        pred_box: torch.Tensor,
        gt_box:   torch.Tensor,
        obj_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Lbox — Pérdida L2 (MSE) sobre (x, y, w, h).

        Solo se penaliza en celdas donde obj_mask == 1.
        Aplicamos sigmoid a las predicciones para que sean comparables
        con los targets que ya están en [0, 1].

        Args:
            pred_box: [B, 4, H', W'] valores sin activar.
            gt_box:   [B, 4, H', W'] valores ground truth en [0, 1].
            obj_mask: [B, H', W'] máscara binaria de celdas con objeto.

        Returns:
            Escalar con la pérdida L2 media sobre celdas positivas.
        """
        # Activar predicciones al rango [0, 1]
        pred_box_sigmoid = torch.sigmoid(pred_box)  # [B, 4, H', W']

        # Expandir máscara para cubrir los 4 canales: [B, 4, H', W']
        mask = obj_mask.unsqueeze(1).expand_as(pred_box_sigmoid)

        # MSE por elemento
        # Cambiamos MSE por Smooth L1 Loss para evitar muerte de gradientes
        # por culpa de la saturación del Sigmoid.
        mse = F.smooth_l1_loss(pred_box_sigmoid, gt_box, reduction="none")  # [B, 4, H', W']

        # Sumar solo en celdas positivas, luego normalizar
        num_pos = obj_mask.sum().clamp(min=1.0)
        loss_box = (mse * mask).sum() / (num_pos * 4)  # dividir por 4 canales

        return loss_box

    def _lclass(
        self,
        pred_conf: torch.Tensor,
        obj_mask:  torch.Tensor,
    ) -> torch.Tensor:
        """
        Lclass — Binary Cross Entropy sobre la confianza de objeto.

        Se calcula en TODAS las celdas (positivas y negativas),
        usando pos_weight para compensar el desbalanceo.

        Args:
            pred_conf: [B, H', W'] logits de confianza (sin sigmoid).
            obj_mask:  [B, H', W'] target binario 0.0 / 1.0.

        Returns:
            Escalar con la pérdida BCE media.
        """
        loss_class = F.binary_cross_entropy_with_logits(
            pred_conf,
            obj_mask,
            pos_weight=self.pos_weight,
            reduction="mean",
        )
        return loss_class
