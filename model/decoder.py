"""
model/decoder.py — Decoder anchor-free para detección de autos.

Arquitectura (profundizada):
    [B, 256, H', W']
        ↓ Conv 3×3 + BN + ReLU   (bloque 1)
        ↓ Conv 3×3 + BN + ReLU   (bloque 2)
        ↓ Conv 3×3 + BN + ReLU   (bloque 3)
        ↓ Conv 1×1
    [B, 5, H', W']

Cada celda (i, j) del feature map predice una bounding box:
    - (x, y)  : coordenadas del centro relativas a la celda [0, 1]
    - (w, h)  : tamaño relativo a la imagen completa [0, 1]
    - conf    : confianza de que hay un auto en esta celda [0, 1]

Las salidas brutas del decoder se interpretan así durante el post-procesamiento:
    x_abs = (sigmoid(x_raw) + col_idx) / grid_size
    y_abs = (sigmoid(y_raw) + row_idx) / grid_size
    w_abs = sigmoid(w_raw)
    h_abs = sigmoid(h_raw)
    conf  = sigmoid(conf_raw)
"""

import torch
import torch.nn as nn

from config import FEATURE_DIM, NUM_OUTPUTS


class AnchorFreeDecoder(nn.Module):
    """
    Decoder anchor-free con cabeza profunda: 3 bloques Conv 3×3 + Conv 1×1.

    Los 3 bloques Conv 3×3 dan al decoder más capacidad para combinar el
    contexto espacial de DINOv3 (backbone congelado) en una decisión por
    celda. Cada bloque mantiene H' y W' constantes (padding=1).

    Args:
        feature_dim (int): Número de canales de entrada (default: 256).
        num_outputs (int): Canales de salida = 5 (x, y, w, h, conf).
        hidden_dim (int): Canales intermedios de los bloques Conv 3×3 (default: 256).
        num_blocks (int): Número de bloques Conv 3×3 + BN + ReLU (default: 3).
    """

    def __init__(
        self,
        feature_dim: int = FEATURE_DIM,
        num_outputs: int = NUM_OUTPUTS,
        hidden_dim: int = FEATURE_DIM,
        num_blocks: int = 3,
    ):
        super().__init__()

        # ── Cabeza profunda: N bloques Conv 3×3 + BN + ReLU ──────────────────
        # El primer bloque proyecta feature_dim → hidden_dim.
        # Los siguientes mantienen hidden_dim → hidden_dim.
        blocks = []
        in_ch = feature_dim
        for _ in range(num_blocks):
            blocks.extend([
                nn.Conv2d(in_ch, hidden_dim, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU(inplace=True),
            ])
            in_ch = hidden_dim
        self.conv_blocks = nn.Sequential(*blocks)

        # ── Conv 1×1: proyecta a las predicciones finales ─────────────────────
        # Sin activación: las activaciones se aplican en el cálculo de loss
        # o en el post-procesamiento (sigmoid por canal).
        self.conv1x1 = nn.Conv2d(hidden_dim, num_outputs, kernel_size=1)

        self._initialize_weights()

    def _initialize_weights(self):
        """Inicialización estándar He para conv layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

            if self.conv1x1.bias is not None:
                nn.init.constant_(self.conv1x1.bias[4], -4.59)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            features: Feature map del encoder [B, 256, H', W'].

        Returns:
            preds: Predicciones brutas [B, 5, H', W'].
                   Canal 0: x_raw
                   Canal 1: y_raw
                   Canal 2: w_raw
                   Canal 3: h_raw
                   Canal 4: conf_raw
        """
        x = self.conv_blocks(features)   # [B, 256, H', W']
        x = self.conv1x1(x)              # [B, 5,   H', W']
        return x


def decode_predictions(
    raw_preds: torch.Tensor,
    grid_size: int,
) -> torch.Tensor:
    """
    Convierte las salidas brutas del decoder en coordenadas absolutas [0, 1].

    Este método se usa durante la INFERENCIA (no en el cálculo de loss).
    Durante el entrenamiento el loss trabaja directamente con los valores
    brutos o aplicando sigmoid de forma selectiva.

    Args:
        raw_preds: Tensor [B, 5, H', W'] con valores sin activar.
        grid_size: Número de celdas en cada dimensión (H' == W').

    Returns:
        decoded: Tensor [B, H', W', 5] con (x, y, w, h, conf) en [0, 1].
    """
    device = raw_preds.device
    B, C, H, W = raw_preds.shape

    # Aplicar sigmoid a todos los canales para llevar a [0, 1]
    preds = torch.sigmoid(raw_preds)  # [B, 5, H', W']

    # Crear grillas de índices de celda (offset)
    # col_idx[i, j] = j  (índice de columna)
    # row_idx[i, j] = i  (índice de fila)
    col_idx = torch.arange(W, device=device).float().view(1, 1, W).expand(1, H, W)
    row_idx = torch.arange(H, device=device).float().view(1, H, 1).expand(1, H, W)

    # x_abs = (sigmoid(x_raw) + col_idx) / grid_size  → coordenada absoluta [0,1]
    # y_abs = (sigmoid(y_raw) + row_idx) / grid_size
    x_abs = (preds[:, 0, :, :] + col_idx) / grid_size  # [B, H', W']
    y_abs = (preds[:, 1, :, :] + row_idx) / grid_size  # [B, H', W']
    w_abs = preds[:, 2, :, :]                            # [B, H', W']
    h_abs = preds[:, 3, :, :]                            # [B, H', W']
    conf  = preds[:, 4, :, :]                            # [B, H', W']

    # Apilar y reorganizar a [B, H', W', 5]
    decoded = torch.stack([x_abs, y_abs, w_abs, h_abs, conf], dim=1)
    decoded = decoded.permute(0, 2, 3, 1)  # [B, H', W', 5]

    return decoded