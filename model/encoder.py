"""
model/encoder.py — Encoder basado en DINOv3 ViT-B/16 (completamente congelado).

Carga el modelo desde el repositorio local de DINOv3 via torch.hub.
Requiere:
  - DINOV3_REPO_DIR: ruta al repo clonado (contiene hubconf.py)
  - DINOV3_WEIGHTS:  ruta al archivo .pth descargado de Meta AI

El encoder:
  1. Carga DINOv3 ViT-B/16 desde el repo local.
  2. Congela todos sus parametros (no se entrena).
  3. Extrae los patch tokens (descartando el CLS token).
  4. Los reordena a un feature map 2D: [B, 768, H', W'].
  5. Proyecta a 256 canales: [B, 256, H', W'] mediante Conv 1x1 entrenable.
"""

import torch
import torch.nn as nn

from config import DINOV3_REPO_DIR, DINOV3_WEIGHTS, ENCODER_DIM, FEATURE_DIM, GRID_SIZE


class DINOv3Encoder(nn.Module):
    """
    Wrapper del encoder DINOv3 ViT-B/16 congelado con proyeccion a 256 canales.

    Args:
        repo_dir (str): Ruta local al repo clonado de facebookresearch/dinov3.
        weights (str): Ruta al archivo .pth de pesos del ViT-B/16.
        feature_dim (int): Dimension de salida tras la proyeccion (default: 256).
        grid_size (int): Tamano del feature map en cada dimension (default: 16).
    """

    def __init__(
        self,
        repo_dir: str = DINOV3_REPO_DIR,
        weights: str = DINOV3_WEIGHTS,
        feature_dim: int = FEATURE_DIM,
        grid_size: int = GRID_SIZE,
    ):
        super().__init__()

        self.grid_size   = grid_size
        self.encoder_dim = ENCODER_DIM
        self.feature_dim = feature_dim

        # 1. Cargar DINOv3 ViT-B/16 desde repo local
        print(f"[Encoder] Cargando DINOv3 ViT-B/16 desde repo local...")
        print(f"          Repo:   {repo_dir}")
        print(f"          Pesos:  {weights}")
        self.backbone = torch.hub.load(
            repo_dir,
            "dinov3_vitb16",
            source="local",
            weights=weights,
        )

        # 2. Congelar todos los parametros del encoder
        for param in self.backbone.parameters():
            param.requires_grad = False

        self.backbone.eval()
        print(f"[Encoder] Backbone cargado y congelado OK")

        # 3. Proyeccion entrenable: 768 -> 256 canales (Conv 1x1)
        self.proj = nn.Sequential(
            nn.Conv2d(self.encoder_dim, feature_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extrae el feature map espacial desde DINOv3.

        Args:
            x: Tensor de imagen [B, 3, H, W] (H == W, multiplo de 16).

        Returns:
            features: Feature map proyectado [B, 256, grid_size, grid_size].
        """
        B = x.shape[0]

        # forward_features() devuelve dict con "x_norm_patchtokens"
        # Shape: [B, num_patches, 768]
        with torch.no_grad():
            out = self.backbone.forward_features(x)

        # Patch tokens: [B, N, 768]  donde N = grid_size * grid_size
        patch_tokens = out["x_norm_patchtokens"]  # [B, N, 768]

        # Reordenar a feature map 2D: [B, 768, grid_size, grid_size]
        patch_tokens = patch_tokens.permute(0, 2, 1)       # [B, 768, N]
        feature_map  = patch_tokens.reshape(
            B, self.encoder_dim, self.grid_size, self.grid_size
        )

        # Proyectar a 256 canales: [B, 256, H', W']
        features = self.proj(feature_map)

        return features

    def train(self, mode: bool = True):
        """Mantiene el backbone SIEMPRE en eval mode durante entrenamiento."""
        super().train(mode)
        self.backbone.eval()
        return self