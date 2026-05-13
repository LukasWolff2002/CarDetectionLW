"""
config.py — Hiperparámetros y configuración global del detector de autos.
"""

# ── Rutas ──────────────────────────────────────────────────────────────────────
DINOV3_REPO_DIR = "/Users/lukaswolff/Desktop/26_10/RECONOCIMIENTO_VISUAL/DetectorSelfMade/dinov3"
DINOV3_WEIGHTS  = "/Users/lukaswolff/Desktop/26_10/RECONOCIMIENTO_VISUAL/DetectorSelfMade/dinov3_vitb16.pth"

# ── Imagen ─────────────────────────────────────────────────────────────────────
IMAGE_SIZE   = 256   # Imágenes cuadradas (256×256)
PATCH_SIZE   = 16    # Patch size del ViT-B/16
GRID_SIZE    = IMAGE_SIZE // PATCH_SIZE   # 16 → 16×16 celdas en el feature map

# ── Encoder ────────────────────────────────────────────────────────────────────
ENCODER_DIM  = 768   # Dimensión de salida del ViT-B de DINOv3
FEATURE_DIM  = 256   # Dimensión proyectada para el decoder

# ── Decoder ────────────────────────────────────────────────────────────────────
NUM_CLASSES  = 1     # Clase binaria: "auto"
NUM_OUTPUTS  = 5     # x, y, w, h, conf

# ── Loss ───────────────────────────────────────────────────────────────────────
LAMBDA_BOX   = 5.0   # Peso de Lbox (L2) respecto a Lclass (BCE)
POS_WEIGHT   = 2.0  # Peso para la clase positiva en BCE (compensa desbalanceo)
                     # Subido de 10 → 50: ratio neg/pos real es ~100:1 con grid 16×16

# ── Entrenamiento ──────────────────────────────────────────────────────────────
BATCH_SIZE   = 16
NUM_EPOCHS   = 10
LEARNING_RATE = 3e-5   # antes 1e-4
WEIGHT_DECAY  = 1e-4
NUM_WORKERS   = 4

# ── Inferencia ─────────────────────────────────────────────────────────────────
CONF_THRESHOLD = 0.8   # Umbral de confianza para NMS
NMS_IOU_THRESHOLD = 0.4

# ── Checkpoint ─────────────────────────────────────────────────────────────────
CHECKPOINT_DIR = "./checkpoints"
CHECKPOINT_EVERY = 5   # Guardar cada N épocas