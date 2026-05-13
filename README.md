# Car Detector — DINOv3 + Anchor-Free Detection

Detector de autos de una sola clase usando **DINOv3 ViT-B/16** como encoder congelado y un decoder anchor-free propio. El modelo predice bounding boxes sobre un feature map de 16×16 celdas.

---

## Índice

1. [Arquitectura general](#1-arquitectura-general)
2. [Estructura de archivos](#2-estructura-de-archivos)
3. [Instalación y setup](#3-instalación-y-setup)
4. [Referencia de módulos y funciones](#4-referencia-de-módulos-y-funciones)
5. [Flujo de datos tensor a tensor](#5-flujo-de-datos-tensor-a-tensor)
6. [Sistema de coordenadas](#6-sistema-de-coordenadas)
7. [Funciones de Loss explicadas](#7-funciones-de-loss-explicadas)
8. [Uso rápido](#8-uso-rápido)

---

## 1. Arquitectura general

```
Imagen cuadrada [B, 3, 256, 256]
        │
        ▼
┌─────────────────────────────────┐
│  DINOv3 ViT-B/16  (CONGELADO)  │   86M parámetros, NO se entrenan
│  forward_features()             │
│  → patch tokens [B, 256, 768]   │
└─────────────────────────────────┘
        │  reshape + permute
        ▼
  Feature Map [B, 768, 16, 16]
        │
        ▼
┌─────────────────────────────────┐
│  Proyección  Conv 1×1           │   768 → 256 canales  (entrenable)
│  + BatchNorm + ReLU             │
└─────────────────────────────────┘
        │
        ▼
  Feature Map [B, 256, 16, 16]
        │
        ▼
┌─────────────────────────────────┐
│  AnchorFreeDecoder              │
│  Conv 3×3 (contexto espacial)   │   (entrenable)
│  Conv 1×1 (predicciones)        │
└─────────────────────────────────┘
        │
        ▼
  Predicciones brutas [B, 5, 16, 16]
  Canal 0: x_raw    offset x dentro de celda
  Canal 1: y_raw    offset y dentro de celda
  Canal 2: w_raw    ancho relativo a imagen
  Canal 3: h_raw    alto relativo a imagen
  Canal 4: conf_raw logit de confianza
```

**Parámetros entrenables:** proyección Conv 1×1 del encoder + decoder completo (~1.5M parámetros)
**Parámetros congelados:** backbone DINOv3 (~86M parámetros)

---

## 2. Estructura de archivos

```
car_detector/
│
├── config.py                  → Todos los hiperparámetros centralizados
│
├── model/
│   ├── encoder.py             → DINOv3Encoder (backbone congelado + proyección)
│   ├── decoder.py             → AnchorFreeDecoder + decode_predictions()
│   └── detector.py            → CarDetector (modelo completo) + _nms()
│
├── loss/
│   └── losses.py              → DetectionLoss (Lbox + Lclass)
│
├── data/
│   ├── dataset.py             → CarDetectionDataset + build_dataloaders()
│   └── prepare_dataset.py     → Conversión de datasets a formato propio
│
├── train.py                   → Loop de entrenamiento completo
├── evaluate.py                → Cálculo de mAP, precision, recall, F1
└── infer.py                   → Inferencia sobre imagen / directorio / video
```

---

## 3. Instalación y setup

```bash
# 1. Clonar DINOv3
git clone https://github.com/facebookresearch/dinov3

# 2. Descargar pesos ViT-B/16 desde Meta AI
#    Archivo: dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth
wget -O dinov3_vitb16.pth "<URL_DEL_EMAIL>"

# 3. Instalar dependencias
pip install torch torchvision Pillow torchmetrics termcolor omegaconf einops fvcore

# 4. Configurar rutas en config.py
DINOV3_REPO_DIR = "/ruta/absoluta/a/dinov3"
DINOV3_WEIGHTS  = "/ruta/absoluta/a/dinov3_vitb16.pth"

# 5. Limpiar caché si hay conflicto de pesos
rm -rf ~/.cache/torch/hub/checkpoints/dinov3_vitb16.pth
```

**Apple Silicon (M2/M3):** PyTorch usa el backend MPS automáticamente si está disponible. El código detecta el device con:
```python
device = torch.device(
    "mps"  if torch.backends.mps.is_available() else
    "cuda" if torch.cuda.is_available() else "cpu"
)
```

---

## 4. Referencia de módulos y funciones

---

### 4.1 `config.py`

Archivo central de configuración. **Todos los demás módulos importan desde aquí.** No contiene clases ni funciones, solo constantes.

| Constante | Valor | Descripción |
|---|---|---|
| `DINOV3_REPO_DIR` | — | Ruta al repo clonado de DINOv3 |
| `DINOV3_WEIGHTS` | — | Ruta al archivo `.pth` de pesos |
| `IMAGE_SIZE` | 256 | Lado de la imagen cuadrada de entrada |
| `PATCH_SIZE` | 16 | Tamaño del patch del ViT-B/16 |
| `GRID_SIZE` | 16 | `IMAGE_SIZE // PATCH_SIZE` → celdas del feature map |
| `ENCODER_DIM` | 768 | Dimensión de salida del ViT-B |
| `FEATURE_DIM` | 256 | Dimensión proyectada para el decoder |
| `NUM_OUTPUTS` | 5 | Canales de salida del decoder: x, y, w, h, conf |
| `LAMBDA_BOX` | 5.0 | Peso de Lbox en la loss total |
| `POS_WEIGHT` | 10.0 | Peso clase positiva en BCE (compensa desbalanceo) |
| `BATCH_SIZE` | 16 | Tamaño del batch |
| `NUM_EPOCHS` | 50 | Épocas de entrenamiento |
| `LEARNING_RATE` | 1e-4 | Tasa de aprendizaje (AdamW) |
| `WEIGHT_DECAY` | 1e-4 | Regularización L2 del optimizer |
| `CONF_THRESHOLD` | 0.5 | Umbral de confianza para NMS |
| `NMS_IOU_THRESHOLD` | 0.4 | IoU threshold para NMS |
| `CHECKPOINT_DIR` | `"./checkpoints"` | Directorio de checkpoints |
| `CHECKPOINT_EVERY` | 5 | Guardar checkpoint cada N épocas |

---

### 4.2 `model/encoder.py` — `DINOv3Encoder`

Carga el backbone DINOv3 ViT-B/16, lo congela completamente y añade una capa de proyección entrenable que reduce 768 → 256 canales.

#### Constructor

```python
DINOv3Encoder(
    repo_dir    = DINOV3_REPO_DIR,  # str: ruta local al repo de dinov3
    weights     = DINOV3_WEIGHTS,   # str: ruta al archivo .pth
    feature_dim = FEATURE_DIM,      # int: canales de salida (default: 256)
    grid_size   = GRID_SIZE,        # int: H'=W' del feature map (default: 16)
)
```

#### Atributos internos

| Atributo | Tipo | Descripción |
|---|---|---|
| `self.backbone` | `DinoVisionTransformer` | Congelado, siempre en `eval()` |
| `self.proj` | `nn.Sequential` | Conv2d 1×1 + BN + ReLU — **entrenable** |
| `self.grid_size` | int | 16 |
| `self.encoder_dim` | int | 768 |
| `self.feature_dim` | int | 256 |

#### `forward(x) → Tensor`

```
Entrada:  x         →  [B, 3, H, W]        imagen normalizada
Salida:   features  →  [B, 256, 16, 16]    feature map proyectado

Pasos:
  1. backbone.forward_features(x)
     → dict["x_norm_patchtokens"]: [B, 256, 768]
        (256 patches = 16×16, 768 = embedding dim ViT-B)
  2. permute(0,2,1)  →  [B, 768, 256]
  3. reshape         →  [B, 768, 16, 16]
  4. proj            →  [B, 256, 16, 16]
```

> **Nota:** `forward_features` devuelve el CLS token + patch tokens. Solo usamos `"x_norm_patchtokens"` (los 256 patches tras LayerNorm), que contienen información espacial. El CLS token (información global) se descarta.

#### `train(mode) → self`

Sobrescribe `nn.Module.train()` para mantener `self.backbone` **siempre en `eval()`**. Crítico para que BatchNorm del backbone no actualice sus estadísticas de running mean/var durante el entrenamiento.

---

### 4.3 `model/decoder.py`

#### `AnchorFreeDecoder` — Constructor

```python
AnchorFreeDecoder(
    feature_dim = FEATURE_DIM,   # int: canales de entrada (default: 256)
    num_outputs = NUM_OUTPUTS,   # int: canales de salida = 5 (default: 5)
    hidden_dim  = FEATURE_DIM,   # int: canales intermedios en conv3x3 (default: 256)
)
```

| Atributo | Arquitectura |
|---|---|
| `self.conv3x3` | `Conv2d(256→256, k=3, pad=1)` + BN + ReLU |
| `self.conv1x1` | `Conv2d(256→5, k=1)` sin activación |

El `padding=1` en la Conv 3×3 preserva H' y W' sin cambio.

#### `forward(features) → Tensor`

```
Entrada:  features  →  [B, 256, H', W']
Salida:   preds     →  [B, 5, H', W']   SIN activar (raw logits)

  Canal 0: x_raw    offset x del centro en la celda
  Canal 1: y_raw    offset y del centro en la celda
  Canal 2: w_raw    ancho relativo a la imagen
  Canal 3: h_raw    alto relativo a la imagen
  Canal 4: conf_raw logit de confianza (sin sigmoid)

Flujo: features → conv3x3 → conv1x1 → preds
```

#### `decode_predictions(raw_preds, grid_size) → Tensor`

Convierte predicciones brutas a coordenadas absolutas. **Solo para inferencia**, no durante entrenamiento.

```python
decode_predictions(
    raw_preds: Tensor,   # [B, 5, H', W'] sin activar
    grid_size: int,      # número de celdas (H' == W')
) -> Tensor              # [B, H', W', 5] en coordenadas absolutas [0,1]
```

**Fórmulas:**
```
preds = sigmoid(raw_preds)

x_abs[b,row,col] = (preds[b,0,row,col] + col) / grid_size
y_abs[b,row,col] = (preds[b,1,row,col] + row) / grid_size
w_abs[b,row,col] =  preds[b,2,row,col]
h_abs[b,row,col] =  preds[b,3,row,col]
conf [b,row,col] =  preds[b,4,row,col]
```

El `+ col` y `+ row` convierte el offset relativo a la celda en coordenada absoluta de imagen.

---

### 4.4 `model/detector.py` — `CarDetector`

Modelo completo que combina encoder y decoder.

#### Constructor

```python
CarDetector(
    repo_dir    = DINOV3_REPO_DIR,
    weights     = DINOV3_WEIGHTS,
    feature_dim = FEATURE_DIM,    # default: 256
    grid_size   = GRID_SIZE,      # default: 16
)
# Crea internamente: self.encoder y self.decoder
```

#### `forward(x) → Tensor`

```
Entrada:  x         →  [B, 3, 256, 256]  imágenes normalizadas
Salida:   raw_preds →  [B, 5, 16, 16]   predicciones brutas SIN activar

Usado durante entrenamiento. La loss recibe estas predicciones directamente.
  features  = encoder(x)          # [B, 256, 16, 16]
  raw_preds = decoder(features)   # [B, 5,   16, 16]
```

#### `predict(x, conf_threshold, nms_iou_threshold) → list[list[dict]]`

```
Decorado con @torch.no_grad()

Entrada:
  x                 → [B, 3, H, W]
  conf_threshold    → float (default: 0.5)
  nms_iou_threshold → float (default: 0.4)

Salida:
  list[list[dict]]
  Una lista por imagen. Cada elemento es la lista de detecciones:
  [{"x": 0.51, "y": 0.34, "w": 0.20, "h": 0.15, "conf": 0.87}, ...]
  Todas las coordenadas en [0,1] relativas a la imagen.

Pasos:
  1. forward(x)              → raw_preds [B, 5, 16, 16]
  2. decode_predictions()    → decoded   [B, 16, 16, 5]
  3. Por imagen:
     a. Filtrar celdas con conf >= conf_threshold
     b. Convertir a [x1, y1, x2, y2]
     c. Aplicar NMS
     d. Devolver lista de dicts
```

#### `trainable_parameters() → list[Parameter]`

Devuelve solo los parámetros con `requires_grad=True`. Se pasa al optimizer.

#### `count_parameters() → dict`

```python
{"total": int, "trainable": int, "frozen": int}
# Útil para verificar que el backbone está correctamente congelado.
```

#### `_nms(boxes, scores, iou_threshold) → Tensor` (función privada)

NMS implementado desde cero, sin depender de torchvision.

```python
_nms(
    boxes:         Tensor,   # [N, 4] en formato [x1, y1, x2, y2]
    scores:        Tensor,   # [N] confianza de cada caja
    iou_threshold: float,
) -> Tensor                  # índices de las cajas a conservar

# Algoritmo greedy:
# 1. Ordenar por confianza descendente
# 2. Tomar la de mayor conf → incluir en keep
# 3. Calcular IoU con todas las restantes
# 4. Eliminar las que tengan IoU > threshold
# 5. Repetir
```

---

### 4.5 `loss/losses.py` — `DetectionLoss`

#### Constructor

```python
DetectionLoss(
    lambda_box = LAMBDA_BOX,   # float: peso de Lbox (default: 5.0)
    pos_weight = POS_WEIGHT,   # float: peso clase positiva en BCE (default: 10.0)
)
# pos_weight se registra como buffer: se mueve al device automáticamente
```

#### `forward(raw_preds, targets) → dict`

```
Entrada:
  raw_preds → [B, 5, H', W']   predicciones brutas del decoder (sin activar)
  targets   → [B, 5, H', W']   ground truth

  Canales de targets:
    [0] x_offset  → offset x del centro relativo a la celda [0,1]
    [1] y_offset  → offset y del centro relativo a la celda [0,1]
    [2] w         → ancho relativo a la imagen [0,1]
    [3] h         → alto relativo a la imagen [0,1]
    [4] obj_mask  → 1.0 si hay objeto, 0.0 si no

Salida: dict
  {
    "loss_box":   Lbox    (escalar, L2 solo celdas positivas)
    "loss_class": Lclass  (escalar, BCE todas las celdas)
    "loss_total": lambda_box * Lbox + Lclass
  }
```

#### `_lbox(pred_box, gt_box, obj_mask) → Tensor` (privado)

```
MSE sobre (x,y,w,h) solo en celdas donde obj_mask == 1.

Proceso:
  1. sigmoid(pred_box) → lleva a [0,1] para comparar con gt
  2. mse_loss(reduction="none") → [B, 4, H', W']
  3. Multiplicar por máscara expandida a [B, 4, H', W']
  4. Dividir por (num_positivos × 4)

Retorna: escalar float
```

#### `_lclass(pred_conf, obj_mask) → Tensor` (privado)

```
BCE en TODAS las celdas (positivas y negativas).

Usa binary_cross_entropy_with_logits con pos_weight=10.
Esto hace que un falso negativo (no detectar un auto) pese
10× más que un falso positivo. Compensa el desbalanceo ~1:255
entre celdas positivas y negativas en imágenes típicas.

Retorna: escalar float
```

---

### 4.6 `data/dataset.py`

#### `make_train_transform(image_size) → Compose`

```
ToImage → Resize(256×256) → RandomHorizontalFlip(p=0.5)
→ ColorJitter(b=0.3, c=0.3, s=0.3, h=0.05)
→ ToDtype(float32) → Normalize(ImageNet stats)
```

#### `make_val_transform(image_size) → Compose`

Sin augmentación: `ToImage → Resize → ToDtype → Normalize`

#### `CarDetectionDataset(Dataset)`

```python
CarDetectionDataset(
    images_dir: str | Path,   # directorio con imágenes .jpg/.png
    labels_dir: str | Path,   # directorio con archivos .txt YOLO
    transform  = None,
    grid_size  = GRID_SIZE,   # default: 16
)
```

**Formato YOLO esperado** (un `.txt` por imagen, mismo nombre):
```
# class_id  x_center  y_center  width  height   (todo en [0,1])
0 0.512 0.348 0.234 0.187
0 0.821 0.612 0.156 0.203
```

**`__getitem__(idx) → (Tensor, Tensor)`**
```
Retorna: (image [3,256,256], target [5,16,16])
  1. Cargar PIL Image → aplicar transform
  2. Leer .txt → lista de boxes [x,y,w,h]
  3. _build_target(boxes) → tensor [5,G,G]
```

**`_build_target(boxes) → Tensor [5, G, G]`** (privado)
```
Para cada bbox (x, y, w, h):
  col = int(x * G)            # columna de la celda responsable
  row = int(y * G)            # fila de la celda responsable

  target[0, row, col] = x*G - col   # offset x en [0,1]
  target[1, row, col] = y*G - row   # offset y en [0,1]
  target[2, row, col] = w
  target[3, row, col] = h
  target[4, row, col] = 1.0         # marca celda como positiva

Nota: si dos objetos caen en la misma celda, se toma el primero.
```

#### `build_dataloaders(...) → (DataLoader, DataLoader)`

```python
build_dataloaders(
    train_images, train_labels,   # str: directorios train
    val_images,   val_labels,     # str: directorios val
    batch_size  = BATCH_SIZE,
    num_workers = NUM_WORKERS,
    image_size  = IMAGE_SIZE,
    grid_size   = GRID_SIZE,
) -> (train_loader, val_loader)
```

---

### 4.7 `data/prepare_dataset.py`

#### `prepare_dataset(source_dir, output_dir, car_class_ids, image_size)`

```python
prepare_dataset(
    source_dir:    str,         # dataset original
    output_dir:    str,         # destino
    car_class_ids: list[int],   # IDs a tratar como "auto"
    image_size:    int = 256,
)
```

Detecta automáticamente dos estructuras:
```
Roboflow:     source/train/images  +  source/train/labels
Ultralytics:  source/images/train  +  source/labels/train
```

Por cada imagen: filtra clases, reasigna IDs a 0, redimensiona a cuadrada, descarta imágenes sin autos.

**IDs por dataset:**
| Dataset | Comando |
|---|---|
| Roboflow Car Detection | `--car-ids 0` |
| Kaggle Vehicle Dataset | `--car-ids 0 5` (car + van) |
| COCO convertido | `--car-ids 2` |

---

### 4.8 `train.py`

#### `train_one_epoch(model, loader, criterion, optimizer, device, epoch) → dict`

```
Retorna: {"loss_box": float, "loss_class": float, "loss_total": float}
         Promedios sobre todos los batches.

Por batch:
  1. zero_grad()
  2. raw_preds = model(images)
  3. losses = criterion(raw_preds, targets)
  4. losses["loss_total"].backward()
  5. clip_grad_norm_(max_norm=1.0)   ← previene explosión de gradientes
  6. optimizer.step()
```

#### `validate(model, loader, criterion, device) → dict`

Igual que `train_one_epoch` pero decorado con `@torch.no_grad()` y sin backward ni optimizer.

#### `save_checkpoint(model, optimizer, scheduler, epoch, val_loss, path)`

Guarda: `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `epoch`, `val_loss`.

#### `load_checkpoint(model, optimizer, scheduler, path, device) → int`

Carga el checkpoint. Retorna `epoch + 1` (próxima época a entrenar).

#### `main()`

```
1. Detectar device
2. Instanciar CarDetector + DetectionLoss
3. Optimizer: AdamW(model.trainable_parameters(), lr=1e-4)
4. Scheduler: CosineAnnealingLR(T_max=NUM_EPOCHS, eta_min=1e-6)
5. build_dataloaders()
6. Reanudar desde checkpoints/last.pth si existe

Loop por época:
  train_one_epoch() → validate() → scheduler.step()
  Guardar last.pth siempre
  Guardar best.pth si val_loss mejora
  Guardar epoch_XXX.pth cada CHECKPOINT_EVERY épocas
```

---

### 4.9 `evaluate.py`

#### `compute_iou(box_a, box_b) → float`

```python
compute_iou(
    box_a: list[float],   # [x_center, y_center, w, h] en [0,1]
    box_b: list[float],
) -> float                # IoU en [0,1]
# Convierte internamente a [x1,y1,x2,y2] para calcular intersección/unión
```

#### `extract_gt_boxes(target, grid_size) → list[list[float]]`

```python
extract_gt_boxes(
    target:    Tensor,   # [5, G, G] ground truth
    grid_size: int,
) -> list               # [[x_abs, y_abs, w, h], ...]
# Invierte _build_target(): reconstruye coords absolutas desde offsets de celda
```

#### `compute_map(all_preds, all_gts, iou_threshold) → dict`

```python
compute_map(
    all_preds:     list[list[dict]],
    all_gts:       list[list[list[float]]],
    iou_threshold: float = 0.5,
) -> {"mAP": float, "precision": float, "recall": float, "f1": float}

# Pascal VOC style: interpolación en 11 puntos de la curva Precision-Recall
```

---

### 4.10 `infer.py`

#### `load_model(checkpoint_path, device, demo) → CarDetector`

```python
load_model(
    checkpoint_path: str | None,
    device:          torch.device,
    demo:            bool = False,   # pesos aleatorios para testear el pipeline
) -> CarDetector   # en eval mode
```

#### `infer_image(...) → (PIL.Image, list[dict], float)`

```
Retorna: (imagen_original, detecciones, tiempo_en_ms)
```

#### `draw_detections(image, detections, conf_threshold) → PIL.Image`

```python
draw_detections(
    image:          PIL.Image,
    detections:     list[dict],   # [{"x","y","w","h","conf"}, ...]
    conf_threshold: float,
) -> PIL.Image   # con bboxes verdes, etiquetas y contador dibujados
```

#### `infer_single(model, image, ...) → (PIL.Image, list[dict])`

API simplificada para notebooks:

```python
from infer import load_model, infer_single
import torch

model = load_model("checkpoints/best.pth", torch.device("mps"))
result_img, detections = infer_single(model, "foto.jpg")
result_img.show()
print(detections)
# [{"x": 0.51, "y": 0.34, "w": 0.20, "h": 0.15, "conf": 0.87}]
```

---

## 5. Flujo de datos tensor a tensor

```
PIL Image (cualquier tamaño)
    ↓ transform: Resize(256) + Normalize(ImageNet)
[3, 256, 256]  float32
    ↓ unsqueeze(0)
[1, 3, 256, 256]
    ↓ DINOv3.forward_features()
    → "x_norm_patchtokens": [1, 256, 768]
    ↓ permute(0,2,1) + reshape
[1, 768, 16, 16]
    ↓ proj: Conv1×1 + BN + ReLU
[1, 256, 16, 16]
    ↓ conv3x3: Conv3×3 + BN + ReLU
[1, 256, 16, 16]
    ↓ conv1x1: Conv1×1
[1, 5, 16, 16]   ← raw_preds
                    ENTRENAMIENTO: va directo a DetectionLoss
                    INFERENCIA: continúa abajo ↓
    ↓ decode_predictions()
[1, 16, 16, 5]   ← (x_abs, y_abs, w_abs, h_abs, conf) en [0,1]
    ↓ filtrar conf >= threshold
    ↓ NMS
list[dict]       ← detecciones finales
```

---

## 6. Sistema de coordenadas

Todas las coordenadas están **normalizadas a [0, 1]** relativas a la imagen.

```
(0,0) ─────────────────── (1,0)
  │                          │
  │    centro (x, y)         │
  │    ancho w, alto h       │
  │                          │
(0,1) ─────────────────── (1,1)

x1 = x - w/2    x2 = x + w/2
y1 = y - h/2    y2 = y + h/2
```

**Offset dentro de celda** (grid de G×G):
```
col = int(x * G)          # columna de la celda responsable
x_offset = x * G - col   # posición dentro de esa celda, en [0,1]

# Para decodificar de vuelta:
x_abs = (sigmoid(x_raw) + col) / G
```

---

## 7. Funciones de Loss explicadas

### Lbox — L2 sobre bounding boxes

```
Lbox = (1 / (Npos × 4)) × Σ_{celdas positivas} Σ_{c ∈ {x,y,w,h}} (σ(pred_c) - gt_c)²

Npos = número de celdas con obj_mask == 1 en el batch
σ    = función sigmoid
```

Solo penaliza donde hay un objeto real. Si Npos = 0, Lbox = 0.

### Lclass — BCE sobre confianza

```
Lclass = BCE_con_logits(pred_conf, obj_mask, pos_weight=10.0)

Aplicado en TODAS las celdas (256 por imagen × batch_size).
```

`pos_weight=10` → predecir "no hay auto" cuando sí hay uno se penaliza 10× más que el caso contrario. Compensa el desbalanceo ~1:255 entre celdas positivas y negativas.

### Ltotal

```
Ltotal = λ × Lbox + Lclass    con λ = 5.0
```

---

## 8. Uso rápido

```bash
# Preparar dataset
python data/prepare_dataset.py \
    --source ./Car-Detection-using-yolo-1 \
    --output ./dataset \
    --car-ids 0

# Entrenar (50 épocas, guarda checkpoints automáticamente)
python train.py

# Evaluar mAP@0.5
python evaluate.py \
    --checkpoint checkpoints/best.pth \
    --images dataset/images/val \
    --labels dataset/labels/val

# Inferencia — imagen individual
python infer.py --source foto.jpg --checkpoint checkpoints/best.pth

# Inferencia — directorio completo
python infer.py \
    --source dataset/images/val \
    --checkpoint checkpoints/best.pth \
    --output-dir resultados/

# Inferencia — video con detecciones
python infer.py \
    --source video.mp4 \
    --checkpoint checkpoints/best.pth \
    --save-video

# Test del pipeline sin pesos entrenados (pesos aleatorios)
python infer.py --source foto.jpg --demo
```