"""
infer.py — Script de inferencia para el detector de autos.

python infer.py \
    --source dataset/images/train/vid_4_600.jpg \
    --checkpoint checkpoints/best.pth \
    --conf 0.95

Soporta:
  - Una imagen individual
  - Un directorio de imágenes
  - Video (frame a frame)

Uso:
    # Imagen individual
    python infer.py --source imagen.jpg --checkpoint checkpoints/best.pth

    # Directorio de imágenes
    python infer.py --source ./dataset/images/val --checkpoint checkpoints/best.pth

    # Video
    python infer.py --source video.mp4 --checkpoint checkpoints/best.pth --save-video

    # Sin checkpoint (modo demo con pesos random para verificar pipeline)
    python infer.py --source imagen.jpg --demo

Opciones adicionales:
    --conf         Umbral de confianza (default: 0.5)
    --nms-iou      IoU para NMS (default: 0.4)
    --output-dir   Directorio de salida (default: ./outputs)
    --no-display   No mostrar ventana (útil en servidor sin GUI)
    --save-video   Guardar video con bboxes dibujadas
"""

import argparse
import time
from pathlib import Path

import torch
import torchvision.transforms.v2 as v2
from PIL import Image, ImageDraw, ImageFont
import numpy as np

from model.detector import CarDetector
from config import (
    CONF_THRESHOLD,
    NMS_IOU_THRESHOLD,
    IMAGE_SIZE,
    DINOV3_REPO_DIR,
    DINOV3_WEIGHTS,
)


# ── Colores y estilo ──────────────────────────────────────────────────────────

BBOX_COLOR  = (0, 200, 80)     # Verde para autos detectados
TEXT_COLOR  = (255, 255, 255)  # Blanco para el texto
BG_COLOR    = (0, 200, 80)     # Fondo de la etiqueta
LINE_WIDTH  = 3


# ── Transform de inferencia ───────────────────────────────────────────────────

def make_infer_transform(image_size: int = IMAGE_SIZE) -> v2.Compose:
    return v2.Compose([
        v2.ToImage(),
        v2.Resize((image_size, image_size), antialias=True),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])


# ── Carga del modelo ──────────────────────────────────────────────────────────

def load_model(
    checkpoint_path: str | None,
    device: torch.device,
    demo: bool = False,
) -> CarDetector:
    """
    Carga el modelo desde un checkpoint o en modo demo (pesos random).

    Args:
        checkpoint_path: Ruta al archivo .pth del checkpoint.
        device: Dispositivo torch.
        demo: Si True, no carga pesos (útil para testear el pipeline).

    Returns:
        CarDetector en modo eval.
    """
    model = CarDetector(
        repo_dir=DINOV3_REPO_DIR,
        weights=DINOV3_WEIGHTS,
    ).to(device)

    if not demo and checkpoint_path is not None:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        # Soportar checkpoint con o sin wrapper
        state_dict = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state_dict)
        print(f"[Inferencia] Pesos cargados desde: {checkpoint_path}")
    elif demo:
        print("[Inferencia] Modo DEMO — pesos aleatorios (solo para testear pipeline)")
    else:
        raise ValueError("Debes proveer --checkpoint o usar --demo")

    model.eval()
    return model


# ── Dibujado de bboxes ────────────────────────────────────────────────────────

def draw_detections(
    image: Image.Image,
    detections: list[dict],
    conf_threshold: float,
) -> Image.Image:
    """
    Dibuja las bounding boxes detectadas sobre la imagen original.

    Args:
        image: Imagen PIL original (cualquier tamaño).
        detections: Lista de dicts {"x", "y", "w", "h", "conf"} en [0, 1].
        conf_threshold: Solo dibuja detecciones con conf >= threshold.

    Returns:
        Imagen PIL con las bboxes dibujadas.
    """
    img_draw = image.copy()
    draw     = ImageDraw.Draw(img_draw)
    W, H     = image.size

    # Intentar cargar fuente; si falla usar la por defecto
    try:
        font      = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
        font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except (IOError, OSError):
        font       = ImageFont.load_default()
        font_small = font

    filtered = [d for d in detections if d["conf"] >= conf_threshold]

    for det in filtered:
        # Convertir de [x_center, y_center, w, h] relativo a píxeles absolutos
        xc = det["x"] * W
        yc = det["y"] * H
        bw = det["w"] * W
        bh = det["h"] * H

        x1 = int(xc - bw / 2)
        y1 = int(yc - bh / 2)
        x2 = int(xc + bw / 2)
        y2 = int(yc + bh / 2)

        # Clamp a los bordes de la imagen
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W, x2), min(H, y2)

        # Dibujar bounding box
        for t in range(LINE_WIDTH):
            draw.rectangle([x1 - t, y1 - t, x2 + t, y2 + t], outline=BBOX_COLOR)

        # Etiqueta de confianza
        label = f"auto {det['conf']:.2f}"
        bbox_text = font.getbbox(label)
        text_w = bbox_text[2] - bbox_text[0]
        text_h = bbox_text[3] - bbox_text[1]
        pad = 3

        label_x1 = x1
        label_y1 = max(0, y1 - text_h - 2 * pad)
        label_x2 = x1 + text_w + 2 * pad
        label_y2 = y1

        draw.rectangle([label_x1, label_y1, label_x2, label_y2], fill=BG_COLOR)
        draw.text(
            (label_x1 + pad, label_y1 + pad),
            label,
            fill=TEXT_COLOR,
            font=font,
        )

    # Contador de detecciones
    counter_text = f"{len(filtered)} auto(s) detectado(s)"
    draw.rectangle([0, 0, 220, 28], fill=(0, 0, 0, 180))
    draw.text((8, 6), counter_text, fill=(255, 255, 0), font=font_small)

    return img_draw


# ── Inferencia sobre una sola imagen ──────────────────────────────────────────

@torch.no_grad()
def infer_image(
    model: CarDetector,
    image_path: str | Path,
    transform,
    device: torch.device,
    conf_threshold: float,
    nms_iou_threshold: float,
) -> tuple[Image.Image, list[dict], float]:
    """
    Corre inferencia sobre una imagen.

    Args:
        model: CarDetector en eval mode.
        image_path: Ruta a la imagen.
        transform: Transform de torchvision.
        device: Dispositivo.
        conf_threshold: Umbral de confianza.
        nms_iou_threshold: Umbral de IoU para NMS.

    Returns:
        (imagen_original, lista_detecciones, tiempo_ms)
    """
    image_path = Path(image_path)
    image_pil  = Image.open(image_path).convert("RGB")

    # Preprocesar
    tensor = transform(image_pil).unsqueeze(0).to(device)  # [1, 3, H, W]

    # Inferencia
    t0 = time.perf_counter()
    detections = model.predict(tensor, conf_threshold, nms_iou_threshold)[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000

    return image_pil, detections, elapsed_ms


# ── Procesamiento por lotes ────────────────────────────────────────────────────

def process_directory(
    model: CarDetector,
    source_dir: Path,
    output_dir: Path,
    transform,
    device: torch.device,
    conf_threshold: float,
    nms_iou_threshold: float,
    display: bool = False,
) -> None:
    """
    Procesa todas las imágenes de un directorio.
    """
    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    image_paths = sorted(
        p for p in source_dir.iterdir()
        if p.suffix.lower() in EXTENSIONS
    )

    if not image_paths:
        print(f"[!] No se encontraron imágenes en {source_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    total_dets = 0
    total_ms   = 0.0

    print(f"\n[Inferencia] Procesando {len(image_paths)} imágenes...")
    print(f"{'Imagen':<40} {'Detecciones':>12} {'Tiempo (ms)':>12}")
    print("-" * 66)

    for img_path in image_paths:
        image_pil, detections, elapsed_ms = infer_image(
            model, img_path, transform, device, conf_threshold, nms_iou_threshold
        )

        result_img = draw_detections(image_pil, detections, conf_threshold)

        out_path = output_dir / img_path.name
        result_img.save(out_path)

        n_det = len(detections)
        total_dets += n_det
        total_ms   += elapsed_ms

        print(f"{img_path.name:<40} {n_det:>12} {elapsed_ms:>11.1f}ms")

        if display:
            result_img.show()

    print("-" * 66)
    avg_ms = total_ms / len(image_paths)
    print(f"\n[Resumen]")
    print(f"  Imágenes procesadas: {len(image_paths)}")
    print(f"  Total detecciones:   {total_dets}")
    print(f"  Tiempo promedio:     {avg_ms:.1f} ms/imagen  ({1000/avg_ms:.1f} FPS)")
    print(f"  Resultados en:       {output_dir}")


# ── Procesamiento de video ────────────────────────────────────────────────────

def process_video(
    model: CarDetector,
    video_path: Path,
    output_dir: Path,
    transform,
    device: torch.device,
    conf_threshold: float,
    nms_iou_threshold: float,
    save_video: bool = True,
    display: bool = False,
) -> None:
    """
    Procesa un video frame a frame con inferencia.
    Requiere OpenCV: pip install opencv-python
    """
    try:
        import cv2
    except ImportError:
        print("[!] OpenCV no instalado. Instala con: pip install opencv-python")
        return

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[!] No se pudo abrir el video: {video_path}")
        return

    fps    = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"[Video] {video_path.name} — {width}×{height} @ {fps:.1f}fps — {total} frames")

    writer = None
    if save_video:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"detected_{video_path.name}"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

    frame_idx  = 0
    total_dets = 0
    t_start    = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # BGR → RGB → PIL
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_pil = Image.fromarray(frame_rgb)

        tensor = transform(image_pil).unsqueeze(0).to(device)
        detections = model.predict(tensor, conf_threshold, nms_iou_threshold)[0]

        result_pil = draw_detections(image_pil, detections, conf_threshold)

        # PIL → BGR para OpenCV
        result_bgr = cv2.cvtColor(np.array(result_pil), cv2.COLOR_RGB2BGR)

        if writer:
            writer.write(result_bgr)

        if display:
            cv2.imshow("Car Detector", result_bgr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        total_dets += len(detections)
        frame_idx  += 1

        if frame_idx % 30 == 0:
            elapsed = time.perf_counter() - t_start
            proc_fps = frame_idx / elapsed
            print(f"  Frame {frame_idx}/{total}  —  {proc_fps:.1f} FPS  —  {total_dets} dets acumuladas")

    cap.release()
    if writer:
        writer.release()
    if display:
        cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t_start
    print(f"\n[Video] Completado: {frame_idx} frames en {elapsed:.1f}s ({frame_idx/elapsed:.1f} FPS)")
    if save_video:
        print(f"  Video guardado en: {out_path}")


# ── Inferencia rápida (API pública) ──────────────────────────────────────────

@torch.no_grad()
def infer_single(
    model: CarDetector,
    image: Image.Image | str | Path,
    conf_threshold: float = CONF_THRESHOLD,
    nms_iou_threshold: float = NMS_IOU_THRESHOLD,
    device: torch.device | None = None,
) -> tuple[Image.Image, list[dict]]:
    """
    API simplificada para usar en notebooks o scripts externos.

    Ejemplo de uso:
        from infer import load_model, infer_single
        model  = load_model("checkpoints/best.pth", torch.device("cuda"))
        result, dets = infer_single(model, "mi_imagen.jpg")
        result.show()

    Args:
        model: CarDetector cargado y en eval mode.
        image: Ruta a imagen o PIL.Image.
        conf_threshold: Umbral de confianza.
        nms_iou_threshold: Umbral de NMS.
        device: Si None, usa cuda si disponible.

    Returns:
        (imagen_con_bboxes: PIL.Image, detecciones: list[dict])
    """
    if device is None:
        device = next(model.parameters()).device

    if not isinstance(image, Image.Image):
        image = Image.open(image).convert("RGB")

    transform = make_infer_transform()
    tensor = transform(image).unsqueeze(0).to(device)

    detections = model.predict(tensor, conf_threshold, nms_iou_threshold)[0]
    result_img = draw_detections(image, detections, conf_threshold)

    return result_img, detections


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inferencia del detector de autos con DINOv3"
    )
    parser.add_argument(
        "--source", required=True,
        help="Imagen, directorio de imágenes o video (.mp4, .avi)"
    )
    parser.add_argument(
        "--checkpoint", default=None,
        help="Ruta al checkpoint .pth"
    )
    parser.add_argument(
        "--demo", action="store_true",
        help="Modo demo (pesos aleatorios, sin checkpoint)"
    )
    parser.add_argument(
        "--conf", type=float, default=CONF_THRESHOLD,
        help=f"Umbral de confianza (default: {CONF_THRESHOLD})"
    )
    parser.add_argument(
        "--nms-iou", type=float, default=NMS_IOU_THRESHOLD,
        help=f"IoU para NMS (default: {NMS_IOU_THRESHOLD})"
    )
    parser.add_argument(
        "--output-dir", default="./outputs",
        help="Directorio de salida para las imágenes resultantes"
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="No mostrar ventana de visualización"
    )
    parser.add_argument(
        "--save-video", action="store_true",
        help="Guardar video de salida con detecciones (solo para input de video)"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Setup] Dispositivo: {device}")
    if device.type == "cuda":
        print(f"        GPU: {torch.cuda.get_device_name(0)}")

    model = load_model(args.checkpoint, device, demo=args.demo)

    transform  = make_infer_transform()
    source     = Path(args.source)
    output_dir = Path(args.output_dir)
    display    = not args.no_display

    # ── Determinar tipo de fuente ─────────────────────────────────────────────
    VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

    if source.is_file() and source.suffix.lower() in VIDEO_EXTS:
        # Video
        process_video(
            model, source, output_dir, transform, device,
            conf_threshold=args.conf,
            nms_iou_threshold=args.nms_iou,
            save_video=args.save_video,
            display=display,
        )

    elif source.is_dir():
        # Directorio de imágenes
        process_directory(
            model, source, output_dir, transform, device,
            conf_threshold=args.conf,
            nms_iou_threshold=args.nms_iou,
            display=display,
        )

    elif source.is_file():
        # Imagen individual
        image_pil, detections, elapsed_ms = infer_image(
            model, source, transform, device,
            conf_threshold=args.conf,
            nms_iou_threshold=args.nms_iou,
        )

        result_img = draw_detections(image_pil, detections, args.conf)

        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"detected_{source.name}"
        result_img.save(out_path)

        print(f"\n[Resultado] {source.name}")
        print(f"  Autos detectados: {len(detections)}")
        print(f"  Tiempo inferencia: {elapsed_ms:.1f} ms")
        for i, det in enumerate(detections):
            print(
                f"    [{i+1}] x={det['x']:.3f}  y={det['y']:.3f}  "
                f"w={det['w']:.3f}  h={det['h']:.3f}  conf={det['conf']:.3f}"
            )
        print(f"  Guardado en: {out_path}")

        if display:
            result_img.show()

    else:
        print(f"[!] Fuente no válida: {source}")
        print("    Debe ser una imagen, directorio o video existente.")


if __name__ == "__main__":
    main()
