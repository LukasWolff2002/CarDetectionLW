"""
evaluate.py — Métricas de evaluación: IoU y mAP@0.5.

Uso:
    python evaluate.py --checkpoint checkpoints/best.pth --images dataset/images/val --labels dataset/labels/val
"""

import argparse
from pathlib import Path

import torch
from torchvision.transforms import v2

from model.detector import CarDetector
from data.dataset import CarDetectionDataset, make_val_transform
from config import CONF_THRESHOLD, NMS_IOU_THRESHOLD, IMAGE_SIZE, GRID_SIZE


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    """
    Calcula el IoU entre dos cajas en formato [x_center, y_center, w, h].

    Args:
        box_a, box_b: [x, y, w, h] normalizados a [0, 1].

    Returns:
        iou: float en [0, 1].
    """
    ax1 = box_a[0] - box_a[2] / 2
    ay1 = box_a[1] - box_a[3] / 2
    ax2 = box_a[0] + box_a[2] / 2
    ay2 = box_a[1] + box_a[3] / 2

    bx1 = box_b[0] - box_b[2] / 2
    by1 = box_b[1] - box_b[3] / 2
    bx2 = box_b[0] + box_b[2] / 2
    by2 = box_b[1] + box_b[3] / 2

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def extract_gt_boxes(target: torch.Tensor, grid_size: int) -> list[list[float]]:
    """
    Extrae los bounding boxes ground truth desde el target [5, G, G].

    Returns:
        Lista de [x_abs, y_abs, w, h] en coordenadas absolutas [0, 1].
    """
    G = grid_size
    boxes = []
    obj_mask = target[4]  # [G, G]

    for row in range(G):
        for col in range(G):
            if obj_mask[row, col] == 1.0:
                x_off = target[0, row, col].item()
                y_off = target[1, row, col].item()
                w     = target[2, row, col].item()
                h     = target[3, row, col].item()

                x_abs = (x_off + col) / G
                y_abs = (y_off + row) / G
                boxes.append([x_abs, y_abs, w, h])

    return boxes


def compute_map(
    all_preds: list[list[dict]],
    all_gts:   list[list[list[float]]],
    iou_threshold: float = 0.5,
) -> dict[str, float]:
    """
    Calcula mAP@iou_threshold para la clase "auto".

    Args:
        all_preds: Lista de listas de predicciones por imagen.
                   Cada predicción: {"x", "y", "w", "h", "conf"}
        all_gts:   Lista de listas de GT boxes por imagen.
                   Cada GT: [x, y, w, h]
        iou_threshold: IoU mínimo para considerar un TP.

    Returns:
        Dict con "mAP", "precision", "recall", "f1".
    """
    # Recopilar todas las predicciones con imagen_idx
    detections = []
    for img_idx, preds in enumerate(all_preds):
        for pred in preds:
            detections.append((pred["conf"], img_idx, pred))

    # Ordenar por confianza descendente
    detections.sort(key=lambda d: d[0], reverse=True)

    total_gts = sum(len(gts) for gts in all_gts)
    if total_gts == 0:
        return {"mAP": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    # Máscara de GTs ya asignados
    gt_matched = [
        [False] * len(gts) for gts in all_gts
    ]

    tp_list = []
    fp_list = []

    for conf, img_idx, pred in detections:
        gts = all_gts[img_idx]
        pred_box = [pred["x"], pred["y"], pred["w"], pred["h"]]

        best_iou  = 0.0
        best_gt_i = -1

        for gt_i, gt_box in enumerate(gts):
            if gt_matched[img_idx][gt_i]:
                continue
            iou = compute_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou  = iou
                best_gt_i = gt_i

        if best_iou >= iou_threshold and best_gt_i >= 0:
            tp_list.append(1)
            fp_list.append(0)
            gt_matched[img_idx][best_gt_i] = True
        else:
            tp_list.append(0)
            fp_list.append(1)

    # Calcular curva Precision-Recall
    tp_cumsum = 0
    fp_cumsum = 0
    precisions = []
    recalls    = []

    for tp, fp in zip(tp_list, fp_list):
        tp_cumsum += tp
        fp_cumsum += fp
        precisions.append(tp_cumsum / (tp_cumsum + fp_cumsum))
        recalls.append(tp_cumsum / total_gts)

    # AP via interpolación (11 puntos)
    ap = 0.0
    for thresh in [i / 10 for i in range(11)]:
        ps = [p for p, r in zip(precisions, recalls) if r >= thresh]
        ap += max(ps) if ps else 0.0
    ap /= 11

    # Métricas finales
    final_precision = precisions[-1] if precisions else 0.0
    final_recall    = recalls[-1]    if recalls    else 0.0
    f1 = (
        2 * final_precision * final_recall / (final_precision + final_recall)
        if (final_precision + final_recall) > 0
        else 0.0
    )

    return {
        "mAP":       round(ap, 4),
        "precision": round(final_precision, 4),
        "recall":    round(final_recall, 4),
        "f1":        round(f1, 4),
    }


@torch.no_grad()
def evaluate(
    checkpoint_path: str,
    images_dir: str,
    labels_dir: str,
    conf_threshold: float = CONF_THRESHOLD,
    nms_iou_threshold: float = NMS_IOU_THRESHOLD,
    map_iou_threshold: float = 0.5,
    device: torch.device | None = None,
) -> dict[str, float]:
    """
    Evalúa el modelo en un conjunto de datos.

    Args:
        checkpoint_path: Ruta al checkpoint .pth.
        images_dir: Directorio de imágenes.
        labels_dir: Directorio de etiquetas YOLO.
        conf_threshold: Umbral de confianza para filtrar predicciones.
        nms_iou_threshold: IoU threshold para NMS.
        map_iou_threshold: IoU threshold para calcular TP/FP en mAP.
        device: Dispositivo torch.

    Returns:
        Dict con métricas: mAP, precision, recall, f1.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Cargar modelo ─────────────────────────────────────────────────────────
    model = CarDetector().to(device)
    ckpt  = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"[Evaluate] Modelo cargado desde {checkpoint_path}")

    # ── Dataset ───────────────────────────────────────────────────────────────
    dataset = CarDetectionDataset(
        images_dir=images_dir,
        labels_dir=labels_dir,
        transform=make_val_transform(IMAGE_SIZE),
        grid_size=GRID_SIZE,
    )
    loader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=False, num_workers=2)
    print(f"[Evaluate] {len(dataset)} imágenes a evaluar")

    all_preds = []
    all_gts   = []

    for images, targets in loader:
        images = images.to(device)

        # Predicciones con NMS
        batch_preds = model.predict(images, conf_threshold, nms_iou_threshold)
        all_preds.extend(batch_preds)

        # Ground truths
        for target in targets:
            gt_boxes = extract_gt_boxes(target, GRID_SIZE)
            all_gts.append(gt_boxes)

    metrics = compute_map(all_preds, all_gts, iou_threshold=map_iou_threshold)

    print("\n[Resultados]")
    print(f"  mAP@{map_iou_threshold:.1f}: {metrics['mAP']:.4f}")
    print(f"  Precision:    {metrics['precision']:.4f}")
    print(f"  Recall:       {metrics['recall']:.4f}")
    print(f"  F1:           {metrics['f1']:.4f}")

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evalúa el detector de autos")
    parser.add_argument("--checkpoint", required=True, help="Ruta al checkpoint .pth")
    parser.add_argument("--images",     required=True, help="Directorio de imágenes")
    parser.add_argument("--labels",     required=True, help="Directorio de etiquetas YOLO")
    parser.add_argument("--conf",       type=float, default=CONF_THRESHOLD)
    parser.add_argument("--nms-iou",    type=float, default=NMS_IOU_THRESHOLD)
    parser.add_argument("--map-iou",    type=float, default=0.5)
    args = parser.parse_args()

    evaluate(
        checkpoint_path=args.checkpoint,
        images_dir=args.images,
        labels_dir=args.labels,
        conf_threshold=args.conf,
        nms_iou_threshold=args.nms_iou,
        map_iou_threshold=args.map_iou,
    )
