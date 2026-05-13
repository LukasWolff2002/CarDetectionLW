"""
data/prepare_dataset.py — Prepara el dataset de autos para el detector.

python data/prepare_dataset.py \
    --source ./car_detection_dataset \
    --output ./dataset

Formato de entrada:
    car_detection_dataset/
        images/                  <- todas las imágenes juntas (NO separadas en splits)
            vid_4_1000.jpg
            vid_4_10000.jpg
            ...
        train_bboxes.csv         <- bboxes de entrenamiento
        val_bboxes.csv           <- bboxes de validación

    Formato del CSV:
        image,xmin,ymin,xmax,ymax
        vid_4_1000.jpg,281.25,187.03,327.72,223.22

    Dimensión original de las imágenes: 676×380 (ancho × alto)

Formato de salida:
    dataset/
        images/
            train/   <- imágenes cuadradas de 256×256
            val/
        labels/
            train/   <- archivos YOLO .txt con coordenadas normalizadas
            val/

Conversión de bbox:
    El CSV tiene coordenadas absolutas [xmin,ymin,xmax,ymax] en píxeles.
    El formato YOLO necesita [x_center, y_center, width, height] normalizados a [0,1].

    x_center = (xmin + xmax) / 2 / img_width
    y_center = (ymin + ymax) / 2 / img_height
    width    = (xmax - xmin) / img_width
    height   = (ymax - ymin) / img_height

    Como las imágenes se redimensionan a cuadradas (256×256), las coordenadas
    normalizadas se distorsionan proporcionalmente. Para compensar esto,
    primero normalizamos con las dimensiones ORIGINALES (676×380), no con 256×256.
    Las coords normalizadas son invariantes al resize cuando se normaliza correctamente.

Uso:
    python data/prepare_dataset.py \\
        --source ./car_detection_dataset \\
        --output ./dataset

    # Con dimensiones originales distintas (opcional, default: 676x380)
    python data/prepare_dataset.py \\
        --source ./car_detection_dataset \\
        --output ./dataset \\
        --orig-width 676 --orig-height 380 --image-size 256
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from PIL import Image


# Dimensiones originales de las imágenes
ORIGINAL_WIDTH  = 676
ORIGINAL_HEIGHT = 380
OUTPUT_SIZE     = 256   # lado de la imagen cuadrada de salida


def xyxy_to_yolo(
    xmin: float, ymin: float, xmax: float, ymax: float,
    img_width: int, img_height: int,
) -> tuple[float, float, float, float]:
    """
    Convierte coordenadas absolutas [xmin,ymin,xmax,ymax] a formato YOLO
    normalizado [x_center, y_center, width, height] en [0,1].

    Args:
        xmin, ymin, xmax, ymax: Coordenadas absolutas en píxeles.
        img_width, img_height:  Dimensiones originales de la imagen.

    Returns:
        (x_center, y_center, width, height) normalizados a [0,1].
    """
    # Clamp para evitar valores fuera de la imagen (ej: xmax=676 en img de 676px)
    xmin = max(0.0, min(float(xmin), img_width))
    ymin = max(0.0, min(float(ymin), img_height))
    xmax = max(0.0, min(float(xmax), img_width))
    ymax = max(0.0, min(float(ymax), img_height))

    x_center = (xmin + xmax) / 2.0 / img_width
    y_center = (ymin + ymax) / 2.0 / img_height
    width    = (xmax - xmin) / img_width
    height   = (ymax - ymin) / img_height

    return x_center, y_center, width, height


def load_csv_bboxes(
    csv_path: Path,
) -> dict[str, list[tuple[float, float, float, float]]]:
    """
    Lee un CSV de bboxes y agrupa las anotaciones por nombre de imagen.

    Args:
        csv_path: Ruta al archivo CSV (train_bboxes.csv o val_bboxes.csv).

    Returns:
        Dict {nombre_imagen: [(xmin, ymin, xmax, ymax), ...]}
        Puede haber múltiples bboxes por imagen.
    """
    bboxes = defaultdict(list)

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            image_name = row["image"].strip()
            xmin = float(row["xmin"])
            ymin = float(row["ymin"])
            xmax = float(row["xmax"])
            ymax = float(row["ymax"])
            bboxes[image_name].append((xmin, ymin, xmax, ymax))

    return dict(bboxes)


def process_split(
    split_name:   str,
    images_dir:   Path,
    bboxes:       dict[str, list[tuple]],
    dst_images:   Path,
    dst_labels:   Path,
    orig_width:   int,
    orig_height:  int,
    output_size:  int,
) -> tuple[int, int, int]:
    """
    Procesa un split (train o val) del dataset.

    Para cada imagen listada en el CSV:
      1. Verifica que el archivo de imagen exista.
      2. Convierte todas sus bboxes de xyxy absoluto → YOLO normalizado.
      3. Redimensiona la imagen a output_size × output_size (cuadrada).
      4. Guarda la imagen y el archivo .txt de etiquetas.

    Args:
        split_name:  "train" o "val" (solo para logging).
        images_dir:  Directorio con todas las imágenes originales.
        bboxes:      Dict {nombre_imagen: [(xmin,ymin,xmax,ymax), ...]}.
        dst_images:  Directorio de destino para las imágenes procesadas.
        dst_labels:  Directorio de destino para las etiquetas .txt.
        orig_width:  Ancho original de las imágenes en píxeles.
        orig_height: Alto original de las imágenes en píxeles.
        output_size: Lado de la imagen cuadrada de salida.

    Returns:
        (n_guardadas, n_no_encontradas, n_bboxes_totales)
    """
    dst_images.mkdir(parents=True, exist_ok=True)
    dst_labels.mkdir(parents=True, exist_ok=True)

    n_saved       = 0
    n_missing     = 0
    n_boxes_total = 0

    for image_name, boxes in bboxes.items():
        src_img_path = images_dir / image_name

        # Verificar que la imagen existe
        if not src_img_path.exists():
            print(f"  [!] No encontrada: {image_name}")
            n_missing += 1
            continue

        # Convertir todas las bboxes a formato YOLO normalizado
        yolo_lines = []
        for (xmin, ymin, xmax, ymax) in boxes:
            xc, yc, w, h = xyxy_to_yolo(
                xmin, ymin, xmax, ymax,
                orig_width, orig_height,
            )
            # class_id = 0 (única clase: "auto")
            yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

        # Cargar y redimensionar imagen a cuadrada
        try:
            img = Image.open(src_img_path).convert("RGB")
            img_square = img.resize((output_size, output_size), Image.LANCZOS)
        except Exception as e:
            print(f"  [!] Error procesando {image_name}: {e}")
            continue

        # Guardar imagen (.jpg) y etiqueta (.txt)
        stem = Path(image_name).stem
        dst_img_path   = dst_images / (stem + ".jpg")
        dst_label_path = dst_labels / (stem + ".txt")

        img_square.save(dst_img_path, "JPEG", quality=95)
        dst_label_path.write_text("\n".join(yolo_lines) + "\n")

        n_saved       += 1
        n_boxes_total += len(yolo_lines)

    return n_saved, n_missing, n_boxes_total


def prepare_dataset(
    source_dir:  str,
    output_dir:  str,
    orig_width:  int = ORIGINAL_WIDTH,
    orig_height: int = ORIGINAL_HEIGHT,
    image_size:  int = OUTPUT_SIZE,
) -> None:
    """
    Punto de entrada principal.

    Lee los CSVs de bboxes, procesa las imágenes y genera el dataset
    en formato YOLO listo para entrenar.

    Args:
        source_dir:  Directorio raíz del dataset original.
                     Debe contener: images/, train_bboxes.csv, val_bboxes.csv
        output_dir:  Directorio de salida para el dataset procesado.
        orig_width:  Ancho original de las imágenes (default: 676).
        orig_height: Alto original de las imágenes (default: 380).
        image_size:  Lado de la imagen cuadrada de salida (default: 256).
    """
    src = Path(source_dir)
    dst = Path(output_dir)

    # Rutas esperadas
    images_dir      = src / "images"
    train_csv_path  = src / "train_bboxes.csv"
    val_csv_path    = src / "val_bboxes.csv"

    # Verificar que existen
    if not images_dir.exists():
        raise FileNotFoundError(f"No se encontró el directorio de imágenes: {images_dir}")
    if not train_csv_path.exists():
        raise FileNotFoundError(f"No se encontró: {train_csv_path}")
    if not val_csv_path.exists():
        raise FileNotFoundError(f"No se encontró: {val_csv_path}")

    print(f"\n[Preparar Dataset]")
    print(f"  Fuente:          {src}")
    print(f"  Destino:         {dst}")
    print(f"  Dimensión orig:  {orig_width}×{orig_height} px")
    print(f"  Dimensión salida: {image_size}×{image_size} px")
    print()

    # Cargar CSVs
    print(f"  Leyendo {train_csv_path.name}...")
    train_bboxes = load_csv_bboxes(train_csv_path)
    print(f"    → {len(train_bboxes)} imágenes con {sum(len(v) for v in train_bboxes.values())} bboxes")

    print(f"  Leyendo {val_csv_path.name}...")
    val_bboxes = load_csv_bboxes(val_csv_path)
    print(f"    → {len(val_bboxes)} imágenes con {sum(len(v) for v in val_bboxes.values())} bboxes")
    print()

    # Procesar splits
    for split_name, bboxes in [("train", train_bboxes), ("val", val_bboxes)]:
        print(f"  Procesando split '{split_name}'...")
        n_saved, n_missing, n_boxes = process_split(
            split_name  = split_name,
            images_dir  = images_dir,
            bboxes      = bboxes,
            dst_images  = dst / "images" / split_name,
            dst_labels  = dst / "labels" / split_name,
            orig_width  = orig_width,
            orig_height = orig_height,
            output_size = image_size,
        )
        print(f"    Guardadas:      {n_saved} imágenes")
        print(f"    No encontradas: {n_missing} imágenes")
        print(f"    Bboxes totales: {n_boxes}")
        print()

    print(f"[OK] Dataset listo en: {dst}")
    print(f"     {dst}/images/train/  +  {dst}/labels/train/")
    print(f"     {dst}/images/val/    +  {dst}/labels/val/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepara dataset de autos desde CSV a formato YOLO"
    )
    parser.add_argument(
        "--source", required=True,
        help="Directorio raíz del dataset (debe contener images/, train_bboxes.csv, val_bboxes.csv)"
    )
    parser.add_argument(
        "--output", default="./dataset",
        help="Directorio de salida (default: ./dataset)"
    )
    parser.add_argument(
        "--orig-width", type=int, default=ORIGINAL_WIDTH,
        help=f"Ancho original de las imágenes en píxeles (default: {ORIGINAL_WIDTH})"
    )
    parser.add_argument(
        "--orig-height", type=int, default=ORIGINAL_HEIGHT,
        help=f"Alto original de las imágenes en píxeles (default: {ORIGINAL_HEIGHT})"
    )
    parser.add_argument(
        "--image-size", type=int, default=OUTPUT_SIZE,
        help=f"Lado de la imagen cuadrada de salida (default: {OUTPUT_SIZE})"
    )
    args = parser.parse_args()

    prepare_dataset(
        source_dir  = args.source,
        output_dir  = args.output,
        orig_width  = args.orig_width,
        orig_height = args.orig_height,
        image_size  = args.image_size,
    )