import csv
from collections import Counter
import cv2
import mediapipe as mp
import numpy as np

from paths import MLP_DATASET_DIR, MLP_REPORTS_DIR

raw_img_folder = MLP_DATASET_DIR / "raw_images"
output_csv = MLP_DATASET_DIR / "landmarks_raw.csv"
report_path = MLP_REPORTS_DIR / "extraction_report.txt"

# CONFIGURACION DE MEDIAPIPE Y ESQUEMA (63 COORDS)
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MIN_DETECTION_CONFIDENCE = 0.5

META_COLS = ["label", "session", "image_file", "handedness"]
COORD_COLS = [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
HEADER = META_COLS + COORD_COLS  # 4 metadatos + 63 coordenadas = 67 columnas


def read_image_safe(img_path):
    """Lee imagenes de forma segura en Windows incluso con tildes o espacios."""
    data = np.fromfile(str(img_path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def extract_landmarks():
    if not raw_img_folder.exists():
        raise FileNotFoundError(f"No se encontro la carpeta de imagenes: {raw_img_folder}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    # Toma todas las carpetas de clase existentes (0-9 y A-Z -> 36 clases)
    class_dirs = sorted([d for d in raw_img_folder.iterdir() if d.is_dir()])
    if not class_dirs:
        raise RuntimeError(f"No se encontraron carpetas de clases en: {raw_img_folder}")

    total_images = 0
    total_detected = 0
    total_failed_read = 0
    total_no_hand = 0

    class_detected = Counter()
    session_detected = Counter()
    handedness_counts = Counter()

    mp_hands = mp.solutions.hands

    print(f"Iniciando extraccion desde: {raw_img_folder}")
    print(f"Total de clases a procesar ({len(class_dirs)}): {[d.name for d in class_dirs]}\n")

    with (
        mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=1,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        ) as hands,
        open(output_csv, mode="w", newline="", encoding="utf-8") as csv_file,
    ):
        writer = csv.writer(csv_file)
        writer.writerow(HEADER)

        for class_dir in class_dirs:
            label = class_dir.name.strip().upper()
            session_dirs = sorted([s for s in class_dir.iterdir() if s.is_dir()])

            cls_total = 0
            cls_ok = 0

            for session_dir in session_dirs:
                session = session_dir.name.strip()

                for img_path in sorted(session_dir.iterdir()):
                    if not img_path.is_file() or img_path.suffix.lower() not in VALID_EXTS:
                        continue

                    total_images += 1
                    cls_total += 1

                    image = read_image_safe(img_path)
                    if image is None:
                        total_failed_read += 1
                        continue

                    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    results = hands.process(image_rgb)

                    if not results.multi_hand_landmarks:
                        total_no_hand += 1
                        continue

                    hand_lms = results.multi_hand_landmarks[0]
                    coords = []
                    for lm in hand_lms.landmark:
                        coords.extend([lm.x, lm.y, lm.z])

                    handedness = "Unknown"
                    if results.multi_handedness:
                        handedness = results.multi_handedness[0].classification[0].label

                    writer.writerow([label, session, img_path.name, handedness] + coords)

                    total_detected += 1
                    cls_ok += 1
                    class_detected[label] += 1
                    session_detected[session] += 1
                    handedness_counts[handedness] += 1

            rate = (cls_ok / cls_total * 100) if cls_total > 0 else 0.0
            print(f"[{label}] Detectadas: {cls_ok}/{cls_total} ({rate:.1f}%)")

    # REPORTE DE EXTRACCION
    detection_rate = (total_detected / total_images * 100) if total_images > 0 else 0.0
    report_lines = [
        "=== REPORTE DE EXTRACCION DE LANDMARKS ALIS (STATIC MLP - 63 COORDS) ===",
        f"Directorio origen:       {raw_img_folder}",
        f"CSV generado:            {output_csv}",
        f"Clases encontradas:      {len(class_dirs)}",
        f"Total imagenes leidas:   {total_images}",
        f"Manos detectadas (OK):   {total_detected} ({detection_rate:.2f}%)",
        f"Sin mano detectada:      {total_no_hand}",
        f"Errores de lectura:      {total_failed_read}",
        "",
        "--- Muestras detectadas por sesion (voluntario) ---",
        *[f"  {sess}: {session_detected[sess]}" for sess in sorted(session_detected)],
        "",
        "--- Lateralidad detectada ---",
        *[f"  {hand}: {count}" for hand, count in sorted(handedness_counts.items())],
        "",
        "--- Muestras detectadas por clase ---",
        *[f"  {cls}: {class_detected[cls]}" for cls in sorted(class_detected)],
    ]

    report_text = "\n".join(report_lines)
    report_path.write_text(report_text, encoding="utf-8")

    print("\n" + report_text)
    print(f"\nReporte guardado en: {report_path}")


if __name__ == "__main__":
    extract_landmarks()