import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import tensorflow as tf

from paths import ( MLP_MODEL_DIR, MLP_REPORTS_DIR)

labels_path = MLP_MODEL_DIR / "labels.txt"
model_path = MLP_MODEL_DIR / "model.h5"
simulation_report = MLP_REPORTS_DIR / "latency_report.txt"

# CONFIGURACION (SIMULACION WEB + LATENCIA Y ESTABILIDAD)
CAMERA_INDEX = 0
CONFIDENCE_THRESHOLD = 0.80
SMOOTHING_WINDOW = 7
BBOX_PADDING = 20
SHOW_SKELETON = True

MIN_DETECTION_CONFIDENCE = 0.65
MIN_TRACKING_CONFIDENCE = 0.50

# Cuadros de calentamiento antes de registrar latencia (evita sesgo inicial)
WARMUP_FRAMES = 10
# Cuantos cuadros medir tras el calentamiento (0 = medir todos hasta pulsar Q/ESC)
MAX_MEASURED_FRAMES = 0
SAVE_LATENCY_LOG = True

LATENCY_CSV_PATH = MLP_REPORTS_DIR / "log_latencia_alis.csv"
LATENCY_REPORT_PATH = MLP_REPORTS_DIR / "latency_report.txt"


def normalize_hand_63(landmarks_21):
    """Normaliza 21 puntos [x, y, z]: origen en muneca (0) y escala por norma maxima."""
    pts = np.asarray(landmarks_21, dtype=np.float32).reshape(21, 3)
    if not np.all(np.isfinite(pts)):
        return None
    pts = pts - pts[0]
    max_dist = float(np.max(np.linalg.norm(pts, axis=1)))
    if not np.isfinite(max_dist) or max_dist < 1e-4:
        return None
    return (pts / max_dist).flatten()


def compute_hand_bbox(hand_lms, width, height, pad=BBOX_PADDING):
    """Calcula el recuadro (x1, y1, x2, y2) en pixeles a partir de los 21 landmarks."""
    xs = [lm.x * width for lm in hand_lms.landmark]
    ys = [lm.y * height for lm in hand_lms.landmark]
    x1 = max(0, int(min(xs)) - pad)
    y1 = max(0, int(min(ys)) - pad)
    x2 = min(width - 1, int(max(xs)) + pad)
    y2 = min(height - 1, int(max(ys)) + pad)
    return x1, y1, x2, y2


def draw_bbox_label(frame, x1, y1, text, color):
    """Dibuja la etiqueta con porcentaje arriba del bbox."""
    w_img = frame.shape[1]
    box_h = 30
    y_top = max(0, y1 - box_h - 4)
    y_bot = y_top + box_h
    x_right = min(w_img - 1, x1 + max(125, len(text) * 14))
    cv2.rectangle(frame, (x1, y_top), (x_right, y_bot), color, -1)
    cv2.putText(
        frame,
        text,
        (x1 + 6, y_bot - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )


def run_web_sim_with_latency():
    for p in (model_path, labels_path):
        if not p.exists():
            raise FileNotFoundError(f"No se encontro el archivo requerido: {p}")

    model = tf.keras.models.load_model(str(model_path))
    labels = [
        line.strip().upper()
        for line in labels_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not labels:
        raise ValueError("labels_path esta vacio.")

    if tuple(model.input_shape[1:]) != (63,):
        raise ValueError(
            f"Se esperaba entrada (63,) para el MLP estatico; el modelo tiene {model.input_shape[1:]}."
        )

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la camara en el indice {CAMERA_INDEX}.")

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    prob_buffer = deque(maxlen=SMOOTHING_WINDOW)
    latency_rows = []
    frame_counter = 0
    measured_counter = 0

    print("Simulacion web + medicion de latencia iniciada. Pulsa 'q' o 'ESC' para finalizar.")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("AVISO: No se pudo leer fotograma de la camara.")
                break

            t0 = time.perf_counter()
            h_img, w_img = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = hands.process(rgb)
            rgb.flags.writeable = True

            pred_label = "SIN_PREDICCION"
            conf = 0.0
            estado = "NO_HAND"

            if results.multi_hand_landmarks:
                hand_lms = results.multi_hand_landmarks[0]

                if SHOW_SKELETON:
                    mp_drawing.draw_landmarks(
                        frame,
                        hand_lms,
                        mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style(),
                    )

                coords = [[lm.x, lm.y, lm.z] for lm in hand_lms.landmark]
                norm_vec = normalize_hand_63(coords)
                x1, y1, x2, y2 = compute_hand_bbox(hand_lms, w_img, h_img)

                if norm_vec is not None:
                    probs = model(norm_vec.reshape(1, 63), training=False).numpy()[0]
                    prob_buffer.append(probs)
                    avg_probs = np.mean(prob_buffer, axis=0)
                    idx = int(np.argmax(avg_probs))
                    conf = float(avg_probs[idx])

                    if conf >= CONFIDENCE_THRESHOLD:
                        pred_label = labels[idx]
                        estado = "OK"
                        tag = f"{pred_label} ({conf * 100:.0f}%)"
                        box_color = (0, 200, 0)
                    else:
                        estado = "LOW_CONF"
                        tag = f"... ({conf * 100:.0f}%)"
                        box_color = (0, 165, 255)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
                    draw_bbox_label(frame, x1, y1, tag, box_color)
                else:
                    prob_buffer.clear()
                    estado = "INVALID_NORM"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 140, 255), 2)
            else:
                prob_buffer.clear()

            lat_ms = (time.perf_counter() - t0) * 1000.0
            frame_counter += 1

            # Indicador discreto de latencia en esquina superior izquierda
            fps_now = (1000.0 / lat_ms) if lat_ms > 0 else 0.0
            cv2.putText(
                frame,
                f"{lat_ms:.1f} ms | {fps_now:.1f} FPS",
                (12, 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (255, 255, 255),
                2,
            )

            if frame_counter > WARMUP_FRAMES:
                measured_counter += 1
                latency_rows.append({
                    "fotograma": measured_counter,
                    "latencia_ms": round(lat_ms, 3),
                    "prediccion": pred_label,
                    "confianza": round(conf, 4),
                    "estado": estado,
                })
                if MAX_MEASURED_FRAMES > 0 and measured_counter >= MAX_MEASURED_FRAMES:
                    break

            cv2.imshow("ALIS - Simulacion Web y Latencia", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break

    cap.release()
    cv2.destroyAllWindows()

    if not SAVE_LATENCY_LOG or not latency_rows:
        return

    LATENCY_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    LATENCY_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(latency_rows)
    df.to_csv(LATENCY_CSV_PATH, index=False, encoding="utf-8")

    arr = df["latencia_ms"].to_numpy(dtype=np.float64)
    promedio = float(np.mean(arr))
    mediana = float(np.median(arr))
    desv_est = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    minimo = float(np.min(arr))
    maximo = float(np.max(arr))
    p95 = float(np.percentile(arr, 95))
    fps_equiv = (1000.0 / promedio) if promedio > 0 else 0.0

    report_lines = [
        "=== REPORTE DE LATENCIA Y ESTABILIDAD TEMPORAL ALIS (SIMULACION WEB) ===",
        "",
        f"Modelo evaluado:           {model_path}",
        f"Fotogramas calentamiento:   {WARMUP_FRAMES}",
        f"Fotogramas medidos:       {len(df)}",
        "",
        "--- Estadisticas de Latencia (ms) ---",
        f"Promedio:                  {promedio:.2f} ms",
        f"Mediana:                   {mediana:.2f} ms",
        f"Desviacion estandar:       {desv_est:.2f} ms",
        f"Minimo:                    {minimo:.2f} ms",
        f"Maximo:                    {maximo:.2f} ms",
        f"Percentil 95 (P95):        {p95:.2f} ms",
        f"FPS equivalentes:          {fps_equiv:.2f}",
        "",
        f"Log CSV guardado en:       {LATENCY_CSV_PATH}",
    ]

    report_text = "\n".join(report_lines)
    LATENCY_REPORT_PATH.write_text(report_text, encoding="utf-8")
    print("\n" + report_text)
    print(f"\nReporte guardado en: {LATENCY_REPORT_PATH}")


if __name__ == "__main__":
    run_web_sim_with_latency()