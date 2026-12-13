import csv
import time
from collections import Counter, deque
import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

from paths import LSTM_MODEL_DIR, LSTM_REPORTS_DIR

# CONFIGURACION (SIMULACION WEB + LATENCIA Y ESTABILIDAD)
CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
TARGET_FPS = 30
FLIP_CAMERA = False

# Calibrado segun 10-Fold CV (subir a 0.80 o 0.85 para mayor exigencia)
CONFIDENCE_THRESHOLD = 0.75
STABILITY_WINDOW = 8
MIN_CONSISTENT_FRAMES = 6
COOLDOWN_SECONDS = 1.2
MIN_NORM_MOTION = 0.015
MAX_NO_HAND_FRAMES = 4

BBOX_PADDING = 18
SHOW_SKELETON = True

MIN_DET_CONF = 0.50
MIN_TRK_CONF = 0.50

# Cuadros de calentamiento antes de registrar latencia (evita sesgo inicial)
WARMUP_FRAMES = 10
# 0 = medir continuamente hasta pulsar Q o ESC
MAX_MEASURED_FRAMES = 0
SAVE_LATENCY_LOG = True

MODEL_PATH = LSTM_MODEL_DIR / "model.h5"
LABELS_PATH = LSTM_MODEL_DIR / "labels.txt"
LATENCY_CSV_PATH = LSTM_REPORTS_DIR / "log_latencia_lstm.csv"
LATENCY_REPORT_PATH = LSTM_REPORTS_DIR / "latency_report_lstm.txt"

# ESQUEMA DE EXTRACCION (IDENTICO A extract_videos.py)
SEQUENCE_LENGTH = 30
NOSE_INDEX = 1
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263
FACE_EXPR_INDICES = (
    70, 105, 107, 300, 334, 336,
    159, 145, 386, 374,
    61, 291, 13, 14, 0, 17, 78, 308,
)

FACE_FEATURES = 3 + len(FACE_EXPR_INDICES) * 3  # 57
BODY_INDICES = (11, 12, 13, 14, 15, 16)
BODY_FEATURES = len(BODY_INDICES) * 4          # 24
HAND_FEATURES = 21 * 3 + 3 + 3                 # 69
INTER_HAND_FEATURES = 4                        # 4
PRESENCE_FEATURES = 4                          # 4
STATIC_FEATURES = (
    FACE_FEATURES
    + BODY_FEATURES
    + HAND_FEATURES * 2
    + INTER_HAND_FEATURES
    + PRESENCE_FEATURES
)  # 227
TOTAL_FEATURES = STATIC_FEATURES * 2           # 454

UPPER_BODY_CONNECTIONS = (
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# EXTRACCION Y NORMALIZACION (454 CARACTERISTICAS)
def landmarks_to_pixels(landmarks, width, height):
    return np.array(
        [[lm.x * width, lm.y * height, lm.z * width] for lm in landmarks.landmark],
        dtype=np.float32,
    )


def extract_body_pose(results, width, height, last_body_ref):
    if results.pose_landmarks is None:
        return np.zeros(BODY_FEATURES, dtype=np.float32), last_body_ref, 0.0, None

    pose_landmarks = results.pose_landmarks.landmark
    pose_pts = landmarks_to_pixels(results.pose_landmarks, width, height)
    visibility = np.array([lm.visibility for lm in pose_landmarks], dtype=np.float32)

    pose_nose = pose_pts[0].copy() if visibility[0] >= 0.3 else None
    left_shoulder, right_shoulder = 11, 12
    body_reference = last_body_ref
    pose_present = 0.0

    if visibility[left_shoulder] >= 0.3 and visibility[right_shoulder] >= 0.3:
        shoulder_center = (pose_pts[left_shoulder] + pose_pts[right_shoulder]) / 2.0
        shoulder_width = float(
            np.linalg.norm(pose_pts[left_shoulder, :2] - pose_pts[right_shoulder, :2])
        )
        if shoulder_width >= 1e-6:
            body_reference = (shoulder_center, shoulder_width)
            pose_present = 1.0

    if body_reference is None:
        return np.zeros(BODY_FEATURES, dtype=np.float32), None, 0.0, pose_nose

    shoulder_center, shoulder_width = body_reference
    body_pts = pose_pts[list(BODY_INDICES)].copy()
    body_vis = visibility[list(BODY_INDICES)].copy()
    body_normalized = (body_pts - shoulder_center) / shoulder_width

    for i, vis in enumerate(body_vis):
        if vis < 0.3:
            body_normalized[i] = 0.0
            body_vis[i] = 0.0

    body_features = np.column_stack([body_normalized, body_vis]).flatten().astype(np.float32)
    return body_features, body_reference, pose_present, pose_nose


def extract_face_mesh(results, width, height, body_reference, pose_nose):
    if results.face_landmarks is None:
        return np.zeros(FACE_FEATURES, dtype=np.float32), 0.0, pose_nose

    face_pts = landmarks_to_pixels(results.face_landmarks, width, height)
    nose_pt = face_pts[NOSE_INDEX].copy()

    head_rel_body = np.zeros(3, dtype=np.float32)
    if body_reference is not None:
        shoulder_center, shoulder_width = body_reference
        head_rel_body = (nose_pt - shoulder_center) / shoulder_width

    eye_dist = float(
        np.linalg.norm(face_pts[LEFT_EYE_OUTER, :2] - face_pts[RIGHT_EYE_OUTER, :2])
    )
    if eye_dist < 1e-6:
        return np.zeros(FACE_FEATURES, dtype=np.float32), 0.0, nose_pt

    expr_pts = face_pts[list(FACE_EXPR_INDICES)]
    expr_normalized = ((expr_pts - nose_pt) / eye_dist).flatten().astype(np.float32)

    face_features = np.concatenate([head_rel_body, expr_normalized]).astype(np.float32)
    return face_features, 1.0, nose_pt


def extract_hand(hand_landmarks, width, height, body_reference, nose_pt):
    if hand_landmarks is None:
        return np.zeros(HAND_FEATURES, dtype=np.float32), 0.0, None

    hand_pts = landmarks_to_pixels(hand_landmarks, width, height)
    wrist = hand_pts[0].copy()
    local_pts = hand_pts - wrist

    palm_scale = float(np.linalg.norm(hand_pts[9] - hand_pts[0]))
    if palm_scale < 1e-6:
        return np.zeros(HAND_FEATURES, dtype=np.float32), 0.0, None

    local_pts = local_pts / palm_scale

    wrist_rel_body = np.zeros(3, dtype=np.float32)
    wrist_rel_face = np.zeros(3, dtype=np.float32)
    if body_reference is not None:
        shoulder_center, shoulder_width = body_reference
        wrist_rel_body = (wrist - shoulder_center) / shoulder_width
        if nose_pt is not None:
            wrist_rel_face = (wrist - nose_pt) / shoulder_width

    hand_features = np.concatenate(
        [local_pts.flatten(), wrist_rel_body, wrist_rel_face]
    ).astype(np.float32)
    return hand_features, 1.0, wrist


def compute_velocity(curr_static, prev_static):
    if prev_static is None:
        return np.zeros(STATIC_FEATURES, dtype=np.float32)

    vel = curr_static - prev_static
    curr_pres = curr_static[-4:]
    prev_pres = prev_static[-4:]

    face_end = FACE_FEATURES
    body_end = face_end + BODY_FEATURES
    left_end = body_end + HAND_FEATURES
    right_end = left_end + HAND_FEATURES
    inter_end = right_end + INTER_HAND_FEATURES

    if not (curr_pres[1] > 0.5 and prev_pres[1] > 0.5):
        vel[0:face_end] = 0.0
    if not (curr_pres[0] > 0.5 and prev_pres[0] > 0.5):
        vel[face_end:body_end] = 0.0
    if not (curr_pres[2] > 0.5 and prev_pres[2] > 0.5):
        vel[body_end:left_end] = 0.0
    if not (curr_pres[3] > 0.5 and prev_pres[3] > 0.5):
        vel[left_end:right_end] = 0.0
    if not (
        curr_pres[2] > 0.5 and prev_pres[2] > 0.5
        and curr_pres[3] > 0.5 and prev_pres[3] > 0.5
    ):
        vel[right_end:inter_end] = 0.0

    vel[inter_end:] = 0.0
    return vel.astype(np.float32)


def extract_keypoints(results, image_shape, last_body_ref, prev_static):
    height, width = image_shape[:2]

    body_features, body_reference, pose_present, pose_nose = extract_body_pose(
        results, width, height, last_body_ref
    )
    face_features, face_present, nose_pt = extract_face_mesh(
        results, width, height, body_reference, pose_nose
    )
    left_hand, left_present, left_wrist = extract_hand(
        results.left_hand_landmarks, width, height, body_reference, nose_pt
    )
    right_hand, right_present, right_wrist = extract_hand(
        results.right_hand_landmarks, width, height, body_reference, nose_pt
    )

    inter_hand = np.zeros(INTER_HAND_FEATURES, dtype=np.float32)
    if left_wrist is not None and right_wrist is not None and body_reference is not None:
        _, shoulder_width = body_reference
        diff = (right_wrist - left_wrist) / shoulder_width
        dist = np.float32(np.linalg.norm(diff))
        inter_hand = np.array([diff[0], diff[1], diff[2], dist], dtype=np.float32)

    presence = np.array(
        [pose_present, face_present, left_present, right_present],
        dtype=np.float32,
    )
    static_vec = np.concatenate(
        [face_features, body_features, left_hand, right_hand, inter_hand, presence]
    ).astype(np.float32)

    velocity_vec = compute_velocity(static_vec, prev_static)
    keypoints = np.concatenate([static_vec, velocity_vec]).astype(np.float32)

    has_hand = (left_present > 0.5) or (right_present > 0.5)
    return keypoints, body_reference, static_vec, has_hand


def compute_motion_energy(sequence_arr):
    """Magnitud promedio de velocidad en manos activas dentro de la ventana."""
    vel = sequence_arr[1:, STATIC_FEATURES:]
    left_active = (sequence_arr[1:, 225] > 0.5) & (sequence_arr[:-1, 225] > 0.5)
    right_active = (sequence_arr[1:, 226] > 0.5) & (sequence_arr[:-1, 226] > 0.5)

    parts = []
    if np.any(left_active):
        parts.append(np.abs(vel[left_active, 81:150]).ravel())
    if np.any(right_active):
        parts.append(np.abs(vel[right_active, 150:219]).ravel())
    if not parts:
        return 0.0
    return float(np.mean(np.concatenate(parts)))

# DIBUJO LIGERO (SIMULACION WEB)
def draw_landmarks_light(frame, results):
    h_img, w_img = frame.shape[:2]

    if results.pose_landmarks:
        lms = results.pose_landmarks.landmark
        for a, b in UPPER_BODY_CONNECTIONS:
            if lms[a].visibility >= 0.3 and lms[b].visibility >= 0.3:
                pa = (int(lms[a].x * w_img), int(lms[a].y * h_img))
                pb = (int(lms[b].x * w_img), int(lms[b].y * h_img))
                cv2.line(frame, pa, pb, (80, 180, 220), 2, cv2.LINE_AA)
                cv2.circle(frame, pa, 3, (255, 255, 255), -1)
                cv2.circle(frame, pb, 3, (255, 255, 255), -1)

    if results.face_landmarks:
        flms = results.face_landmarks.landmark
        for idx in (NOSE_INDEX, LEFT_EYE_OUTER, RIGHT_EYE_OUTER) + FACE_EXPR_INDICES:
            pt = (int(flms[idx].x * w_img), int(flms[idx].y * h_img))
            cv2.circle(frame, pt, 2, (120, 230, 160), -1)

    for hand_lms in (results.left_hand_landmarks, results.right_hand_landmarks):
        if hand_lms:
            mp_drawing.draw_landmarks(
                frame,
                hand_lms,
                mp_holistic.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style(),
            )


def draw_hands_bbox(frame, results, color, pad=BBOX_PADDING):
    h_img, w_img = frame.shape[:2]
    anchor = None

    for hand_lms in (results.left_hand_landmarks, results.right_hand_landmarks):
        if not hand_lms:
            continue
        xs = [lm.x * w_img for lm in hand_lms.landmark]
        ys = [lm.y * h_img for lm in hand_lms.landmark]
        x1 = max(0, int(min(xs)) - pad)
        y1 = max(0, int(min(ys)) - pad)
        x2 = min(w_img - 1, int(max(xs)) + pad)
        y2 = min(h_img - 1, int(max(ys)) + pad)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if anchor is None or y1 < anchor[1]:
            anchor = (x1, y1)

    return anchor


def draw_bbox_label(frame, x1, y1, text, color):
    w_img = frame.shape[1]
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    box_h = th + 12
    y_top = max(36, y1 - box_h - 4)
    y_bot = y_top + box_h
    x_right = min(w_img - 1, x1 + tw + 14)
    cv2.rectangle(frame, (x1, y_top), (x_right, y_bot), color, -1)
    cv2.putText(
        frame,
        text,
        (x1 + 7, y_bot - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def draw_hud(frame, lat_ms, fps_now, buf_len, motion, sentence):
    h_img, w_img = frame.shape[:2]
    # Barra superior compacta
    cv2.rectangle(frame, (0, 0), (w_img, 34), (20, 28, 40), -1)
    status_txt = f"{lat_ms:.1f} ms | {fps_now:.1f} FPS | Buf: {buf_len:02d}/{SEQUENCE_LENGTH} | Mov: {motion:.3f}"
    cv2.putText(
        frame,
        status_txt,
        (10, 23),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    # Barra inferior con palabras confirmadas
    cv2.rectangle(frame, (0, h_img - 38), (w_img, h_img), (20, 28, 40), -1)
    phrase = " ".join(sentence) if sentence else "Esperando sena...  [C: limpiar | Q/ESC: salir]"
    cv2.putText(
        frame,
        phrase,
        (12, h_img - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (100, 240, 210) if sentence else (180, 190, 200),
        2 if sentence else 1,
        cv2.LINE_AA,
    )

# ESTADISTICAS Y REPORTE
def summarize_ms(values):
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    mean_v = float(np.mean(arr))
    return {
        "n": len(arr),
        "mean": mean_v,
        "median": float(np.median(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "p95": float(np.percentile(arr, 95)),
        "fps": (1000.0 / mean_v) if mean_v > 0 else 0.0,
    }


def format_stats_block(title, stats, show_fps=True):
    lines = [f"--- {title} ---"]
    if stats is None:
        lines.append("Sin fotogramas registrados en esta categoria.")
        return lines
    lines.extend([
        f"Fotogramas:                {stats['n']}",
        f"Promedio:                  {stats['mean']:.2f} ms",
        f"Mediana:                   {stats['median']:.2f} ms",
        f"Desviacion estandar:       {stats['std']:.2f} ms",
        f"Minimo:                    {stats['min']:.2f} ms",
        f"Maximo:                    {stats['max']:.2f} ms",
        f"Percentil 95 (P95):        {stats['p95']:.2f} ms",
    ])
    if show_fps:
        lines.append(f"FPS equivalentes:          {stats['fps']:.2f}")
    return lines

# EJECUCION PRINCIPAL
def run_web_sim_with_latency():
    for p in (MODEL_PATH, LABELS_PATH):
        if not p.exists():
            raise FileNotFoundError(f"No se encontro el archivo requerido: {p}")

    model = tf.keras.models.load_model(str(MODEL_PATH))
    actions = [
        line.strip().upper()
        for line in LABELS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not actions:
        raise ValueError("labels.txt esta vacio.")

    if tuple(model.input_shape[1:]) != (SEQUENCE_LENGTH, TOTAL_FEATURES):
        raise ValueError(
            f"Entrada incompatible: {model.input_shape[1:]}. "
            f"Se esperaba ({SEQUENCE_LENGTH}, {TOTAL_FEATURES})."
        )
    if model.output_shape[-1] != len(actions):
        raise ValueError(
            f"Salidas del modelo ({model.output_shape[-1]}) != clases ({len(actions)})."
        )

    @tf.function(reduce_retracing=True)
    def predict_fast(sequence_tensor):
        return model(sequence_tensor, training=False)

    # Precompilar el grafo de TensorFlow antes de abrir la camara
    _ = predict_fast(tf.zeros((1, SEQUENCE_LENGTH, TOTAL_FEATURES), dtype=tf.float32))

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir la camara en el indice {CAMERA_INDEX}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    sequence = deque(maxlen=SEQUENCE_LENGTH)
    pred_history = deque(maxlen=STABILITY_WINDOW)
    sentence = deque(maxlen=5)

    last_body_ref = None
    prev_static = None
    no_hand_frames = 0
    last_confirm_time = -COOLDOWN_SECONDS
    last_confirmed = ""

    latency_rows = []
    frame_counter = 0
    measured_counter = 0

    print("Simulacion web + medicion de latencia (Bi-LSTM) iniciada.")
    print("Clases activas:", actions)
    print("Controles: 'c' limpiar texto | 'q' o 'ESC' finalizar y guardar reporte.")

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        refine_face_landmarks=False,
        min_detection_confidence=MIN_DET_CONF,
        min_tracking_confidence=MIN_TRK_CONF,
    ) as holistic:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("AVISO: No se pudo leer fotograma de la camara.")
                break

            if FLIP_CAMERA:
                frame = cv2.flip(frame, 1)

            t0 = time.perf_counter()

            # 1) Extraccion con MediaPipe Holistic + normalizacion 454
            t_mp0 = time.perf_counter()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = holistic.process(rgb)
            rgb.flags.writeable = True

            kp, last_body_ref, prev_static, has_hand = extract_keypoints(
                results, frame.shape, last_body_ref, prev_static
            )
            mp_ms = (time.perf_counter() - t_mp0) * 1000.0

            if SHOW_SKELETON:
                draw_landmarks_light(frame, results)

            # 2) Gestion de ventana temporal, movimiento e inferencia
            pred_label = "SIN_PREDICCION"
            conf = 0.0
            motion = 0.0
            inf_ms = 0.0
            ran_inference = 0
            estado = "NO_HAND"
            tag = ""
            box_color = (160, 160, 160)
            now = time.perf_counter()

            if not has_hand:
                no_hand_frames += 1
                if no_hand_frames >= MAX_NO_HAND_FRAMES:
                    sequence.clear()
                    pred_history.clear()
                    prev_static = None
            else:
                no_hand_frames = 0
                sequence.append(kp)

                if len(sequence) < SEQUENCE_LENGTH:
                    estado = "BUFFERING"
                    tag = f"Buf {len(sequence)}/{SEQUENCE_LENGTH}"
                    box_color = (200, 160, 0)
                elif (now - last_confirm_time) < COOLDOWN_SECONDS:
                    estado = "COOLDOWN"
                    tag = f"{last_confirmed} (pausa)"
                    box_color = (180, 130, 0)
                else:
                    seq_arr = np.asarray(sequence, dtype=np.float32)
                    motion = compute_motion_energy(seq_arr)

                    if motion < MIN_NORM_MOTION:
                        pred_history.clear()
                        estado = "LOW_MOTION"
                        tag = "En reposo"
                        box_color = (140, 140, 140)
                    else:
                        seq_tensor = tf.convert_to_tensor(seq_arr[np.newaxis, ...], dtype=tf.float32)
                        t_inf0 = time.perf_counter()
                        probs = predict_fast(seq_tensor).numpy()[0]
                        inf_ms = (time.perf_counter() - t_inf0) * 1000.0
                        ran_inference = 1

                        pred_idx = int(np.argmax(probs))
                        conf = float(probs[pred_idx])

                        if conf >= CONFIDENCE_THRESHOLD:
                            pred_label = actions[pred_idx]
                            pred_history.append(pred_idx)
                            top_idx, votes = Counter(pred_history).most_common(1)[0]

                            if votes >= MIN_CONSISTENT_FRAMES and top_idx == pred_idx:
                                estado = "CONFIRMED"
                                last_confirmed = pred_label
                                last_confirm_time = now
                                sentence.append(pred_label)
                                pred_history.clear()
                                sequence.clear()
                                prev_static = None
                                tag = f"{pred_label} ({conf * 100:.0f}%)"
                                box_color = (0, 200, 0)
                            else:
                                estado = "STABILIZING"
                                tag = f"{pred_label} ({conf * 100:.0f}%) {votes}/{MIN_CONSISTENT_FRAMES}"
                                box_color = (0, 190, 170)
                        else:
                            pred_history.clear()
                            estado = "LOW_CONF"
                            tag = f"... ({conf * 100:.0f}%)"
                            box_color = (0, 165, 255)

                anchor = draw_hands_bbox(frame, results, box_color)
                if anchor is not None and tag:
                    draw_bbox_label(frame, anchor[0], anchor[1], tag, box_color)

            lat_ms = (time.perf_counter() - t0) * 1000.0
            fps_now = (1000.0 / lat_ms) if lat_ms > 0 else 0.0
            draw_hud(frame, lat_ms, fps_now, len(sequence), motion, sentence)

            frame_counter += 1
            if frame_counter > WARMUP_FRAMES:
                measured_counter += 1
                latency_rows.append({
                    "fotograma": measured_counter,
                    "latencia_ms": round(lat_ms, 3),
                    "mediapipe_ms": round(mp_ms, 3),
                    "inferencia_ms": round(inf_ms, 3),
                    "inferencia_activa": ran_inference,
                    "buffer_len": len(sequence),
                    "movimiento": round(motion, 5),
                    "prediccion": pred_label,
                    "confianza": round(conf, 4),
                    "estado": estado,
                })
                if MAX_MEASURED_FRAMES > 0 and measured_counter >= MAX_MEASURED_FRAMES:
                    break

            cv2.imshow("ALIS - Simulacion Web y Latencia (Bi-LSTM)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("c"), ord("C")):
                sentence.clear()
                sequence.clear()
                pred_history.clear()
                prev_static = None
            elif key in (ord("q"), ord("Q"), 27):
                break

    cap.release()
    cv2.destroyAllWindows()

    if not SAVE_LATENCY_LOG or not latency_rows:
        return

    LSTM_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = list(latency_rows[0].keys())
    with open(str(LATENCY_CSV_PATH), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(latency_rows)

    all_lat = [r["latencia_ms"] for r in latency_rows]
    mp_lat = [r["mediapipe_ms"] for r in latency_rows]
    active_lat = [r["latencia_ms"] for r in latency_rows if r["inferencia_activa"] == 1]
    idle_lat = [r["latencia_ms"] for r in latency_rows if r["inferencia_activa"] == 0]
    inf_only = [r["inferencia_ms"] for r in latency_rows if r["inferencia_activa"] == 1]
    state_counts = Counter(r["estado"] for r in latency_rows)

    report_lines = [
        "=== REPORTE DE LATENCIA Y ESTABILIDAD TEMPORAL ALIS (BI-LSTM - SIMULACION WEB) ===",
        "",
        f"Modelo evaluado:           {MODEL_PATH}",
        f"Clases ({len(actions)}):                {actions}",
        f"Resolucion objetivo:       {CAMERA_WIDTH}x{CAMERA_HEIGHT} @ {TARGET_FPS} FPS",
        f"Umbral / Estabilidad:      {CONFIDENCE_THRESHOLD:.2f} | {MIN_CONSISTENT_FRAMES}/{STABILITY_WINDOW} | Cooldown: {COOLDOWN_SECONDS}s | Mov min: {MIN_NORM_MOTION}",
        f"Fotogramas calentamiento:  {WARMUP_FRAMES}",
        f"Fotogramas medidos:        {len(latency_rows)}",
        "",
        *format_stats_block("Latencia Total por Fotograma (Global, ms)", summarize_ms(all_lat)),
        "",
        *format_stats_block("Ciclo Completo (Holistic + Inferencia Bi-LSTM activa, ms)", summarize_ms(active_lat)),
        "",
        *format_stats_block("Solo Holistic + Preprocesamiento + Dibujo (sin inferencia, ms)", summarize_ms(idle_lat)),
        "",
        *format_stats_block("Desglose: MediaPipe Holistic + Normalizacion (ms)", summarize_ms(mp_lat), show_fps=False),
        "",
        *format_stats_block("Desglose: Inferencia Pura Bi-LSTM (ms)", summarize_ms(inf_only), show_fps=False),
        "",
        "--- Distribucion de Estados ---",
    ]
    for st_name, cnt in sorted(state_counts.items()):
        pct = cnt / len(latency_rows) * 100.0
        report_lines.append(f"  {st_name:<15} {cnt:>5} ({pct:5.1f}%)")

    report_lines.extend([
        "",
        f"Log CSV guardado en:       {LATENCY_CSV_PATH}",
    ])

    report_text = "\n".join(report_lines)
    LATENCY_REPORT_PATH.write_text(report_text + "\n", encoding="utf-8")
    print("\n" + report_text)
    print(f"\nReporte guardado en: {LATENCY_REPORT_PATH}")


if __name__ == "__main__":
    run_web_sim_with_latency()