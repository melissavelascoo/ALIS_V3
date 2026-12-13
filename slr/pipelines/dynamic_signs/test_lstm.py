import sys
import time
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mediapipe as mp
import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score)

from paths import LSTM_MODEL_DIR, LSTM_REPORTS_DIR, LSTM_SPLITS_DIR

# CONFIGURACION (CAMBIA ESTAS DOS LINEAS SI NO USAS CONSOLA)
DEFAULT_VIDEOS_DIR = LSTM_SPLITS_DIR.parent / "test_videos"
DEFAULT_REPORT_PREFIX = "test_external"

# False = mismo criterio estricto que extract_videos.py (< 30 frames -> SIN_PREDICCION)
# True  = remuestrea incluso videos cortos de menos de 30 cuadros
ALLOW_SHORT_VIDEOS = False

CONFIDENCE_THRESHOLD = 0.75
VIDEO_EXTS = {".avi", ".mp4", ".mov", ".mkv", ".wmv", ".m4v"}
SIN_PRED_IDX = -1

# ESQUEMA DE EXTRACCION (IDENTICO A extract_videos.py)
SEQUENCE_LENGTH = 30
MIN_DET_CONF = 0.5
MIN_TRK_CONF = 0.5
MIN_VALID_HAND_RATIO = 0.35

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
EXPECTED_FEATURES = STATIC_FEATURES * 2        # 454

# Pares simetricos (identicos a train.py)
FACE_EXPR_SWAP_PAIRS = (
    (0, 3), (1, 4), (2, 5),
    (6, 8), (7, 9),
    (10, 11),
    (16, 17),
)
BODY_SWAP_PAIRS = (
    (0, 1),
    (2, 3),
    (4, 5),
)

mp_holistic = mp.solutions.holistic

# EXTRACCION DE KEYPOINTS (30 x 454)
def sample_frames_uniform(video_path, target_len=SEQUENCE_LENGTH, allow_short=False):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None, "read_error", "no se pudo abrir"

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        frames.append(frame)
    cap.release()

    n_frames = len(frames)
    if n_frames == 0:
        return None, "read_error", "0 cuadros leidos"

    if n_frames < target_len and not allow_short:
        return None, "too_short", f"{n_frames} cuadros (< {target_len})"

    indices = np.linspace(0, n_frames - 1, num=target_len)
    sampled_idx = np.rint(indices).astype(np.int32)
    return [frames[i] for i in sampled_idx], "ok", f"{n_frames} cuadros"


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


def extract_sequence_from_video(video_path, holistic):
    t0 = time.perf_counter()
    sampled_frames, status, detail = sample_frames_uniform(
        video_path, SEQUENCE_LENGTH, allow_short=ALLOW_SHORT_VIDEOS
    )
    if status != "ok":
        return None, status, detail, (time.perf_counter() - t0) * 1000.0

    holistic.reset()
    last_body_ref = None
    prev_static = None
    frames_kp = []
    frames_with_hands = 0

    for frame in sampled_frames:
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        results = holistic.process(image_rgb)
        image_rgb.flags.writeable = True

        kp, last_body_ref, prev_static, has_hand = extract_keypoints(
            results, frame.shape, last_body_ref, prev_static
        )
        if has_hand:
            frames_with_hands += 1
        frames_kp.append(kp)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    hand_ratio = frames_with_hands / SEQUENCE_LENGTH
    if hand_ratio < MIN_VALID_HAND_RATIO:
        return None, "low_hands", f"manos {hand_ratio:.0%} (< {MIN_VALID_HAND_RATIO:.0%})", elapsed_ms

    seq = np.stack(frames_kp, axis=0).astype(np.float32)
    if seq.shape != (SEQUENCE_LENGTH, EXPECTED_FEATURES) or not np.all(np.isfinite(seq)):
        return None, "read_error", "secuencia invalida (NaN/Inf o forma incorrecta)", elapsed_ms

    return seq, "ok", f"manos {hand_ratio:.0%}", elapsed_ms

# REFLEXION HORIZONTAL (SIMETRIA AMBIDIESTRA)
def recompute_velocity_seq(static_seq):
    vel = np.zeros_like(static_seq, dtype=np.float32)
    vel[1:] = static_seq[1:] - static_seq[:-1]

    curr_pres = static_seq[1:, 223:227] > 0.5
    prev_pres = static_seq[:-1, 223:227] > 0.5

    both_pose = curr_pres[:, 0] & prev_pres[:, 0]
    both_face = curr_pres[:, 1] & prev_pres[:, 1]
    both_left = curr_pres[:, 2] & prev_pres[:, 2]
    both_right = curr_pres[:, 3] & prev_pres[:, 3]
    both_hands = both_left & both_right

    vel[1:, 0:57][~both_face] = 0.0
    vel[1:, 57:81][~both_pose] = 0.0
    vel[1:, 81:150][~both_left] = 0.0
    vel[1:, 150:219][~both_right] = 0.0
    vel[1:, 219:223][~both_hands] = 0.0
    vel[:, 223:227] = 0.0
    return vel


def mirror_sequence(sequence):
    seq_len = sequence.shape[0]
    m = sequence[:, :STATIC_FEATURES].copy()

    m[:, 0] = -m[:, 0]
    face_expr = m[:, 3:57].reshape(seq_len, 18, 3)
    for l_idx, r_idx in FACE_EXPR_SWAP_PAIRS:
        face_expr[:, [l_idx, r_idx]] = face_expr[:, [r_idx, l_idx]]
    face_expr[:, :, 0] = -face_expr[:, :, 0]
    m[:, 3:57] = face_expr.reshape(seq_len, 54)

    body = m[:, 57:81].reshape(seq_len, 6, 4)
    for l_idx, r_idx in BODY_SWAP_PAIRS:
        body[:, [l_idx, r_idx]] = body[:, [r_idx, l_idx]]
    body[:, :, 0] = -body[:, :, 0]
    m[:, 57:81] = body.reshape(seq_len, 24)

    left_hand = m[:, 81:150].copy()
    right_hand = m[:, 150:219].copy()
    left_hand[:, 0::3] = -left_hand[:, 0::3]
    right_hand[:, 0::3] = -right_hand[:, 0::3]
    m[:, 81:150] = right_hand
    m[:, 150:219] = left_hand

    m[:, 220] = -m[:, 220]
    m[:, 221] = -m[:, 221]
    m[:, [225, 226]] = m[:, [226, 225]]

    vel_m = recompute_velocity_seq(m)
    return np.concatenate([m, vel_m], axis=1).astype(np.float32)

# DESCUBRIMIENTO DE VIDEOS, METRICAS Y GRAFICA
def discover_videos(root_dir, actions):
    """
    Acepta:
      - root_dir/<CLASE>/video1.mp4
      - root_dir/<CLASE>/<subcarpeta>/video.mp4
    """
    label_map = {lbl.strip().upper(): idx for idx, lbl in enumerate(actions)}
    items = []
    ignored_dirs = []

    action_dirs = sorted(
        [d for d in root_dir.iterdir() if d.is_dir()],
        key=lambda p: p.name.lower(),
    )

    for action_dir in action_dirs:
        key = action_dir.name.strip().upper()
        if key not in label_map:
            ignored_dirs.append(action_dir.name)
            continue

        label_idx = label_map[key]

        # 1. Videos sueltos dentro de la carpeta de clase
        direct_videos = sorted(
            [p for p in action_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS],
            key=lambda p: p.name.lower(),
        )
        for vpath in direct_videos:
            items.append((vpath, label_idx, f"{action_dir.name}/{vpath.name}"))

        # 2. Videos dentro de subcarpetas (ej. 01/video.mp4)
        subdirs = sorted(
            [d for d in action_dir.iterdir() if d.is_dir()],
            key=lambda p: (0, int(p.name)) if p.name.isdigit() else (1, p.name.lower()),
        )
        for sub in subdirs:
            sub_videos = sorted(
                [p for p in sub.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS],
                key=lambda p: p.name.lower(),
            )
            for vpath in sub_videos:
                items.append((vpath, label_idx, f"{action_dir.name}/{sub.name}/{vpath.name}"))

    return items, ignored_dirs


def evaluate_valid_set(model, X_eval, y_eval, num_classes, present_indices):
    y_cat = tf.keras.utils.to_categorical(y_eval, num_classes=num_classes)
    loss_val, _ = model.evaluate(X_eval, y_cat, verbose=0)

    probs = model.predict(X_eval, verbose=0)
    y_pred = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)

    acc = float(accuracy_score(y_eval, y_pred))
    macro_f1 = float(
        f1_score(y_eval, y_pred, labels=present_indices, average="macro", zero_division=0)
    )
    weighted_f1 = float(
        f1_score(y_eval, y_pred, labels=present_indices, average="weighted", zero_division=0)
    )

    correct_m = y_pred == y_eval
    incorrect_m = ~correct_m
    thr_m = confs >= CONFIDENCE_THRESHOLD

    return {
        "loss": float(loss_val),
        "acc": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "probs": probs,
        "y_pred": y_pred,
        "confs": confs,
        "incorrect_mask": incorrect_m,
        "mean_conf_all": float(np.mean(confs)),
        "mean_conf_ok": float(np.mean(confs[correct_m])) if np.any(correct_m) else 0.0,
        "mean_conf_err": float(np.mean(confs[incorrect_m])) if np.any(incorrect_m) else 0.0,
        "coverage": float(np.mean(thr_m)),
        "thresholded_acc": (
            float(accuracy_score(y_eval[thr_m], y_pred[thr_m])) if np.any(thr_m) else 0.0
        ),
    }


def benchmark_inference_ms(model, sample_seq, warmup=5, runs=30):
    batch = tf.convert_to_tensor(sample_seq[np.newaxis, ...], dtype=tf.float32)
    for _ in range(warmup):
        _ = model(batch, training=False)

    times_ms = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = model(batch, training=False)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=1)), float(np.percentile(arr, 95))


def format_confusion_matrix(matrix, row_labels, col_labels):
    col_w = max(max(len(lbl) for lbl in row_labels + col_labels), 6) + 2
    header = " " * col_w + "".join(f"{lbl:>{col_w}}" for lbl in col_labels)
    rows = [header]
    for lbl, row in zip(row_labels, matrix):
        rows.append(f"{lbl:<{col_w}}" + "".join(f"{int(v):>{col_w}d}" for v in row))
    return "\n".join(rows)


def save_confusion_matrix_plot(cm, row_labels, col_labels, out_path, title):
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(
        cm.astype(np.float64),
        row_sums,
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_sums > 0,
    ) * 100.0

    fig_w = max(8.5, len(col_labels) * 0.95)
    fig_h = max(6.5, len(row_labels) * 0.8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Porcentaje por clase real (%)", fontsize=10)

    ax.set(
        xticks=np.arange(len(col_labels)),
        yticks=np.arange(len(row_labels)),
        xticklabels=col_labels,
        yticklabels=row_labels,
        title=title,
        ylabel="Clase real",
        xlabel="Clase predicha",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            pct = cm_pct[i, j]
            color = "white" if pct >= 55.0 else "black"
            ax.text(j, i, f"{val}\n({pct:.0f}%)", ha="center", va="center", color=color, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(str(out_path), dpi=160)
    plt.close(fig)

# EJECUCION PRINCIPAL
def main():
    videos_dir = Path(sys.argv[1]) if len(sys.argv) >= 2 else DEFAULT_VIDEOS_DIR
    report_prefix = sys.argv[2] if len(sys.argv) >= 3 else DEFAULT_REPORT_PREFIX

    model_path = LSTM_MODEL_DIR / "model.h5"
    labels_path = LSTM_MODEL_DIR / "labels.txt"
    report_path = LSTM_REPORTS_DIR / f"{report_prefix}_report.txt"
    cm_plot_path = LSTM_REPORTS_DIR / f"{report_prefix}_confusion_matrix.png"

    for p in (model_path, labels_path):
        if not p.exists():
            raise FileNotFoundError(f"Falta el archivo requerido del modelo: {p}")

    if not videos_dir.exists():
        raise FileNotFoundError(
            f"No existe la carpeta de videos a evaluar: {videos_dir}\n"
            "Crea subcarpetas con el nombre de cada sena (ej. HOLA, GRACIAS...) "
            "o pasa la ruta por consola: python test.py \"C:\\ruta\\a\\videos\""
        )

    LSTM_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    actions = [
        line.strip()
        for line in labels_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    num_classes = len(actions)

    model = tf.keras.models.load_model(str(model_path))
    if tuple(model.input_shape[1:]) != (SEQUENCE_LENGTH, EXPECTED_FEATURES):
        raise ValueError(
            f"Entrada del modelo {tuple(model.input_shape[1:])} != "
            f"({SEQUENCE_LENGTH}, {EXPECTED_FEATURES})."
        )
    if model.output_shape[-1] != num_classes:
        raise ValueError(
            f"Salidas del modelo ({model.output_shape[-1]}) != clases ({num_classes})."
        )

    video_items, ignored_dirs = discover_videos(videos_dir, actions)
    if not video_items:
        raise RuntimeError(
            f"No se encontraron videos compatibles en {videos_dir} "
            f"para las clases del modelo: {actions}"
        )

    print(f"Evaluando {len(video_items)} videos desde: {videos_dir}")
    if ignored_dirs:
        print(f"[OMITIDAS] Carpetas fuera de labels.txt: {ignored_dirs}")

    X_valid = []
    y_valid = []
    valid_names = []
    valid_global_positions = []
    extract_times_ms = []

    global_true = []
    global_pred = []

    read_errors = []
    too_short_list = []
    low_hands_list = []

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        refine_face_landmarks=False,
        min_detection_confidence=MIN_DET_CONF,
        min_tracking_confidence=MIN_TRK_CONF,
    ) as holistic:
        for i, (vpath, label_idx, rel_name) in enumerate(video_items, 1):
            seq, status, detail, elapsed_ms = extract_sequence_from_video(vpath, holistic)
            print(f"  [{i:>3}/{len(video_items)}] {rel_name} -> {status.upper()} ({detail})")

            if status == "read_error":
                read_errors.append(f"  - [LECTURA] {rel_name}: {detail}")
                continue

            pos = len(global_true)
            global_true.append(label_idx)
            global_pred.append(SIN_PRED_IDX)

            if status == "too_short":
                too_short_list.append(f"  - [CORTO] {rel_name}: {detail}")
            elif status == "low_hands":
                low_hands_list.append(f"  - [SIN_MANOS] {rel_name}: {detail}")
            else:
                X_valid.append(seq)
                y_valid.append(label_idx)
                valid_names.append(rel_name)
                valid_global_positions.append(pos)
                extract_times_ms.append(elapsed_ms)

    n_found = len(video_items)
    n_read_err = len(read_errors)
    n_eval = len(global_true)
    n_valid = len(X_valid)
    n_too_short = len(too_short_list)
    n_low_hands = len(low_hands_list)
    n_sin_pred = n_too_short + n_low_hands

    if n_eval == 0 or n_valid == 0:
        summary = (
            "=== REPORTE DE EVALUACION EXTERNA ALIS (BI-LSTM) ===\n"
            f"Fuente evaluada:            {videos_dir}\n"
            f"Total videos encontrados:   {n_found}\n"
            f"Errores de lectura:         {n_read_err}\n"
            f"Secuencias validas (OK):    {n_valid}\n"
            f"Sin prediccion:             {n_sin_pred} (cortos: {n_too_short}, bajas manos: {n_low_hands})\n"
        )
        print("\n" + summary)
        report_path.write_text(summary, encoding="utf-8")
        return

    global_true_arr = np.asarray(global_true, dtype=np.int32)
    present_indices = sorted(set(global_true))
    present_labels = [actions[i] for i in present_indices]

    X_valid_arr = np.stack(X_valid, axis=0).astype(np.float32)
    y_valid_arr = np.asarray(y_valid, dtype=np.int32)
    present_valid_idx = sorted(set(y_valid))
    present_valid_labels = [actions[i] for i in present_valid_idx]

    X_valid_mir = np.stack([mirror_sequence(seq) for seq in X_valid_arr], axis=0)
    X_valid_both = np.concatenate([X_valid_arr, X_valid_mir], axis=0)
    y_valid_both = np.concatenate([y_valid_arr, y_valid_arr], axis=0)

    res_orig = evaluate_valid_set(model, X_valid_arr, y_valid_arr, num_classes, present_valid_idx)
    res_mir = evaluate_valid_set(model, X_valid_mir, y_valid_arr, num_classes, present_valid_idx)
    res_both = evaluate_valid_set(model, X_valid_both, y_valid_both, num_classes, present_valid_idx)

    # Completar predicciones globales
    for pos, pred_idx in zip(valid_global_positions, res_orig["y_pred"]):
        global_pred[pos] = int(pred_idx)
    global_pred_arr = np.asarray(global_pred, dtype=np.int32)

    global_acc = float(accuracy_score(global_true_arr, global_pred_arr))
    global_macro_f1 = float(
        f1_score(global_true_arr, global_pred_arr, labels=present_indices, average="macro", zero_division=0)
    )
    global_cls_report = classification_report(
        global_true_arr,
        global_pred_arr,
        labels=present_indices,
        target_names=present_labels,
        digits=4,
        zero_division=0,
    )
    valid_cls_report = classification_report(
        y_valid_arr,
        res_orig["y_pred"],
        labels=present_valid_idx,
        target_names=present_valid_labels,
        digits=4,
        zero_division=0,
    )

    # Matrices de confusion
    col_indices = list(range(num_classes)) + ([SIN_PRED_IDX] if n_sin_pred > 0 else [])
    col_labels = actions + (["SIN_PRED"] if n_sin_pred > 0 else [])
    cm_global = confusion_matrix(global_true_arr, global_pred_arr, labels=col_indices)[present_indices, :]
    cm_text = format_confusion_matrix(cm_global, present_labels, col_labels)

    save_confusion_matrix_plot(
        cm_global,
        present_labels,
        col_labels,
        cm_plot_path,
        title=f"Matriz de Confusion Externa - Bi-LSTM ({report_prefix}, n = {n_eval})",
    )

    # Latencias
    ext_arr = np.asarray(extract_times_ms, dtype=np.float64)
    ext_mean = float(np.mean(ext_arr))
    ext_std = float(np.std(ext_arr, ddof=1)) if len(ext_arr) > 1 else 0.0
    inf_mean, inf_std, inf_p95 = benchmark_inference_ms(model, X_valid_arr[0])

    # Detalle de errores sobre videos validos (original)
    misclassified_lines = []
    for idx in np.where(res_orig["incorrect_mask"])[0]:
        true_lbl = actions[y_valid_arr[idx]]
        pred_lbl = actions[res_orig["y_pred"][idx]]
        conf_val = res_orig["confs"][idx]
        true_prob = res_orig["probs"][idx, y_valid_arr[idx]]
        misclassified_lines.append(
            f"  - [ERROR] {valid_names[idx]} | Real: {true_lbl} -> "
            f"Pred: {pred_lbl} (conf: {conf_val:.4f}, prob_real: {true_prob:.4f})"
        )

    discarded_block = "\n".join(read_errors + too_short_list + low_hands_list) or "  Ninguno."
    errors_block = "\n".join(misclassified_lines) or "  Ningun error en secuencias validas."
    ignored_line = str(ignored_dirs) if ignored_dirs else "Ninguna"

    report_text = "\n".join([
        "=== REPORTE DE EVALUACION EXTERNA ALIS (BI-LSTM) ===",
        "",
        "Modo de evaluacion:         VIDEOS (end-to-end con MediaPipe Holistic)",
        f"Fuente evaluada:            {videos_dir}",
        f"Modelo evaluado:            {model_path}",
        f"Clases evaluadas:           {len(present_indices)} / {num_classes} {present_labels}",
        f"Carpetas omitidas:          {ignored_line}",
        f"Permitir videos < 30 fr.:   {ALLOW_SHORT_VIDEOS}",
        f"Total videos encontrados:   {n_found}",
        f"Errores de lectura:         {n_read_err}",
        f"Total evaluados (leidos):   {n_eval}",
        f"Secuencias validas (OK):    {n_valid} ({n_valid / n_eval * 100:.2f}%)",
        f"Sin prediccion:             {n_sin_pred} ({n_sin_pred / n_eval * 100:.2f}%) "
        f"[<30 frames: {n_too_short} | baja deteccion manos: {n_low_hands}]",
        "",
        "--- Metricas Globales (incluye SIN_PREDICCION como fallo) ---",
        f"Exactitud global:           {global_acc:.4f} ({global_acc * 100:.2f}%)",
        f"Macro F1 global:            {global_macro_f1:.4f}",
        "",
        "--- Metricas sobre Secuencias Validas (Original) ---",
        f"Test Loss:                  {res_orig['loss']:.4f}",
        f"Test Accuracy:              {res_orig['acc']:.4f} ({res_orig['acc'] * 100:.2f}%)",
        f"Test Macro F1:              {res_orig['macro_f1']:.4f}",
        f"Test Weighted F1:           {res_orig['weighted_f1']:.4f}",
        "",
        "--- Verificacion de Simetria Ambidiestra (Secuencias Validas) ---",
        f"Original  ({len(X_valid_arr):>3}) -> Acc: {res_orig['acc'] * 100:6.2f}% | Loss: {res_orig['loss']:.4f} | Macro F1: {res_orig['macro_f1']:.4f}",
        f"Espejo    ({len(X_valid_mir):>3}) -> Acc: {res_mir['acc'] * 100:6.2f}% | Loss: {res_mir['loss']:.4f} | Macro F1: {res_mir['macro_f1']:.4f}",
        f"Combinado ({len(X_valid_both):>3}) -> Acc: {res_both['acc'] * 100:6.2f}% | Loss: {res_both['loss']:.4f} | Macro F1: {res_both['macro_f1']:.4f}",
        "",
        "--- Analisis de Confianza (Secuencias Validas, Original) ---",
        f"Confianza media global:     {res_orig['mean_conf_all']:.4f}",
        f"Confianza media aciertos:   {res_orig['mean_conf_ok']:.4f}",
        f"Confianza media errores:    {res_orig['mean_conf_err']:.4f}",
        f"Con umbral >= {CONFIDENCE_THRESHOLD:.2f}:         Acc = {res_orig['thresholded_acc'] * 100:.2f}% "
        f"(cobertura: {res_orig['coverage'] * 100:.1f}%)",
        "",
        "--- Tiempos de Procesamiento ---",
        f"Extraccion MediaPipe/video: {ext_mean:.1f} ms +/- {ext_std:.1f} ms",
        f"Inferencia Bi-LSTM (1 seq): {inf_mean:.2f} ms +/- {inf_std:.2f} ms (P95: {inf_p95:.2f} ms)",
        "",
        "--- Reporte por Clase (Global, incluye SIN_PREDICCION) ---",
        global_cls_report,
        "--- Reporte por Clase (Solo Secuencias Validas, Original) ---",
        valid_cls_report,
        "--- Matriz de Confusion Global (Filas: Real | Columnas: Predicho) ---",
        cm_text,
        "",
        f"--- Detalle de Videos Fallidos ({len(misclassified_lines)}) ---",
        errors_block,
        "",
        f"--- Detalle de Videos Descartados / Sin Prediccion ({n_read_err + n_sin_pred}) ---",
        discarded_block,
        "",
        f"Matriz PNG guardada en:     {cm_plot_path}",
    ])

    print("\n" + report_text)
    report_path.write_text(report_text, encoding="utf-8")
    print(f"\nReporte guardado en: {report_path}")


if __name__ == "__main__":
    main()