"""Extracción y normalización de landmarks para MLP (63) y LSTM (454)."""
from __future__ import annotations

import numpy as np

from app.core.config import LSTM_NUM_FEATURES, LSTM_SEQUENCE_LENGTH, MLP_NUM_FEATURES

# CONSTANTES: DYNAMIC LSTM (454 CARACTERISTICAS)
NOSE_INDEX = 1
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263

FACE_EXPR_INDICES = (
    70, 105, 107,
    300, 334, 336,
    159, 145,
    386, 374,
    61, 291, 13, 14, 0, 17, 78, 308,
)

FACE_FEATURES = 3 + len(FACE_EXPR_INDICES) * 3  # 57
BODY_INDICES = (11, 12, 13, 14, 15, 16)
BODY_FEATURES = len(BODY_INDICES) * 4          # 24
HAND_FEATURES = 21 * 3 + 3 + 3                 # 69
INTER_HAND_FEATURES = 4                        # 4
PRESENCE_FEATURES = 4                          # 4
STATIC_FEATURES = (
    FACE_FEATURES + BODY_FEATURES + HAND_FEATURES * 2 + INTER_HAND_FEATURES + PRESENCE_FEATURES
)  # 227

_DYNAMIC_BLOCKS = (
    (0, 57, (224,)),            # Rostro
    (57, 81, (223,)),           # Pose superior
    (81, 150, (225,)),          # Mano izquierda
    (150, 219, (226,)),         # Mano derecha
    (219, 223, (225, 226)),     # Relación inter-manos
)


def calculate_dynamic_frame_motion(keypoints: np.ndarray) -> float:
    """Calcula movimiento de manos en un frame con el mismo criterio del LSTM."""
    features = np.asarray(keypoints, dtype=np.float32).reshape(-1)
    if features.size != LSTM_NUM_FEATURES:
        raise ValueError(
            f"Se esperaban ({LSTM_NUM_FEATURES},) características dinámicas."
        )
    velocity = features[STATIC_FEATURES:]
    left_motion = float(np.mean(np.abs(velocity[81:150])))
    right_motion = float(np.mean(np.abs(velocity[150:219])))
    return max(left_motion, right_motion)


def landmarks_to_pixels(landmarks, width: int, height: int) -> np.ndarray:
    return np.array(
        [[lm.x * width, lm.y * height, lm.z * width] for lm in landmarks.landmark],
        dtype=np.float32,
    )


def get_hand_palm_anchor(hand_lms) -> tuple[float, float] | None:
    """Centro normalizado [0, 1] de la palma (punto medio entre muñeca y nudillo medio)."""
    if hand_lms is None:
        return None
    wrist = hand_lms.landmark[0]
    middle_mcp = hand_lms.landmark[9]
    x = float((wrist.x + middle_mcp.x) * 0.5)
    y = float((wrist.y + middle_mcp.y) * 0.5)
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    return x, y


def is_hand_in_signing_zone(
    hand_lms,
    pose_landmarks=None,
    width: int = 0,
    height: int = 0,
    zone: str = "static",
    last_body_ref=None,
) -> bool:
    """
    Valida que la palma esté dentro de la zona activa de señado.
    - 'static': franja aproximada entre hombro y cuello/rostro.
    - 'dynamic': franja más amplia (pecho medio hasta encima de la cabeza).
    Si no hay hombros visibles, aplica una franja vertical de respaldo en el encuadre.
    """
    anchor = get_hand_palm_anchor(hand_lms)
    if anchor is None:
        return False

    palm_x_norm, palm_y_norm = anchor
    if not (0.06 <= palm_x_norm <= 0.94):
        return False

    sh_y = None
    sh_w = None
    nose_y = None

    if pose_landmarks is not None and width > 0 and height > 0:
        plm = pose_landmarks.landmark
        if plm[0].visibility >= 0.3:
            nose_y = float(plm[0].y * height)
        if plm[11].visibility >= 0.3 and plm[12].visibility >= 0.3:
            l_sh = np.array([plm[11].x * width, plm[11].y * height], dtype=np.float32)
            r_sh = np.array([plm[12].x * width, plm[12].y * height], dtype=np.float32)
            cand_w = float(np.linalg.norm(l_sh - r_sh))
            if cand_w >= 1e-3:
                sh_y = float((l_sh[1] + r_sh[1]) * 0.5)
                sh_w = cand_w

    if (sh_y is None or sh_w is None) and last_body_ref is not None and height > 0:
        sh_center, ref_w = last_body_ref
        if ref_w >= 1e-3:
            sh_y = float(sh_center[1])
            sh_w = float(ref_w)

    if sh_y is not None and sh_w is not None and height > 0:
        ref_nose_y = nose_y if nose_y is not None else (sh_y - 0.65 * sh_w)
        palm_y = palm_y_norm * height
        if zone == "static":
            y_min = ref_nose_y + 0.05 * sh_w
            y_max = min(sh_y + 0.18 * sh_w, height * 0.85)
        else:
            y_min = ref_nose_y - 0.65 * sh_w
            y_max = min(sh_y + 0.60 * sh_w, height * 0.92)
        return y_min <= palm_y <= y_max

    if zone == "static":
        return 0.12 <= palm_y_norm <= 0.66
    return 0.04 <= palm_y_norm <= 0.88

# EXTRACCION ESTATICA (63 CARACTERISTICAS)
def extract_static_features_from_landmarks(
    hand_lms,
    width: int = 0,
    height: int = 0,
    use_pixel_space: bool = False,
) -> tuple[np.ndarray | None, str]:
    """
    Normaliza 21 landmarks de mano al vector de 63 coordenadas del MLP.
    Por defecto usa [lm.x, lm.y, lm.z] para mantener paridad exacta con
    extract_landmarks.py y sim_web_latencia.py.
    """
    if hand_lms is None:
        return None, "no_hand"

    if use_pixel_space and width > 0 and height > 0:
        pts = landmarks_to_pixels(hand_lms, width, height)
    else:
        pts = np.array(
            [[lm.x, lm.y, lm.z] for lm in hand_lms.landmark],
            dtype=np.float32,
        )

    if pts.shape != (21, 3) or not np.all(np.isfinite(pts)):
        return None, "invalid_frame"

    local_pts = pts - pts[0]
    scale = float(np.max(np.linalg.norm(local_pts, axis=1)))
    if not np.isfinite(scale) or scale < 1e-4:
        return None, "invalid_frame"

    features = (local_pts / scale).flatten().astype(np.float32)
    if features.shape != (MLP_NUM_FEATURES,) or not np.all(np.isfinite(features)):
        return None, "invalid_frame"

    return features, "ready"


def extract_static_features(
    results,
    width: int = 0,
    height: int = 0,
    use_pixel_space: bool = False,
) -> tuple[np.ndarray | None, str]:
    """Extrae las 63 coordenadas normalizadas desde MediaPipe Hands."""
    if not results.multi_hand_landmarks:
        return None, "no_hand"
    return extract_static_features_from_landmarks(
        results.multi_hand_landmarks[0],
        width=width,
        height=height,
        use_pixel_space=use_pixel_space,
    )

# EXTRACCION DINAMICA (454 CARACTERISTICAS) Y REMUESTREO
def recompute_velocity_seq(static_seq: np.ndarray) -> np.ndarray:
    """Recalcula velocidades cuadro a cuadro respetando banderas de presencia."""
    vel = np.zeros_like(static_seq, dtype=np.float32)
    if len(static_seq) < 2:
        return vel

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


def resample_dynamic_sequence(
    static_frames,
    timestamps=None,
    target_len: int = LSTM_SEQUENCE_LENGTH,
) -> np.ndarray:
    """
    Remuestrea una ventana variable de vectores estáticos (N, 227) a (target_len, 454)
    uniformemente en el tiempo, evitando interpolar bloques ausentes hacia cero y
    recalculando las velocidades a la escala de 30 cuadros del entrenamiento.
    """
    static_arr = np.asarray(static_frames, dtype=np.float32)
    if static_arr.ndim != 2 or static_arr.shape[1] != STATIC_FEATURES:
        raise ValueError(f"Se esperaba forma (N, {STATIC_FEATURES}) para remuestrear.")

    n = len(static_arr)
    if n == 0:
        raise ValueError("No hay cuadros para remuestrear.")
    if n == 1:
        out = np.repeat(static_arr, target_len, axis=0)
        return np.concatenate([out, np.zeros_like(out)], axis=1).astype(np.float32)

    if timestamps is not None and len(timestamps) == n and float(timestamps[-1]) > float(timestamps[0]):
        ts = np.asarray(timestamps, dtype=np.float64)
        target_ts = np.linspace(ts[0], ts[-1], num=target_len)
    else:
        if n == target_len:
            vel = recompute_velocity_seq(static_arr)
            return np.concatenate([static_arr, vel], axis=1).astype(np.float32)
        ts = np.arange(n, dtype=np.float64)
        target_ts = np.linspace(0.0, float(n - 1), num=target_len)

    out = np.zeros((target_len, STATIC_FEATURES), dtype=np.float32)
    for k, t_val in enumerate(target_ts):
        hi = int(np.searchsorted(ts, t_val, side="right"))
        hi = min(max(hi, 1), n - 1)
        lo = hi - 1
        span = ts[hi] - ts[lo]
        alpha = float((t_val - ts[lo]) / span) if span > 1e-9 else 0.0
        nearest = lo if alpha < 0.5 else hi

        for start, end, pres_cols in _DYNAMIC_BLOCKS:
            both_ok = all(
                static_arr[lo, p] > 0.5 and static_arr[hi, p] > 0.5
                for p in pres_cols
            )
            if both_ok:
                out[k, start:end] = (1.0 - alpha) * static_arr[lo, start:end] + alpha * static_arr[hi, start:end]
            else:
                out[k, start:end] = static_arr[nearest, start:end]

        for p in (223, 224, 225, 226):
            if static_arr[lo, p] > 0.5 and static_arr[hi, p] > 0.5:
                out[k, p] = 1.0
            else:
                out[k, p] = static_arr[nearest, p]

    vel = recompute_velocity_seq(out)
    return np.concatenate([out, vel], axis=1).astype(np.float32)


def _extract_body_pose(results, width: int, height: int, last_body_ref):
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


def _extract_face_mesh(results, width: int, height: int, body_reference, pose_nose):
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


def _extract_holistic_hand(hand_landmarks, width: int, height: int, body_reference, nose_pt):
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


def _compute_velocity(curr_static: np.ndarray, prev_static: np.ndarray | None) -> np.ndarray:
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


def extract_dynamic_features(
    results,
    width: int,
    height: int,
    last_body_ref,
    prev_static: np.ndarray | None,
) -> tuple[np.ndarray, object, np.ndarray, bool]:
    """Extrae el vector de 454 características desde MediaPipe Holistic."""
    body_features, body_reference, pose_present, pose_nose = _extract_body_pose(
        results, width, height, last_body_ref
    )
    face_features, face_present, nose_pt = _extract_face_mesh(
        results, width, height, body_reference, pose_nose
    )
    left_hand, left_present, left_wrist = _extract_holistic_hand(
        results.left_hand_landmarks, width, height, body_reference, nose_pt
    )
    right_hand, right_present, right_wrist = _extract_holistic_hand(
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

    velocity_vec = _compute_velocity(static_vec, prev_static)
    keypoints = np.concatenate([static_vec, velocity_vec]).astype(np.float32)

    if keypoints.shape != (LSTM_NUM_FEATURES,) or not np.all(np.isfinite(keypoints)):
        raise ValueError(f"Se esperaban ({LSTM_NUM_FEATURES},) características válidas.")

    has_hand = (left_present > 0.5) or (right_present > 0.5)
    return keypoints, body_reference, static_vec, has_hand