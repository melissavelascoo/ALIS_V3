"""Clasificación modular con MLP (estático) y Bi-LSTM (dinámico)."""
from __future__ import annotations

import json
import re
import threading
import time
from collections import Counter, deque
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf

from app.core.config import (
    CONFIDENCE_THRESHOLD,
    LSTM_LABELS_PATH,
    LSTM_MODEL_PATH,
    LSTM_NUM_FEATURES,
    LSTM_SEQUENCE_LENGTH,
    MIN_DET_CONF,
    MIN_TRK_CONF,
    MLP_CONFIDENCE_THRESHOLD,
    MLP_LABELS_PATH,
    MLP_MODEL_PATH,
    MLP_NUM_FEATURES,
)
from app.services.hand_processing import (
    STATIC_FEATURES,
    calculate_dynamic_frame_motion,
    extract_dynamic_features,
    extract_static_features_from_landmarks,
    get_hand_palm_anchor,
    is_hand_in_signing_zone,
    resample_dynamic_sequence,
)

# --- Estabilización MLP estático ---
USE_POSE_ZONE_IN_STATIC = True       # Usa hombros/cuello de Holistic también en modo 'static'
STATIC_SMOOTHING_WINDOW = 5          # Exige llenar los 5 cuadros antes de confirmar
STATIC_MIN_CONSISTENT_FRAMES = 4     # Mínimo 4 de 5 cuadros coincidiendo en la misma letra
STATIC_MIN_MARGIN = 0.20             # Diferencia mínima entre 1.ª y 2.ª probabilidad
STATIC_MAX_HAND_SPEED = 0.12         # Velocidad máx. de palma (fracción de encuadre/segundo)

# --- Estabilización Bi-LSTM dinámico ---
MIN_DYNAMIC_FRAMES = 10              # Mínimo de cuadros reales antes de remuestrear a 30
MIN_DYNAMIC_DURATION = 0.75          # Segundos mínimos para cubrir una seña corta (ej. GRACIAS)
DYNAMIC_WINDOW_SECONDS = 1.60        # Ventana deslizante en tiempo real (~1 pasada)
MIN_DYNAMIC_HAND_RATIO = 0.35
MIN_NORM_MOTION = 0.014              # Movimiento mínimo en la ventana remuestreada (escala 30 FPS)
MOVING_FRAME_THRESHOLD = 0.015       # Movimiento por cuadro normalizado a 30 FPS
WRIST_MOVING_SPEED = 0.25            # Velocidad 2D de muñeca (anchos de hombro/s)
MAX_NO_HAND_FRAMES = 5               # Tolerancia breve ante desenfoque rápido
DYNAMIC_THRESHOLD = CONFIDENCE_THRESHOLD
DYNAMIC_MIN_MARGIN = 0.20
STABILITY_WINDOW = 5
MIN_CONSISTENT_FRAMES = 3
DYNAMIC_FAST_CONSISTENT_FRAMES = 2   # Confirmación en 2 votos cuando la certeza es muy alta
DYNAMIC_FAST_CONFIDENCE = 0.88
DYNAMIC_ENTRY_IGNORE_FRAMES = 2      # Ignora el arranque brusco al subir la mano
COOLDOWN_SECONDS = 1.2

# --- Controles extra para modo híbrido ('auto' / 'both') ---
AUTO_DYNAMIC_THRESHOLD = 0.82
AUTO_DYNAMIC_MIN_MARGIN = 0.28
AUTO_ENTRY_IGNORE_FRAMES = 3
AUTO_STATIC_HOLD_FRAMES = 4          # Cuadros quietos seguidos antes de habilitar el MLP
AUTO_DYNAMIC_STALE_FRAMES = 4        # Cuadros quietos para descartar votos dinámicos viejos


def read_labels(labels_path) -> list[str]:
    content = labels_path.read_text(encoding="utf-8-sig").strip()
    if not content:
        raise ValueError(f"{labels_path.name} está vacío.")

    if content.startswith("["):
        parsed = json.loads(content)
        if not isinstance(parsed, list):
            raise ValueError(f"Formato JSON inválido en {labels_path.name}.")
        labels = [str(item).strip().upper() for item in parsed if str(item).strip()]
    else:
        labels = []
        for raw in content.splitlines():
            line = raw.strip()
            if not line:
                continue
            match = re.match(r"^\d+\s+(.+)$", line)
            labels.append((match.group(1) if match else line).strip().upper())

    if not labels:
        raise ValueError(f"{labels_path.name} está vacío.")
    if len(labels) != len(set(labels)):
        raise ValueError(f"{labels_path.name} contiene etiquetas repetidas.")
    return labels


def _top2_margin(scores: np.ndarray) -> float:
    if scores.size < 2:
        return float(scores[0]) if scores.size == 1 else 0.0
    part = np.partition(scores, -2)
    return float(part[-1] - part[-2])


def _calculate_normalized_motion(sequence_arr: np.ndarray) -> float:
    """Promedio de velocidad absoluta solo en cuadros consecutivos con mano activa."""
    arr = np.asarray(sequence_arr, dtype=np.float32)
    if len(arr) < 2:
        return 0.0
    vel = arr[1:, STATIC_FEATURES:]
    left_active = (arr[1:, 225] > 0.5) & (arr[:-1, 225] > 0.5)
    right_active = (arr[1:, 226] > 0.5) & (arr[:-1, 226] > 0.5)

    motions = []
    if np.any(left_active):
        motions.append(float(np.mean(np.abs(vel[left_active, 81:150]))))
    if np.any(right_active):
        motions.append(float(np.mean(np.abs(vel[right_active, 150:219]))))
    return max(motions) if motions else 0.0


def _calculate_wrist_speed_xy(keypoints: np.ndarray, dt: float) -> float:
    """Velocidad 2D de muñeca (anchos de hombro/s) para señas de mano rígida como HOLA."""
    vel = keypoints[STATIC_FEATURES:]
    safe_dt = max(dt, 1.0 / 60.0)
    left_speed = float(np.linalg.norm(vel[144:146])) / safe_dt if keypoints[225] > 0.5 else 0.0
    right_speed = float(np.linalg.norm(vel[213:215])) / safe_dt if keypoints[226] > 0.5 else 0.0
    return max(left_speed, right_speed)


def _pick_static_hand(holistic_results, pose_landmarks, width: int, height: int, last_body_ref=None):
    """Elige primero la mano que esté dentro de la zona hombro-cuello."""
    candidates = [
        lms
        for lms in (holistic_results.right_hand_landmarks, holistic_results.left_hand_landmarks)
        if lms is not None
    ]
    if not candidates:
        return None
    for lms in candidates:
        if is_hand_in_signing_zone(
            lms,
            pose_landmarks=pose_landmarks,
            width=width,
            height=height,
            zone="static",
            last_body_ref=last_body_ref,
        ):
            return lms
    return candidates[0]


def _any_hand_in_dynamic_zone(holistic_results, width: int, height: int, last_body_ref=None) -> bool:
    for lms in (holistic_results.right_hand_landmarks, holistic_results.left_hand_landmarks):
        if lms is not None and is_hand_in_signing_zone(
            lms,
            pose_landmarks=holistic_results.pose_landmarks,
            width=width,
            height=height,
            zone="dynamic",
            last_body_ref=last_body_ref,
        ):
            return True
    return False


def _dynamic_has_priority(result: dict[str, Any]) -> bool:
    """Prioriza el Bi-LSTM si confirmó, está en cooldown, entrando o en movimiento activo."""
    return (
        result.get("accepted") is True
        or result.get("activity") == "moving"
        or result.get("state") in {"cooldown", "recognized", "entering"}
    )


def _prepare_static_vector(features: Any, expected_dim: int) -> np.ndarray | None:
    if features is None:
        return None
    arr = np.asarray(features, dtype=np.float32).reshape(-1)
    if arr.size < expected_dim:
        raise ValueError(
            f"Se obtuvieron {arr.size} características estáticas y se esperaban {expected_dim}."
        )
    if arr.size > expected_dim:
        arr = arr[:expected_dim]
    return arr.reshape(1, expected_dim)


def _make_predict_fn(model):
    @tf.function(reduce_retracing=True)
    def _fn(x_tensor):
        return model(x_tensor, training=False)

    return _fn


class RecognitionService:
    def __init__(self):
        self._guard = threading.RLock()
        self._hands: Any | None = None
        self._holistic: Any | None = None

        self._static_model: Any | None = None
        self._static_predict_fn: Any | None = None
        self._static_labels: list[str] = []
        self._static_error: str | None = "Modelo estático pendiente de conectar."
        self._static_fingerprint: tuple | None = None
        self._static_predictions: deque[np.ndarray] = deque(maxlen=STATIC_SMOOTHING_WINDOW)
        self._prev_static_anchor: tuple[float, float, float] | None = None

        self._dynamic_model: Any | None = None
        self._dynamic_predict_fn: Any | None = None
        self._dynamic_labels: list[str] = []
        self._dynamic_error: str | None = "Modelo dinámico pendiente de conectar."
        self._dynamic_fingerprint: tuple | None = None

        self._seq_buffer: deque[np.ndarray] = deque(maxlen=LSTM_SEQUENCE_LENGTH)
        self._static_seq_buffer: deque[np.ndarray] = deque(maxlen=LSTM_SEQUENCE_LENGTH)
        self._time_buffer: deque[float] = deque(maxlen=LSTM_SEQUENCE_LENGTH)
        self._hand_buffer: deque[int] = deque(maxlen=LSTM_SEQUENCE_LENGTH)
        self._dyn_predictions: deque[tuple[int, float, float]] = deque(maxlen=STABILITY_WINDOW)
        self._last_body_ref: Any = None
        self._prev_static: np.ndarray | None = None
        self._prev_dynamic_time: float | None = None
        self._no_hand_frames: int = 0
        self._entry_frames: int = 0
        self._stable_frames: int = 0
        self._cooldown_until: float = 0.0
        self._last_dynamic_confirmed: tuple[str, float, float] | None = None
        self._last_timing: dict[str, float] = {
            "decode_ms": 0.0,
            "mediapipe_ms": 0.0,
            "inference_ms": 0.0,
            "server_ms": 0.0,
        }

    def _ensure_static_model(self):
        paths = (MLP_MODEL_PATH, MLP_LABELS_PATH)
        fingerprint = tuple(
            (p.is_file(), p.stat().st_mtime_ns if p.is_file() else None) for p in paths
        )
        if fingerprint == self._static_fingerprint:
            return
        self._static_fingerprint = fingerprint
        self._clear_static_state()
        self._static_model = None
        self._static_predict_fn = None
        self._static_labels = []
        self._static_error = None

        if not MLP_MODEL_PATH.is_file() or not MLP_LABELS_PATH.is_file():
            self._static_error = "Faltan model.h5 o labels.txt en static_signs."
            return
        try:
            labels = read_labels(MLP_LABELS_PATH)
            model = tf.keras.models.load_model(str(MLP_MODEL_PATH), compile=False)
            if tuple(model.input_shape[1:]) != (MLP_NUM_FEATURES,):
                raise ValueError(
                    f"Entrada no compatible: {model.input_shape}. Se esperaba ({MLP_NUM_FEATURES},)."
                )
            if int(model.output_shape[-1]) != len(labels):
                raise ValueError(
                    f"El modelo tiene {model.output_shape[-1]} salidas pero {len(labels)} etiquetas."
                )
            if self._hands is None:
                self._hands = mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=1,
                    model_complexity=1,
                    min_detection_confidence=MIN_DET_CONF,
                    min_tracking_confidence=MIN_TRK_CONF,
                )
            predict_fn = _make_predict_fn(model)
            _ = predict_fn(tf.zeros((1, MLP_NUM_FEATURES), dtype=np.float32))
            self._static_model = model
            self._static_predict_fn = predict_fn
            self._static_labels = labels
        except Exception as exc:
            self._static_error = f"{type(exc).__name__}: {exc}"

    def _ensure_dynamic_model(self):
        paths = (LSTM_MODEL_PATH, LSTM_LABELS_PATH)
        fingerprint = tuple(
            (p.is_file(), p.stat().st_mtime_ns if p.is_file() else None) for p in paths
        )
        if fingerprint == self._dynamic_fingerprint:
            return
        self._dynamic_fingerprint = fingerprint
        self._reset_dynamic_all()
        self._dynamic_model = None
        self._dynamic_predict_fn = None
        self._dynamic_labels = []
        self._dynamic_error = None

        if not LSTM_MODEL_PATH.is_file() or not LSTM_LABELS_PATH.is_file():
            self._dynamic_error = "Faltan model.h5 o labels.txt en dynamic_signs."
            return
        try:
            labels = read_labels(LSTM_LABELS_PATH)
            model = tf.keras.models.load_model(str(LSTM_MODEL_PATH), compile=False)
            if tuple(model.input_shape[1:]) != (LSTM_SEQUENCE_LENGTH, LSTM_NUM_FEATURES):
                raise ValueError(
                    f"Entrada no compatible: {model.input_shape}. "
                    f"Se esperaba ({LSTM_SEQUENCE_LENGTH}, {LSTM_NUM_FEATURES})."
                )
            if int(model.output_shape[-1]) != len(labels):
                raise ValueError(
                    f"El modelo tiene {model.output_shape[-1]} salidas pero {len(labels)} etiquetas."
                )
            if self._holistic is None:
                self._holistic = mp.solutions.holistic.Holistic(
                    static_image_mode=False,
                    model_complexity=1,
                    smooth_landmarks=True,
                    enable_segmentation=False,
                    refine_face_landmarks=False,
                    min_detection_confidence=MIN_DET_CONF,
                    min_tracking_confidence=MIN_TRK_CONF,
                )
            predict_fn = _make_predict_fn(model)
            _ = predict_fn(
                tf.zeros((1, LSTM_SEQUENCE_LENGTH, LSTM_NUM_FEATURES), dtype=np.float32)
            )
            self._dynamic_model = model
            self._dynamic_predict_fn = predict_fn
            self._dynamic_labels = labels
        except Exception as exc:
            self._dynamic_error = f"{type(exc).__name__}: {exc}"

    def _clear_static_state(self):
        self._static_predictions.clear()
        self._prev_static_anchor = None

    def _clear_dynamic_window(self):
        self._seq_buffer.clear()
        self._static_seq_buffer.clear()
        self._time_buffer.clear()
        self._hand_buffer.clear()
        self._dyn_predictions.clear()
        self._prev_static = None
        self._prev_dynamic_time = None
        self._no_hand_frames = 0
        self._entry_frames = 0
        self._stable_frames = 0

    def _reset_dynamic_all(self):
        self._clear_dynamic_window()
        self._last_body_ref = None
        self._cooldown_until = 0.0
        self._last_dynamic_confirmed = None
        if self._holistic is not None:
            self._holistic.reset()

    def reset(self) -> dict:
        with self._guard:
            self._clear_static_state()
            self._reset_dynamic_all()
            return {"status": "ok"}

    def runtime_config(self) -> dict[str, Any]:
        return {
            "mlp_threshold": MLP_CONFIDENCE_THRESHOLD,
            "static_window": STATIC_SMOOTHING_WINDOW,
            "static_min_consistent": STATIC_MIN_CONSISTENT_FRAMES,
            "static_min_margin": STATIC_MIN_MARGIN,
            "static_max_hand_speed": STATIC_MAX_HAND_SPEED,
            "use_pose_zone_in_static": USE_POSE_ZONE_IN_STATIC,
            "dynamic_threshold": DYNAMIC_THRESHOLD,
            "dynamic_min_margin": DYNAMIC_MIN_MARGIN,
            "min_dynamic_frames": MIN_DYNAMIC_FRAMES,
            "min_dynamic_duration_s": MIN_DYNAMIC_DURATION,
            "dynamic_window_s": DYNAMIC_WINDOW_SECONDS,
            "min_norm_motion": MIN_NORM_MOTION,
            "moving_frame_threshold": MOVING_FRAME_THRESHOLD,
            "wrist_moving_speed": WRIST_MOVING_SPEED,
            "cooldown_s": COOLDOWN_SECONDS,
            "auto_dynamic_threshold": AUTO_DYNAMIC_THRESHOLD,
            "auto_dynamic_min_margin": AUTO_DYNAMIC_MIN_MARGIN,
            "auto_static_hold_frames": AUTO_STATIC_HOLD_FRAMES,
        }

    def status(self) -> dict:
        with self._guard:
            self._ensure_static_model()
            self._ensure_dynamic_model()
            static_ok = self._static_model is not None
            dynamic_ok = self._dynamic_model is not None
            loaded_models = [
                name for name, loaded in (("static", static_ok), ("dynamic", dynamic_ok))
                if loaded
            ]
            combined_classes = list(
                dict.fromkeys(list(self._static_labels) + list(self._dynamic_labels))
            )
            return {
                "loaded": static_ok or dynamic_ok,
                "models_loaded": loaded_models,
                "message": (
                    "Reconocimiento disponible."
                    if loaded_models
                    else (self._static_error or self._dynamic_error)
                ),
                "classes": combined_classes,
                "model_filename": (
                    MLP_MODEL_PATH.name
                    if static_ok
                    else (LSTM_MODEL_PATH.name if dynamic_ok else None)
                ),
                "model_filenames": {
                    "static": MLP_MODEL_PATH.name if static_ok else None,
                    "dynamic": LSTM_MODEL_PATH.name if dynamic_ok else None,
                },
                "confidence_threshold": CONFIDENCE_THRESHOLD,
                "static": {
                    "loaded": static_ok,
                    "message": "Reconocimiento estático disponible." if static_ok else self._static_error,
                    "classes": list(self._static_labels),
                    "model_filename": MLP_MODEL_PATH.name if static_ok else None,
                    "confidence_threshold": MLP_CONFIDENCE_THRESHOLD,
                },
                "dynamic": {
                    "loaded": dynamic_ok,
                    "message": "Reconocimiento dinámico disponible." if dynamic_ok else self._dynamic_error,
                    "classes": list(self._dynamic_labels),
                    "model_filename": LSTM_MODEL_PATH.name if dynamic_ok else None,
                    "sequence_length": LSTM_SEQUENCE_LENGTH,
                    "confidence_threshold": DYNAMIC_THRESHOLD,
                },
            }

    def _score_static_features(
        self,
        raw_features: Any,
        state: str,
        hand_anchor: list[float] | None = None,
    ) -> dict[str, Any]:
        model_input = _prepare_static_vector(raw_features, MLP_NUM_FEATURES)
        if model_input is None:
            self._static_predictions.clear()
            return {
                "source": "static",
                "accepted": False,
                "label": None,
                "confidence": 0.0,
                "state": state,
                "zone_ok": True,
                "hand_anchor": hand_anchor,
                "predictions": {},
            }

        x_tensor = tf.convert_to_tensor(model_input, dtype=tf.float32)
        t_inf = time.perf_counter()
        raw_scores = self._static_predict_fn(x_tensor).numpy()[0]
        self._last_timing["inference_ms"] += (time.perf_counter() - t_inf) * 1000.0

        scores = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
        if scores.size != len(self._static_labels) or not np.isfinite(scores).all():
            self._static_predictions.clear()
            return {
                "source": "static",
                "accepted": False,
                "label": None,
                "confidence": 0.0,
                "state": "invalid",
                "zone_ok": True,
                "hand_anchor": hand_anchor,
                "predictions": {},
            }

        self._static_predictions.append(scores)
        if len(self._static_predictions) < STATIC_SMOOTHING_WINDOW:
            curr_idx = int(np.argmax(scores))
            return {
                "source": "static",
                "accepted": False,
                "label": self._static_labels[curr_idx],
                "confidence": round(float(scores[curr_idx]), 6),
                "state": "stabilizing",
                "zone_ok": True,
                "hand_anchor": hand_anchor,
                "votes": len(self._static_predictions),
                "predictions": {
                    name: round(float(val), 6) for name, val in zip(self._static_labels, scores)
                },
            }

        avg_scores = np.mean(self._static_predictions, axis=0)
        winners = [int(np.argmax(p)) for p in self._static_predictions]
        dominant_idx, consistency = Counter(winners).most_common(1)[0]
        idx = int(np.argmax(avg_scores))
        label = self._static_labels[idx]
        conf = float(avg_scores[idx])
        margin = _top2_margin(avg_scores)

        accepted = (
            dominant_idx == idx
            and consistency >= STATIC_MIN_CONSISTENT_FRAMES
            and conf >= MLP_CONFIDENCE_THRESHOLD
            and margin >= STATIC_MIN_MARGIN
        )

        return {
            "source": "static",
            "accepted": accepted,
            "label": label,
            "confidence": round(conf, 6),
            "margin": round(margin, 4),
            "votes": consistency,
            "state": "recognized" if accepted else "uncertain",
            "zone_ok": True,
            "hand_anchor": hand_anchor,
            "predictions": {
                name: round(float(val), 6) for name, val in zip(self._static_labels, avg_scores)
            },
        }

    def _eval_static(
        self,
        image_rgb,
        width: int,
        height: int,
        now: float | None = None,
        holistic_ran: bool = False,
        holistic_hand_lms: Any = None,
        pose_landmarks: Any = None,
    ) -> dict[str, Any]:
        if self._static_model is None or self._static_predict_fn is None:
            self._clear_static_state()
            return {
                "source": "static",
                "accepted": False,
                "label": None,
                "confidence": 0.0,
                "state": "unavailable",
                "activity": "unavailable",
                "predictions": {},
            }

        if holistic_ran:
            hand_lms = holistic_hand_lms
        else:
            if self._hands is None:
                self._clear_static_state()
                return {
                    "source": "static",
                    "accepted": False,
                    "label": None,
                    "confidence": 0.0,
                    "state": "unavailable",
                    "activity": "unavailable",
                    "predictions": {},
                }
            t_mp = time.perf_counter()
            results = self._hands.process(image_rgb)
            self._last_timing["mediapipe_ms"] += (time.perf_counter() - t_mp) * 1000.0
            hand_lms = results.multi_hand_landmarks[0] if results.multi_hand_landmarks else None

        if hand_lms is None:
            self._clear_static_state()
            return {
                "source": "static",
                "accepted": False,
                "label": None,
                "confidence": 0.0,
                "state": "no_hand",
                "zone_ok": False,
                "predictions": {},
            }

        ts = time.monotonic() if now is None else now
        anchor = get_hand_palm_anchor(hand_lms)
        if anchor is None:
            self._clear_static_state()
            return {
                "source": "static",
                "accepted": False,
                "label": None,
                "confidence": 0.0,
                "state": "invalid_frame",
                "zone_ok": False,
                "predictions": {},
            }

        anchor_xy = [round(float(anchor[0]), 4), round(float(anchor[1]), 4)]

        if not is_hand_in_signing_zone(
            hand_lms,
            pose_landmarks=pose_landmarks,
            width=width,
            height=height,
            zone="static",
            last_body_ref=self._last_body_ref,
        ):
            self._static_predictions.clear()
            self._prev_static_anchor = (anchor[0], anchor[1], ts)
            return {
                "source": "static",
                "accepted": False,
                "label": None,
                "confidence": 0.0,
                "state": "out_of_zone",
                "zone_ok": False,
                "hand_anchor": anchor_xy,
                "predictions": {},
            }

        speed = 0.0
        if self._prev_static_anchor is not None:
            prev_x, prev_y, prev_t = self._prev_static_anchor
            dt = max(ts - prev_t, 1.0 / 60.0)
            speed = float(np.hypot(anchor[0] - prev_x, anchor[1] - prev_y)) / dt
        self._prev_static_anchor = (anchor[0], anchor[1], ts)

        if speed > STATIC_MAX_HAND_SPEED:
            self._static_predictions.clear()
            return {
                "source": "static",
                "accepted": False,
                "label": None,
                "confidence": 0.0,
                "state": "moving",
                "zone_ok": True,
                "hand_anchor": anchor_xy,
                "predictions": {},
            }

        raw_features, state = extract_static_features_from_landmarks(
            hand_lms, width=width, height=height
        )
        return self._score_static_features(raw_features, state, hand_anchor=anchor_xy)

    def _eval_dynamic(
        self,
        image_rgb,
        width: int,
        height: int,
        now: float,
        strict_mode: bool = False,
    ) -> tuple[dict[str, Any], bool, Any]:
        """Retorna (resultado_dinamico, holistic_ejecutado, holistic_results)."""
        if self._dynamic_model is None or self._dynamic_predict_fn is None or self._holistic is None:
            return (
                {
                    "source": "dynamic",
                    "accepted": False,
                    "label": None,
                    "confidence": 0.0,
                    "state": "unavailable",
                    "predictions": {},
                },
                False,
                None,
            )

        if now < self._cooldown_until:
            self._clear_dynamic_window()
            hold_label = self._last_dynamic_confirmed[0] if self._last_dynamic_confirmed else None
            hold_conf = self._last_dynamic_confirmed[1] if self._last_dynamic_confirmed else 0.0
            return (
                {
                    "source": "dynamic",
                    "accepted": False,
                    "label": hold_label,
                    "confidence": round(hold_conf, 6),
                    "state": "cooldown",
                    "activity": "cooldown",
                    "predictions": {},
                },
                False,
                None,
            )

        t_mp = time.perf_counter()
        results = self._holistic.process(image_rgb)
        self._last_timing["mediapipe_ms"] += (time.perf_counter() - t_mp) * 1000.0

        keypoints, self._last_body_ref, self._prev_static, has_hand = extract_dynamic_features(
            results, width, height, self._last_body_ref, self._prev_static
        )

        # Escala la velocidad instantánea a un paso equivalente de 30 FPS
        dt = (now - self._prev_dynamic_time) if self._prev_dynamic_time is not None else (1.0 / 30.0)
        self._prev_dynamic_time = now
        dt_scale = float(np.clip((1.0 / 30.0) / max(dt, 1e-3), 0.15, 1.5))
        frame_motion = calculate_dynamic_frame_motion(keypoints) * dt_scale
        wrist_speed = _calculate_wrist_speed_xy(keypoints, dt)

        in_zone = has_hand and _any_hand_in_dynamic_zone(results, width, height, self._last_body_ref)

        if not in_zone:
            self._no_hand_frames += 1
            if self._no_hand_frames >= MAX_NO_HAND_FRAMES:
                self._clear_dynamic_window()
                return (
                    {
                        "source": "dynamic",
                        "accepted": False,
                        "label": None,
                        "confidence": 0.0,
                        "state": "out_of_zone" if has_hand else "no_hand",
                        "activity": "stable",
                        "zone_ok": False,
                        "predictions": {},
                    },
                    True,
                    results,
                )
        else:
            self._no_hand_frames = 0

        entry_skip = AUTO_ENTRY_IGNORE_FRAMES if strict_mode else DYNAMIC_ENTRY_IGNORE_FRAMES
        if in_zone and self._entry_frames < entry_skip:
            self._entry_frames += 1
            return (
                {
                    "source": "dynamic",
                    "accepted": False,
                    "label": None,
                    "confidence": 0.0,
                    "state": "entering",
                    "activity": "moving",
                    "zone_ok": True,
                    "predictions": {},
                },
                True,
                results,
            )

        if self._entry_frames == 0:
            return (
                {
                    "source": "dynamic",
                    "accepted": False,
                    "label": None,
                    "confidence": 0.0,
                    "state": "out_of_zone" if has_hand else "no_hand",
                    "activity": "stable",
                    "zone_ok": False,
                    "predictions": {},
                },
                True,
                results,
            )

        if frame_motion >= MOVING_FRAME_THRESHOLD or wrist_speed >= WRIST_MOVING_SPEED:
            self._stable_frames = 0
        else:
            self._stable_frames += 1

        if strict_mode:
            activity = "moving" if self._stable_frames < AUTO_STATIC_HOLD_FRAMES else "stable"
        else:
            activity = "moving" if self._stable_frames == 0 else "stable"

        self._seq_buffer.append(keypoints)
        self._static_seq_buffer.append(keypoints[:STATIC_FEATURES])
        self._time_buffer.append(now)
        self._hand_buffer.append(1 if in_zone else 0)

        while (
            len(self._time_buffer) > MIN_DYNAMIC_FRAMES
            and (now - self._time_buffer[0]) > DYNAMIC_WINDOW_SECONDS
        ):
            self._seq_buffer.popleft()
            self._static_seq_buffer.popleft()
            self._time_buffer.popleft()
            self._hand_buffer.popleft()

        buf_len = len(self._static_seq_buffer)
        buf_seconds = (self._time_buffer[-1] - self._time_buffer[0]) if buf_len >= 2 else 0.0

        ready = buf_len >= LSTM_SEQUENCE_LENGTH or (
            buf_len >= MIN_DYNAMIC_FRAMES and buf_seconds >= MIN_DYNAMIC_DURATION
        )
        if not ready:
            return (
                {
                    "source": "dynamic",
                    "accepted": False,
                    "label": None,
                    "confidence": 0.0,
                    "state": "collecting",
                    "activity": activity,
                    "buffer": buf_len,
                    "buffer_seconds": round(buf_seconds, 2),
                    "zone_ok": in_zone,
                    "predictions": {},
                },
                True,
                results,
            )

        if (sum(self._hand_buffer) / buf_len) < MIN_DYNAMIC_HAND_RATIO:
            self._dyn_predictions.clear()
            return (
                {
                    "source": "dynamic",
                    "accepted": False,
                    "label": None,
                    "confidence": 0.0,
                    "state": "no_hand",
                    "activity": activity,
                    "buffer": buf_len,
                    "buffer_seconds": round(buf_seconds, 2),
                    "predictions": {},
                },
                True,
                results,
            )

        if strict_mode and self._stable_frames >= AUTO_DYNAMIC_STALE_FRAMES:
            self._dyn_predictions.clear()
            return (
                {
                    "source": "dynamic",
                    "accepted": False,
                    "label": None,
                    "confidence": 0.0,
                    "state": "idle",
                    "activity": "stable",
                    "buffer": buf_len,
                    "buffer_seconds": round(buf_seconds, 2),
                    "predictions": {},
                },
                True,
                results,
            )

        seq_30 = resample_dynamic_sequence(
            self._static_seq_buffer,
            timestamps=self._time_buffer,
            target_len=LSTM_SEQUENCE_LENGTH,
        )
        motion = _calculate_normalized_motion(seq_30)
        if motion < MIN_NORM_MOTION:
            self._dyn_predictions.clear()
            return (
                {
                    "source": "dynamic",
                    "accepted": False,
                    "label": None,
                    "confidence": 0.0,
                    "state": "idle",
                    "activity": "stable",
                    "buffer": buf_len,
                    "buffer_seconds": round(buf_seconds, 2),
                    "motion": round(motion, 5),
                    "predictions": {},
                },
                True,
                results,
            )

        seq_tensor = tf.convert_to_tensor(seq_30[np.newaxis, ...], dtype=tf.float32)
        t_inf = time.perf_counter()
        raw_scores = self._dynamic_predict_fn(seq_tensor).numpy()[0]
        self._last_timing["inference_ms"] += (time.perf_counter() - t_inf) * 1000.0

        scores = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
        if scores.size != len(self._dynamic_labels) or not np.isfinite(scores).all():
            return (
                {
                    "source": "dynamic",
                    "accepted": False,
                    "label": None,
                    "confidence": 0.0,
                    "state": "invalid",
                    "activity": activity,
                    "predictions": {},
                },
                True,
                results,
            )

        idx = int(np.argmax(scores))
        label = self._dynamic_labels[idx]
        conf = float(scores[idx])
        margin = _top2_margin(scores)
        self._dyn_predictions.append((idx, conf, margin))

        req_conf = max(DYNAMIC_THRESHOLD, AUTO_DYNAMIC_THRESHOLD) if strict_mode else DYNAMIC_THRESHOLD
        req_margin = AUTO_DYNAMIC_MIN_MARGIN if strict_mode else DYNAMIC_MIN_MARGIN
        votes = 0

        if len(self._dyn_predictions) >= DYNAMIC_FAST_CONSISTENT_FRAMES:
            recent_indices = [p[0] for p in self._dyn_predictions]
            dominant_idx, votes = Counter(recent_indices).most_common(1)[0]
            dominant_label = self._dynamic_labels[dominant_idx]
            dominant_probs = [p[1] for p in self._dyn_predictions if p[0] == dominant_idx]
            mean_conf = float(np.mean(dominant_probs))

            fast_ok = (
                votes >= DYNAMIC_FAST_CONSISTENT_FRAMES
                and mean_conf >= DYNAMIC_FAST_CONFIDENCE
                and margin >= req_margin
            )
            standard_ok = (
                votes >= MIN_CONSISTENT_FRAMES
                and mean_conf >= req_conf
                and margin >= req_margin
            )

            if dominant_idx == idx and (fast_ok or standard_ok):
                self._clear_dynamic_window()
                self._cooldown_until = now + COOLDOWN_SECONDS
                self._last_dynamic_confirmed = (dominant_label, mean_conf, now)
                return (
                    {
                        "source": "dynamic",
                        "accepted": True,
                        "label": dominant_label,
                        "confidence": round(mean_conf, 6),
                        "margin": round(margin, 4),
                        "votes": votes,
                        "state": "recognized",
                        "activity": "moving",
                        "buffer": 0,
                        "buffer_seconds": 0.0,
                        "motion": round(motion, 5),
                        "predictions": {
                            name: round(float(val), 6)
                            for name, val in zip(self._dynamic_labels, scores)
                        },
                    },
                    True,
                    results,
                )

        return (
            {
                "source": "dynamic",
                "accepted": False,
                "label": label,
                "confidence": round(conf, 6),
                "margin": round(margin, 4),
                "votes": votes,
                "state": "uncertain",
                "activity": activity,
                "buffer": buf_len,
                "buffer_seconds": round(buf_seconds, 2),
                "motion": round(motion, 5),
                "predictions": {
                    name: round(float(val), 6) for name, val in zip(self._dynamic_labels, scores)
                },
            },
            True,
            results,
        )

    def predict(self, frame_bytes: bytes, mode: str = "both") -> dict:
        with self._guard:
            t_start = time.perf_counter()
            buffer = np.frombuffer(frame_bytes, dtype=np.uint8)
            image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("No se pudo decodificar la imagen enviada.")

            height, width = image.shape[:2]
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_rgb.flags.writeable = False
            self._last_timing = {
                "decode_ms": (time.perf_counter() - t_start) * 1000.0,
                "mediapipe_ms": 0.0,
                "inference_ms": 0.0,
                "server_ms": 0.0,
            }
            now = time.monotonic()

            self._ensure_static_model()
            self._ensure_dynamic_model()

            if self._static_model is None and self._dynamic_model is None:
                raise RuntimeError(
                    self._static_error or self._dynamic_error or "Modelos no disponibles."
                )

            evaluate_static = mode in {"auto", "both", "static"}
            evaluate_dynamic = mode in {"auto", "both", "dynamic"}
            hybrid_mode = evaluate_static and evaluate_dynamic

            if not evaluate_dynamic and (self._seq_buffer or self._entry_frames):
                self._clear_dynamic_window()

            if evaluate_dynamic:
                dynamic_res, holistic_ran, holistic_results = self._eval_dynamic(
                    image_rgb, width, height, now, strict_mode=hybrid_mode
                )
            else:
                dynamic_res = {
                    "source": "dynamic",
                    "accepted": False,
                    "label": None,
                    "confidence": 0.0,
                    "state": "disabled",
                    "predictions": {},
                }
                holistic_ran = False
                holistic_results = None

            suppress_static = hybrid_mode and _dynamic_has_priority(dynamic_res)
            if not evaluate_static or suppress_static:
                self._clear_static_state()

            if evaluate_static and not suppress_static:
                if not holistic_ran and USE_POSE_ZONE_IN_STATIC and self._holistic is not None:
                    t_mp = time.perf_counter()
                    holistic_results = self._holistic.process(image_rgb)
                    self._last_timing["mediapipe_ms"] += (time.perf_counter() - t_mp) * 1000.0
                    holistic_ran = True

                pose_lms = holistic_results.pose_landmarks if holistic_results is not None else None
                hand_lms = (
                    _pick_static_hand(
                        holistic_results, pose_lms, width, height, self._last_body_ref
                    )
                    if holistic_results is not None
                    else None
                )
                static_res = self._eval_static(
                    image_rgb,
                    width,
                    height,
                    now=now,
                    holistic_ran=holistic_ran,
                    holistic_hand_lms=hand_lms,
                    pose_landmarks=pose_lms,
                )
            else:
                static_res = {
                    "source": "static",
                    "accepted": False,
                    "label": None,
                    "confidence": 0.0,
                    "state": "suppressed" if suppress_static else "disabled",
                    "predictions": {},
                }

            static_label = static_res["label"] if static_res.get("accepted") else None
            dynamic_label = dynamic_res["label"] if dynamic_res.get("accepted") else None

            if dynamic_label:
                primary_label = dynamic_label
                primary_conf = dynamic_res["confidence"]
                model_used = "dynamic"
                accepted = True
                final_state = "recognized"
            elif static_label:
                primary_label = static_label
                primary_conf = static_res["confidence"]
                model_used = "static"
                accepted = True
                final_state = "recognized"
            else:
                primary_label = None
                primary_conf = None
                model_used = None
                accepted = False
                dyn_state = dynamic_res.get("state")
                sta_state = static_res.get("state")
                if dyn_state == "cooldown":
                    final_state = "cooldown"
                elif sta_state == "no_hand" and dyn_state in {"no_hand", "unavailable", "disabled"}:
                    final_state = "no_hand"
                elif sta_state == "out_of_zone" and dyn_state in {
                    "out_of_zone",
                    "no_hand",
                    "unavailable",
                    "disabled",
                }:
                    final_state = "out_of_zone"
                elif sta_state == "stabilizing" and dyn_state in {
                    "idle",
                    "out_of_zone",
                    "unavailable",
                    "disabled",
                }:
                    final_state = "stabilizing"
                elif dyn_state in {"entering", "collecting", "idle"}:
                    final_state = dyn_state
                else:
                    final_state = sta_state or dyn_state or "uncertain"

            combined_predictions = {
                **{f"static:{k}": v for k, v in static_res.get("predictions", {}).items()},
                **{f"dynamic:{k}": v for k, v in dynamic_res.get("predictions", {}).items()},
            }
            self._last_timing["server_ms"] = (time.perf_counter() - t_start) * 1000.0

            return {
                "class_name": primary_label,
                "confidence": primary_conf,
                "accepted": accepted,
                "state": final_state,
                "model_used": model_used,
                "static": static_res,
                "dynamic": dynamic_res,
                "predictions": combined_predictions,
                "timing": {k: round(v, 3) for k, v in self._last_timing.items()},
            }


recognition = RecognitionService()