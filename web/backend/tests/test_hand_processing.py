"""Pruebas unitarias de preprocesamiento (MLP 63 / Bi-LSTM 454) y estabilización."""
from types import SimpleNamespace

import numpy as np
import pytest

from app.services.classifier import RecognitionService
from app.services.hand_processing import (
    FACE_EXPR_INDICES,
    LEFT_EYE_OUTER,
    NOSE_INDEX,
    RIGHT_EYE_OUTER,
    STATIC_FEATURES,
    calculate_dynamic_frame_motion,
    extract_dynamic_features,
    extract_static_features,
)

# UTILIDADES PARA LANDMARKS SIMULADOS (MOCKS)
def _make_hand_lms(points):
    return SimpleNamespace(
        landmark=[SimpleNamespace(x=x, y=y, z=z) for x, y, z in points]
    )


def _hands_results(points, include_handedness=True):
    return SimpleNamespace(
        multi_hand_landmarks=[_make_hand_lms(points)],
        multi_handedness=[object()] if include_handedness else None,
    )


def _make_pose_lms(low_vis_left_wrist=True):
    # En 640x480: hombros en x=256 y x=384 -> centro (320, 240, 0), ancho = 128 px
    lms = [SimpleNamespace(x=0.5, y=0.5, z=0.0, visibility=0.0) for _ in range(17)]
    lms[0] = SimpleNamespace(x=0.5, y=0.25, z=0.0, visibility=0.9)   # Nariz (320, 120)
    lms[11] = SimpleNamespace(x=0.4, y=0.5, z=0.0, visibility=0.9)   # Hombro izq (256, 240)
    lms[12] = SimpleNamespace(x=0.6, y=0.5, z=0.0, visibility=0.9)   # Hombro der (384, 240)
    lms[13] = SimpleNamespace(x=0.35, y=0.6, z=0.0, visibility=0.8)  # Codo izq
    lms[14] = SimpleNamespace(x=0.65, y=0.6, z=0.0, visibility=0.8)  # Codo der
    lms[15] = SimpleNamespace(
        x=0.35, y=0.7, z=0.0, visibility=0.1 if low_vis_left_wrist else 0.9
    )
    lms[16] = SimpleNamespace(x=0.65, y=0.7, z=0.0, visibility=0.9)  # Muñeca der
    return SimpleNamespace(landmark=lms)


def _make_face_lms():
    # En 640x480: ojos en x=288 y x=352 -> distancia ocular = 64 px
    lms = [SimpleNamespace(x=0.5, y=0.25, z=0.0) for _ in range(468)]
    lms[NOSE_INDEX] = SimpleNamespace(x=0.5, y=0.25, z=0.0)          # (320, 120)
    lms[LEFT_EYE_OUTER] = SimpleNamespace(x=0.45, y=0.2, z=0.0)      # (288, 96)
    lms[RIGHT_EYE_OUTER] = SimpleNamespace(x=0.55, y=0.2, z=0.0)     # (352, 96)
    lms[FACE_EXPR_INDICES[0]] = SimpleNamespace(x=0.45, y=0.15, z=0.0)  # (288, 72)
    return SimpleNamespace(landmark=lms)


def _make_holistic_hand(wrist_x, wrist_y=0.5, palm_dx=0.05):
    # Con palm_dx=0.05 en width=640 -> escala de palma = 32 px
    pts = [
        (wrist_x + (palm_dx if i == 9 else 0.01 * i), wrist_y, 0.0)
        for i in range(21)
    ]
    return _make_hand_lms(pts)


def _holistic_results(pose=None, face=None, left_hand=None, right_hand=None):
    return SimpleNamespace(
        pose_landmarks=pose,
        face_landmarks=face,
        left_hand_landmarks=left_hand,
        right_hand_landmarks=right_hand,
    )

# 1. EXTRACCION ESTATICA (MLP - 63 CARACTERISTICAS)
def test_static_features_match_mlp_input_contract():
    points = [(0.1 + i * 0.01, 0.2 + i * 0.01, 0.0) for i in range(21)]

    features, status = extract_static_features(
        _hands_results(points, include_handedness=False), 640, 480
    )

    assert status == "ready"
    assert features.shape == (63,)
    assert features.dtype == np.float32
    assert np.allclose(features[0:3], 0.0, atol=1e-6)
    assert np.isclose(np.max(np.linalg.norm(features.reshape(21, 3), axis=1)), 1.0, atol=1e-6)


def test_static_features_translation_and_scale_invariance():
    base = [(0.1 + i * 0.01, 0.2 + (i % 4) * 0.015, -0.005 * i) for i in range(21)]
    transformed = [(x * 2.5 + 0.17, y * 2.5 - 0.09, z * 2.5 + 0.04) for x, y, z in base]

    feat_base, status_base = extract_static_features(_hands_results(base), 640, 480)
    feat_trans, status_trans = extract_static_features(_hands_results(transformed), 640, 480)

    assert status_base == "ready"
    assert status_trans == "ready"
    assert np.allclose(feat_base, feat_trans, atol=1e-6)


def test_static_features_preserve_normalized_aspect_ratio_by_default():
    # Diagonal dx == dy sobre frame 4:3 (640x480) para evitar train-serving skew
    points = [(0.1 + i * 0.01, 0.2 + i * 0.01, 0.0) for i in range(21)]

    feat_norm, _ = extract_static_features(_hands_results(points), 640, 480)
    coords_norm = feat_norm.reshape(21, 3)
    assert np.allclose(coords_norm[:, 0], coords_norm[:, 1], atol=1e-5)

    # Verifica que el modo opcional en píxeles sí aplica la proporción 640:480 (0.8 / 0.6)
    feat_px, _ = extract_static_features(_hands_results(points), 640, 480, use_pixel_space=True)
    coords_px = feat_px.reshape(21, 3)
    assert np.isclose(coords_px[-1, 0], 0.8, atol=1e-5)
    assert np.isclose(coords_px[-1, 1], 0.6, atol=1e-5)


def test_static_features_reject_collapsed_hand():
    points = [(0.1, 0.2, 0.0)] * 21

    features, status = extract_static_features(_hands_results(points), 640, 480)

    assert features is None
    assert status == "invalid_frame"


@pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
def test_static_features_reject_non_finite_values(bad_value):
    points = [(0.1 + i * 0.01, 0.2, 0.0) for i in range(21)]
    points[5] = (bad_value, 0.2, 0.0)

    features, status = extract_static_features(_hands_results(points), 640, 480)

    assert features is None
    assert status == "invalid_frame"


def test_static_features_report_missing_hand():
    results = SimpleNamespace(multi_hand_landmarks=[], multi_handedness=[])

    features, status = extract_static_features(results, 640, 480)

    assert features is None
    assert status == "no_hand"

# 2. EXTRACCION DINAMICA (BI-LSTM - 454 CARACTERISTICAS)
def test_dynamic_features_match_geometry_and_visibility_contract():
    results = _holistic_results(
        pose=_make_pose_lms(low_vis_left_wrist=True),
        face=_make_face_lms(),
        left_hand=_make_holistic_hand(wrist_x=0.3),   # x = 192 px -> rel_body = -1.0
        right_hand=_make_holistic_hand(wrist_x=0.7),  # x = 448 px -> rel_body = +1.0
    )

    kp, body_ref, static_vec, has_hand = extract_dynamic_features(
        results, 640, 480, last_body_ref=None, prev_static=None
    )

    assert kp.shape == (454,)
    assert kp.dtype == np.float32
    assert static_vec.shape == (STATIC_FEATURES,)
    assert body_ref is not None
    assert has_hand is True
    assert np.all(np.isfinite(kp))

    # Rostro relativo a hombros y primer punto de expresión normalizado por distancia ocular
    assert np.allclose(kp[0:3], [0.0, -0.9375, 0.0], atol=1e-5)
    assert np.allclose(kp[3:6], [-0.5, -0.75, 0.0], atol=1e-5)

    # Torso superior: hombros en +-0.5 y articulación con visibilidad < 0.3 enmascarada a 0
    assert np.allclose(kp[57:61], [-0.5, 0.0, 0.0, 0.9], atol=1e-5)
    assert np.allclose(kp[61:65], [0.5, 0.0, 0.0, 0.9], atol=1e-5)
    assert np.allclose(kp[73:77], 0.0, atol=1e-6)

    # Manos: origen local en muñeca, nudillo medio normalizado a 1.0 y posición relativa
    assert np.allclose(kp[81:84], 0.0, atol=1e-6)
    assert np.allclose(kp[81 + 27:81 + 30], [1.0, 0.0, 0.0], atol=1e-5)
    assert np.allclose(kp[144:147], [-1.0, 0.0, 0.0], atol=1e-5)
    assert np.allclose(kp[147:150], [-1.0, 0.9375, 0.0], atol=1e-5)
    assert np.allclose(kp[213:216], [1.0, 0.0, 0.0], atol=1e-5)
    assert np.allclose(kp[216:219], [1.0, 0.9375, 0.0], atol=1e-5)

    # Relación inter-manos: right - left en orden [dx, dy, dz, dist]
    assert np.allclose(kp[219:223], [2.0, 0.0, 0.0, 2.0], atol=1e-5)

    # Banderas de presencia [pose, face, left, right] y velocidad inicial en cero
    assert np.allclose(kp[223:227], [1.0, 1.0, 1.0, 1.0], atol=1e-6)
    assert np.allclose(kp[STATIC_FEATURES:], 0.0, atol=1e-6)


def test_dynamic_features_compute_and_mask_velocities():
    frame1 = _holistic_results(
        pose=_make_pose_lms(),
        face=_make_face_lms(),
        left_hand=_make_holistic_hand(wrist_x=0.3),
        right_hand=_make_holistic_hand(wrist_x=0.7),  # rel_body.x = 1.0
    )
    _, body_ref, prev_static, _ = extract_dynamic_features(frame1, 640, 480, None, None)

    # En el cuadro 2 sale la mano izquierda y la derecha avanza +64 px (+0.5 ancho de hombros)
    frame2 = _holistic_results(
        pose=_make_pose_lms(),
        face=_make_face_lms(),
        left_hand=None,
        right_hand=_make_holistic_hand(wrist_x=0.8),  # rel_body.x = 1.5
    )
    kp2, _, _, has_hand = extract_dynamic_features(frame2, 640, 480, body_ref, prev_static)
    vel = kp2[STATIC_FEATURES:]

    assert has_hand is True
    assert np.allclose(kp2[223:227], [1.0, 1.0, 0.0, 1.0], atol=1e-6)
    assert np.isclose(vel[213], 0.5, atol=1e-5)          # Velocidad wrist_rel_body.x derecha
    assert np.isclose(vel[216], 0.5, atol=1e-5)          # Velocidad wrist_rel_face.x derecha
    assert np.allclose(vel[81:150], 0.0, atol=1e-6)      # Mano izquierda ausente -> enmascarada
    assert np.allclose(vel[219:223], 0.0, atol=1e-6)     # Inter-manos requiere ambas -> cero
    assert np.allclose(vel[223:227], 0.0, atol=1e-6)     # Banderas de presencia siempre en cero


def test_dynamic_features_pose_nose_fallback_and_body_ref_persistence():
    # Sin malla facial: wrist_rel_face debe usar la nariz de pose como respaldo
    no_face = _holistic_results(
        pose=_make_pose_lms(),
        face=None,
        right_hand=_make_holistic_hand(wrist_x=0.7),
    )
    kp1, body_ref1, prev_static, _ = extract_dynamic_features(no_face, 640, 480, None, None)
    assert kp1[224] == 0.0
    assert np.allclose(kp1[0:57], 0.0, atol=1e-6)
    assert np.allclose(kp1[216:219], [1.0, 0.9375, 0.0], atol=1e-5)

    # Sin pose en el cuadro siguiente: conserva last_body_ref y enmascara velocidad de torso
    no_pose = _holistic_results(
        pose=None,
        face=None,
        right_hand=_make_holistic_hand(wrist_x=0.7),
    )
    kp2, body_ref2, _, _ = extract_dynamic_features(no_pose, 640, 480, body_ref1, prev_static)
    assert kp2[223] == 0.0
    assert np.allclose(kp2[57:81], 0.0, atol=1e-6)
    assert body_ref2 is not None and np.isclose(body_ref2[1], 128.0)
    assert np.allclose(kp2[213:216], [1.0, 0.0, 0.0], atol=1e-5)
    assert np.allclose(kp2[STATIC_FEATURES + 57:STATIC_FEATURES + 81], 0.0, atol=1e-6)


def test_dynamic_features_report_absence_of_hands():
    results = _holistic_results(pose=_make_pose_lms(), face=_make_face_lms())

    kp, _, _, has_hand = extract_dynamic_features(results, 640, 480, None, None)

    assert has_hand is False
    assert np.allclose(kp[225:227], 0.0, atol=1e-6)


def test_dynamic_frame_motion_reads_both_hand_velocity_blocks():
    keypoints = np.zeros(454, dtype=np.float32)
    keypoints[227 + 81:227 + 150] = 0.02
    keypoints[227 + 150:227 + 219] = 0.01

    assert np.isclose(calculate_dynamic_frame_motion(keypoints), 0.02)

    with pytest.raises(ValueError):
        calculate_dynamic_frame_motion(np.zeros(100, dtype=np.float32))

# 3. INTEGRACION CON EL SERVICIO DE RECONOCIMIENTO
def test_static_prediction_averages_five_frames_to_ignore_a_transient_label():
    points = [(0.1 + i * 0.01, 0.2 + i * 0.01, 0.0) for i in range(21)]
    results = _hands_results(points, include_handedness=False)

    class Hands:
        def process(self, _image):
            return results

    class Output:
        def __init__(self, scores):
            self.scores = np.asarray([scores], dtype=np.float32)

        def numpy(self):
            return self.scores

    class Model:
        def __init__(self):
            self.received = []
            self.outputs = iter([
                [0.96, 0.04],
                [0.96, 0.04],
                [0.96, 0.04],
                [0.96, 0.04],
                [0.10, 0.90],
            ])

        def __call__(self, features, training=False):
            self.received.append(np.asarray(features, dtype=np.float32))
            return Output(next(self.outputs))

    model = Model()
    service = RecognitionService()
    service._hands = Hands()
    service._static_model = model
    service._static_predict_fn = model
    service._static_labels = ["A", "B"]

    first = service._eval_static(None, 640, 480)
    for _ in range(3):
        service._eval_static(None, 640, 480)
    fifth = service._eval_static(None, 640, 480)

    assert len(model.received) == 5
    assert model.received[0].shape == (1, 63)
    coords = model.received[0].reshape(21, 3)
    assert np.allclose(coords[:, 0], coords[:, 1], atol=1e-5)
    assert first["accepted"] is False
    assert first["state"] == "stabilizing"
    assert fifth["accepted"] is True
    assert fifth["state"] == "recognized"
    assert fifth["label"] == "A"
    assert np.isclose(fifth["confidence"], 0.788)


def test_static_prediction_reuses_holistic_landmarks_without_running_hands():
    hand_lms = _make_hand_lms([(0.1 + i * 0.01, 0.2 + i * 0.01, 0.0) for i in range(21)])

    class Output:
        def numpy(self):
            return np.asarray([[0.92, 0.08]], dtype=np.float32)

    def fake_predict(_features):
        return Output()

    service = RecognitionService()
    service._hands = None
    service._static_model = fake_predict
    service._static_predict_fn = fake_predict
    service._static_labels = ["A", "B"]

    result = service._eval_static(
        None, 640, 480, holistic_ran=True, holistic_hand_lms=hand_lms
    )

    assert result["accepted"] is True
    assert result["label"] == "A"
    assert np.isclose(result["confidence"], 0.92)


def test_dynamic_cooldown_suppresses_repeated_acceptance():
    dummy = object()
    service = RecognitionService()
    service._dynamic_model = dummy
    service._dynamic_predict_fn = dummy
    service._holistic = dummy
    service._cooldown_until = 10.0
    service._last_dynamic_confirmed = ("HOLA", 0.91, 8.8)

    result, holistic_ran, hand_lms = service._eval_dynamic(None, 640, 480, now=9.5)

    assert result["accepted"] is False
    assert result["state"] == "cooldown"
    assert result["label"] == "HOLA"
    assert np.isclose(result["confidence"], 0.91)
    assert holistic_ran is False
    assert hand_lms is None


def test_reset_clears_static_and_dynamic_buffers():
    class DummyHolistic:
        def __init__(self):
            self.reset_calls = 0

        def reset(self):
            self.reset_calls += 1

    holistic = DummyHolistic()
    service = RecognitionService()
    service._holistic = holistic
    service._static_predictions.append(np.array([0.8, 0.2], dtype=np.float64))
    service._seq_buffer.append(np.zeros(454, dtype=np.float32))
    service._hand_buffer.append(1)
    service._dyn_predictions.append((0, 0.9))
    service._prev_static = np.zeros(STATIC_FEATURES, dtype=np.float32)
    service._last_body_ref = (np.zeros(3, dtype=np.float32), 128.0)
    service._no_hand_frames = 2
    service._cooldown_until = 15.0
    service._last_dynamic_confirmed = ("HOLA", 0.9, 13.8)

    response = service.reset()

    assert response == {"status": "ok"}
    assert len(service._static_predictions) == 0
    assert len(service._seq_buffer) == 0
    assert len(service._hand_buffer) == 0
    assert len(service._dyn_predictions) == 0
    assert service._prev_static is None
    assert service._last_body_ref is None
    assert service._no_hand_frames == 0
    assert service._cooldown_until == 0.0
    assert service._last_dynamic_confirmed is None
    assert holistic.reset_calls == 1