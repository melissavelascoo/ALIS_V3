import json
import os
import numpy as np

from paths import (LSTM_DATASET_DIR, LSTM_SPLITS_DIR)

seq_raw_dir = LSTM_DATASET_DIR / "seq_videos_raw"
train_npz = LSTM_SPLITS_DIR / "train.npz"
val_npz = LSTM_SPLITS_DIR / "val.npz"
test_npz = LSTM_SPLITS_DIR / "test.npz"

# CONFIGURACION
SEQUENCE_LENGTH = 30
STATIC_FEATURES = 227
NUM_FEATURES = STATIC_FEATURES * 2  # 454 (227 estaticas + 227 velocidad)

# Indices de presencia dentro del vector estatico:
# [223]: pose, [224]: cara, [225]: mano izquierda, [226]: mano derecha
LEFT_HAND_PRESENCE_IDX = 225
RIGHT_HAND_PRESENCE_IDX = 226
MIN_VALID_HAND_RATIO = 0.35

N_FOLDS = 10
SEED = 42
OUTPUT_FILENAME = "dataset_10fold.npz"

# CARGA Y VALIDACION DE SECUENCIAS
def load_sequence(sequence_dir):
    """
    Carga y valida una secuencia completa de 30 frames x 454 caracteristicas.

    Retorna:
        (sequence, session_id, source_name) si es valida.
        (None, None, None) si esta incompleta, corrupta o sin manos detectadas.
    """
    folder_name = os.path.basename(sequence_dir)
    session_id = "unknown"
    source_name = folder_name
    metadata_path = os.path.join(sequence_dir, "metadata.json")

    if os.path.isfile(metadata_path):
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except (OSError, json.JSONDecodeError):
            return None, None, None

        if not metadata.get("complete", False):
            return None, None, None

        meta_features = metadata.get("num_features")
        if meta_features is not None and meta_features != NUM_FEATURES:
            return None, None, None

        meta_len = metadata.get("sequence_length")
        if meta_len is not None and meta_len != SEQUENCE_LENGTH:
            return None, None, None

        session_id = str(metadata.get("session", "unknown")).strip() or "unknown"
        source_name = str(metadata.get("source_file", folder_name)).strip() or folder_name

    frames = []
    for frame_num in range(SEQUENCE_LENGTH):
        frame_path = os.path.join(sequence_dir, f"{frame_num}.npy")
        if not os.path.isfile(frame_path):
            return None, None, None

        try:
            keypoints = np.load(frame_path, allow_pickle=False)
        except (OSError, ValueError):
            return None, None, None

        if keypoints.shape != (NUM_FEATURES,):
            return None, None, None

        if not np.all(np.isfinite(keypoints)):
            return None, None, None

        frames.append(keypoints.astype(np.float32))

    sequence = np.stack(frames, axis=0)
    if sequence.shape != (SEQUENCE_LENGTH, NUM_FEATURES):
        return None, None, None

    has_left = sequence[:, LEFT_HAND_PRESENCE_IDX] > 0.5
    has_right = sequence[:, RIGHT_HAND_PRESENCE_IDX] > 0.5
    hand_ratio = float(np.mean(has_left | has_right))

    if hand_ratio < MIN_VALID_HAND_RATIO:
        return None, None, None

    return sequence, session_id, source_name

# ASIGNACION ESTRATIFICADA DE PLIEGUES (10-FOLD)
def assign_stratified_folds(y_arr, num_classes, n_folds, seed):
    """
    Asigna un fold (0 .. n_folds - 1) a cada secuencia manteniendo:
    - La proporcion de cada clase equilibrada (diferencia maxima de 1).
    - El tamano total de cada fold equilibrado (diferencia maxima de 1).
    """
    rng = np.random.default_rng(seed)
    folds = np.empty(len(y_arr), dtype=np.int32)
    offset = 0

    for label_idx in range(num_classes):
        cls_indices = np.where(y_arr == label_idx)[0]
        rng.shuffle(cls_indices)
        for i, sample_idx in enumerate(cls_indices):
            folds[sample_idx] = (offset + i) % n_folds
        offset = (offset + len(cls_indices)) % n_folds

    return folds

# PROCESAMIENTO DEL DATASET
def create_stratified_splits():
    raw_root = str(seq_raw_dir)
    splits_root = str(LSTM_SPLITS_DIR)

    if not os.path.exists(raw_root):
        raise FileNotFoundError(f"No existe el directorio: {raw_root}")

    os.makedirs(splits_root, exist_ok=True)
    output_path = os.path.join(splits_root, OUTPUT_FILENAME)

    action_dirs = sorted(
        [
            os.path.join(raw_root, d)
            for d in os.listdir(raw_root)
            if os.path.isdir(os.path.join(raw_root, d))
        ],
        key=lambda p: os.path.basename(p).lower(),
    )

    if len(action_dirs) < 2:
        raise RuntimeError("Se necesitan al menos dos carpetas de clases.")

    X_list, Y_list, S_list, SRC_list = [], [], [], []
    active_actions = []
    total_invalid = 0
    unique_session_ids = set()

    for action_dir in action_dirs:
        action = os.path.basename(action_dir)

        seq_folders = sorted(
            [
                os.path.join(action_dir, d)
                for d in os.listdir(action_dir)
                if os.path.isdir(os.path.join(action_dir, d)) and d.isdigit()
            ],
            key=lambda p: int(os.path.basename(p)),
        )

        class_sequences = []
        class_sessions = []
        class_sources = []
        invalid_count = 0

        for seq_folder in seq_folders:
            sequence, session_id, source_name = load_sequence(seq_folder)
            if sequence is None:
                invalid_count += 1
                print(f"  [DESCARTADA] {action}/{os.path.basename(seq_folder)}")
                continue

            class_sequences.append(sequence)
            class_sessions.append(session_id)
            class_sources.append(f"{action}/{source_name}")
            if session_id != "unknown":
                unique_session_ids.add(session_id)

        total_invalid += invalid_count

        if len(class_sequences) == 0:
            print(f"  [OMITIDA] La clase '{action}' no tiene secuencias validas.")
            continue

        if len(class_sequences) < N_FOLDS:
            raise RuntimeError(
                f"La clase '{action}' tiene solo {len(class_sequences)} secuencias validas. "
                f"Se necesitan al menos {N_FOLDS} para Stratified {N_FOLDS}-Fold."
            )

        label_idx = len(active_actions)
        active_actions.append(action)

        X_list.extend(class_sequences)
        Y_list.extend([label_idx] * len(class_sequences))
        S_list.extend(class_sessions)
        SRC_list.extend(class_sources)

    if len(active_actions) < 2:
        raise RuntimeError("Se necesitan al menos dos clases con secuencias validas.")

    X_arr = np.asarray(X_list, dtype=np.float32)
    Y_arr = np.asarray(Y_list, dtype=np.int32)
    S_arr = np.asarray(S_list)
    SRC_arr = np.asarray(SRC_list)
    labels_arr = np.asarray(active_actions)

    folds_arr = assign_stratified_folds(Y_arr, len(active_actions), N_FOLDS, SEED)

    np.savez_compressed(
        output_path,
        x=X_arr,
        y=Y_arr,
        folds=folds_arr,
        labels=labels_arr,
        sessions=S_arr,
        sources=SRC_arr,
    )

    # RESUMEN DE DISTRIBUCION (CLASE x FOLD)
    print("\n" + "=" * 72)
    print(f"RESUMEN STRATIFIED {N_FOLDS}-FOLD (80% TRAIN / 10% VAL / 10% TEST POR RONDA)")
    print("=" * 72)
    print(f"Clases activas ({len(active_actions)}): {active_actions}")
    print(f"Secuencias validas:     {len(X_arr)}")
    print(f"Secuencias descartadas: {total_invalid}")
    print(f"Sesiones unicas:        {len(unique_session_ids)}")
    print(f"Forma de X:             {X_arr.shape}")

    header = f"\n{'Clase':<12}" + "".join([f"F{f:<4}" for f in range(N_FOLDS)]) + "Total"
    print(header)
    print("-" * len(header))

    for label_idx, action in enumerate(active_actions):
        counts = [
            int(np.sum((Y_arr == label_idx) & (folds_arr == f)))
            for f in range(N_FOLDS)
        ]
        row = f"{action:<12}" + "".join([f"{c:<5}" for c in counts]) + f"{sum(counts)}"
        print(row)

    print("-" * len(header))
    fold_totals = [int(np.sum(folds_arr == f)) for f in range(N_FOLDS)]
    total_row = f"{'TOTAL':<12}" + "".join([f"{t:<5}" for t in fold_totals]) + f"{sum(fold_totals)}"
    print(total_row)

    print(f"\nArchivo guardado en: {output_path}")


if __name__ == "__main__":
    create_stratified_splits()