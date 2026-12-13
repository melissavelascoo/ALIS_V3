import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from scipy import stats
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score)
from tensorflow.keras.callbacks import (EarlyStopping, ModelCheckpoint, ReduceLROnPlateau)
from tensorflow.keras.layers import (Bidirectional, Dense, Dropout, Input, LayerNormalization, LSTM, SpatialDropout1D)
from tensorflow.keras.models import Sequential
from tensorflow.keras.regularizers import l2
from tensorflow.keras.utils import to_categorical

from paths import (LSTM_REPORTS_DIR, LSTM_SPLITS_DIR, LSTM_MODEL_DIR)

# HIPERPARAMETROS Y ESQUEMA ESPERADO
DATASET_10FOLD_PATH = os.path.join(str(LSTM_SPLITS_DIR), "dataset_10fold.npz")

EXPECTED_SEQ_LENGTH = 30
STATIC_FEATURES = 227
EXPECTED_FEATURES = STATIC_FEATURES * 2  # 454

N_FOLDS = 10
SEED = 42
EPOCHS = 200
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
HYPOTHESIS_TARGET = 0.80  # Umbral de contraste estadistico (80%)
CONFIDENCE_THRESHOLD = 0.75

# Duplica cada secuencia de entrenamiento reflejando izquierda <-> derecha
MIRROR_AUGMENT = True

# Copias cinematicas sinteticas por cada secuencia base (0 para desactivar)
AUGMENT_COPIES_PER_SAMPLE = 2

# 0 = silencioso por ronda (imprime resumen limpio al terminar cada fold)
CV_FIT_VERBOSE = 0
FINAL_FIT_VERBOSE = 1

# Pares simetricos en los 18 puntos de expresion facial de extract_videos.py
FACE_EXPR_SWAP_PAIRS = (
    (0, 3), (1, 4), (2, 5),   # Cejas izquierda <-> derecha
    (6, 8), (7, 9),           # Ojos izquierdo <-> derecho
    (10, 11),                 # Comisuras externas de boca
    (16, 17),                 # Comisuras internas de boca
)

# Pares simetricos en los 6 puntos de pose (11, 12, 13, 14, 15, 16)
BODY_SWAP_PAIRS = (
    (0, 1),  # Hombros
    (2, 3),  # Codos
    (4, 5),  # Munecas
)
# UTILIDADES DE RUTAS
def ensure_parent_dir(file_path):
    parent = os.path.dirname(str(file_path))
    if parent:
        os.makedirs(parent, exist_ok=True)

# AUMENTACION DE DATOS: ESPEJO AMBIDIESTRO + CINEMATICA
def recompute_velocity_seq(static_seq):
    """
    Recalcula las 227 caracteristicas de velocidad a partir de las
    227 caracteristicas estaticas, respetando las mascaras de presencia.
    """
    vel = np.zeros_like(static_seq, dtype=np.float32)
    vel[1:] = static_seq[1:] - static_seq[:-1]

    # [223]: pose, [224]: cara, [225]: mano izquierda, [226]: mano derecha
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
    """
    Genera la version reflejada horizontalmente (zurda <-> diestra)
    de una secuencia (30, 454) para entrenamiento/evaluacion ambidiestra.
    """
    seq_len = sequence.shape[0]
    m = sequence[:, :STATIC_FEATURES].copy()

    # 1. Cara (0..57)
    m[:, 0] = -m[:, 0]
    face_expr = m[:, 3:57].reshape(seq_len, 18, 3)
    for l_idx, r_idx in FACE_EXPR_SWAP_PAIRS:
        face_expr[:, [l_idx, r_idx]] = face_expr[:, [r_idx, l_idx]]
    face_expr[:, :, 0] = -face_expr[:, :, 0]
    m[:, 3:57] = face_expr.reshape(seq_len, 54)

    # 2. Pose superior (57..81)
    body = m[:, 57:81].reshape(seq_len, 6, 4)
    for l_idx, r_idx in BODY_SWAP_PAIRS:
        body[:, [l_idx, r_idx]] = body[:, [r_idx, l_idx]]
    body[:, :, 0] = -body[:, :, 0]
    m[:, 57:81] = body.reshape(seq_len, 24)

    # 3. Manos (81..150 izquierda, 150..219 derecha)
    left_hand = m[:, 81:150].copy()
    right_hand = m[:, 150:219].copy()
    left_hand[:, 0::3] = -left_hand[:, 0::3]
    right_hand[:, 0::3] = -right_hand[:, 0::3]
    m[:, 81:150] = right_hand
    m[:, 150:219] = left_hand

    # 4. Relacion inter-manos (219..223)
    m[:, 220] = -m[:, 220]
    m[:, 221] = -m[:, 221]

    # 5. Flags de presencia (223..227)
    m[:, [225, 226]] = m[:, [226, 225]]

    # 6. Velocidad temporal
    vel_m = recompute_velocity_seq(m)
    return np.concatenate([m, vel_m], axis=1).astype(np.float32)


def augment_sequence(sequence, rng):
    """
    Variacion realista de una secuencia (30, 454): velocidad (0.85x-1.15x),
    desplazamiento temporal, escala leve y ruido gaussiano en articulaciones activas.
    """
    seq_len = sequence.shape[0]
    static_orig = sequence[:, :STATIC_FEATURES]

    speed = rng.uniform(0.85, 1.15)
    shift = rng.uniform(-2.0, 2.0)

    center = (seq_len - 1) / 2.0
    orig_idx = np.arange(seq_len, dtype=np.float32)
    src_idx = np.clip((orig_idx - center) * speed + center + shift, 0.0, seq_len - 1.0)

    new_static = np.zeros_like(static_orig, dtype=np.float32)
    for col in range(223):
        new_static[:, col] = np.interp(src_idx, orig_idx, static_orig[:, col])

    nearest_idx = np.rint(src_idx).astype(np.int32)
    new_static[:, 223:227] = static_orig[nearest_idx, 223:227]

    mask_pose = (new_static[:, 223:224] > 0.5).astype(np.float32)
    mask_face = (new_static[:, 224:225] > 0.5).astype(np.float32)
    mask_left = (new_static[:, 225:226] > 0.5).astype(np.float32)
    mask_right = (new_static[:, 226:227] > 0.5).astype(np.float32)
    mask_both = mask_left * mask_right

    active_mask = np.concatenate(
        [
            np.repeat(mask_face, 57, axis=1),
            np.repeat(mask_pose, 24, axis=1),
            np.repeat(mask_left, 69, axis=1),
            np.repeat(mask_right, 69, axis=1),
            np.repeat(mask_both, 4, axis=1),
        ],
        axis=1,
    )

    new_static[:, :223] *= active_mask
    body_vis_backup = np.clip(new_static[:, 60:81:4], 0.0, 1.0).copy()

    scale_jitter = rng.uniform(0.95, 1.05)
    noise = rng.normal(0.0, 0.012, size=(seq_len, 223)).astype(np.float32)
    new_static[:, :223] = (new_static[:, :223] * scale_jitter + noise) * active_mask
    new_static[:, 60:81:4] = body_vis_backup * mask_pose

    new_vel = recompute_velocity_seq(new_static)
    return np.concatenate([new_static, new_vel], axis=1).astype(np.float32)


def build_augmented_train_set(X, y_idx, mirror_augment, copies_per_sample, seed):
    rng = np.random.default_rng(seed)

    if mirror_augment:
        X_mirrored = np.stack([mirror_sequence(seq) for seq in X], axis=0)
        X_base = np.concatenate([X, X_mirrored], axis=0)
        y_base = np.concatenate([y_idx, y_idx], axis=0)
    else:
        X_base = X
        y_base = y_idx

    if copies_per_sample <= 0:
        perm = rng.permutation(len(X_base))
        return X_base[perm], y_base[perm]

    X_aug_list = [X_base]
    y_aug_list = [y_base]
    for _ in range(copies_per_sample):
        batch_aug = np.stack([augment_sequence(seq, rng) for seq in X_base], axis=0)
        X_aug_list.append(batch_aug)
        y_aug_list.append(y_base)

    X_combined = np.concatenate(X_aug_list, axis=0)
    y_combined = np.concatenate(y_aug_list, axis=0)

    perm = rng.permutation(len(X_combined))
    return X_combined[perm], y_combined[perm]


def compute_class_weights(y_idx, num_classes):
    counts = np.bincount(y_idx, minlength=num_classes)
    total = len(y_idx)
    return {
        cls_idx: float(total / (num_classes * max(1, count)))
        for cls_idx, count in enumerate(counts)
    }

# ARQUITECTURA BI-LSTM REGULARIZADA
def build_bilstm_model(num_classes):
    model = Sequential([
        Input(shape=(EXPECTED_SEQ_LENGTH, EXPECTED_FEATURES)),

        # 1. Proyeccion espacial: 454 -> 128 por frame
        SpatialDropout1D(0.15),
        Dense(128, activation="relu", kernel_regularizer=l2(1e-4)),
        LayerNormalization(),
        Dropout(0.30),

        # 2. Modelado temporal bidireccional
        Bidirectional(
            LSTM(64, return_sequences=True, kernel_regularizer=l2(1e-4))
        ),
        Dropout(0.35),

        Bidirectional(
            LSTM(64, return_sequences=False, kernel_regularizer=l2(1e-4))
        ),
        Dropout(0.35),

        # 3. Clasificador final
        Dense(64, activation="relu", kernel_regularizer=l2(1e-4)),
        Dropout(0.25),
        Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["categorical_accuracy"],
    )
    return model

# FORMATEO Y GRAFICAS
def format_confusion_matrix_text(cm, labels):
    col_w = max(8, max(len(lbl) for lbl in labels) + 2)
    header = " " * col_w + "".join(f"{lbl:>{col_w}}" for lbl in labels)
    lines = [header]
    for lbl, row in zip(labels, cm):
        lines.append(f"{lbl:<{col_w}}" + "".join(f"{int(v):>{col_w}}" for v in row))
    return "\n".join(lines)


def save_confusion_matrix_plot(cm, labels, out_path, title):
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(cm.astype(np.float64), row_sums, where=row_sums > 0) * 100.0

    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Porcentaje por clase real (%)", fontsize=10)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        title=title,
        ylabel="Clase real",
        xlabel="Clase predicha",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            pct = cm_pct[i, j]
            color = "white" if pct >= 55.0 else "black"
            ax.text(j, i, f"{val}\n({pct:.0f}%)", ha="center", va="center", color=color, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def save_training_curves_plot(history, out_path):
    fig = plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Val Loss")
    plt.title("Modelo Final (90/10) - Loss")
    plt.xlabel("Epoca")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(history.history["categorical_accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_categorical_accuracy"], label="Val Accuracy")
    plt.title("Modelo Final (90/10) - Accuracy")
    plt.xlabel("Epoca")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


# PIPELINE PRINCIPAL: 10-FOLD CV + MODELO FINAL 90/10
def main():
    model_path = str(LSTM_MODEL_DIR / "model.h5")
    labels_path = str(LSTM_MODEL_DIR / "labels.txt")
    report_path = str(LSTM_REPORTS_DIR / "training_report.txt")
    curves_path = str(LSTM_REPORTS_DIR / "training_curves.png")
    report_dir = os.path.dirname(report_path)
    cm_plot_path = os.path.join(report_dir, "confusion_matrix_10fold.png")
    csv_path = os.path.join(report_dir, "cv_10fold_results.csv")

    for p in (model_path, labels_path, report_path, curves_path):
        ensure_parent_dir(p)

    if not os.path.isfile(DATASET_10FOLD_PATH):
        raise FileNotFoundError(
            f"No se encontro el dataset estratificado: {DATASET_10FOLD_PATH}. "
            "Ejecuta splits.py primero."
        )

    data = np.load(DATASET_10FOLD_PATH, allow_pickle=False)
    X_all = data["x"].astype(np.float32)
    y_all = data["y"].astype(np.int32)
    folds_all = data["folds"].astype(np.int32)
    actions = data["labels"].tolist()
    sessions_all = data["sessions"].astype(str)
    sources_all = data["sources"].astype(str)

    num_classes = len(actions)
    n_total = len(X_all)

    if X_all.ndim != 3 or X_all.shape[1:] != (EXPECTED_SEQ_LENGTH, EXPECTED_FEATURES):
        raise ValueError(
            f"Forma inesperada en X: {X_all.shape}. Se esperaba (N, {EXPECTED_SEQ_LENGTH}, {EXPECTED_FEATURES})."
        )
    if not np.all(np.isfinite(X_all)):
        raise ValueError("El dataset contiene valores NaN o infinitos.")

    print("=" * 72)
    print(f"INICIANDO STRATIFIED {N_FOLDS}-FOLD CV (80% TRAIN / 10% VAL / 10% TEST)")
    print("=" * 72)
    print(f"Dataset:  {DATASET_10FOLD_PATH}")
    print(f"Muestras: {n_total} | Clases ({num_classes}): {actions}")
    print(f"Aumentacion en Train: espejo={MIRROR_AUGMENT}, copias_cinematicas={AUGMENT_COPIES_PER_SAMPLE}")

    fold_rows = []
    oof_true = []
    oof_pred = []
    oof_conf = []
    oof_true_mir = []
    oof_pred_mir = []
    oof_conf_mir = []
    misclassified = []

    for test_fold in range(N_FOLDS):
        val_fold = (test_fold + 1) % N_FOLDS

        test_mask = folds_all == test_fold
        val_mask = folds_all == val_fold
        train_mask = ~(test_mask | val_mask)

        X_tr, y_tr = X_all[train_mask], y_all[train_mask]
        X_va, y_va = X_all[val_mask], y_all[val_mask]
        X_te, y_te = X_all[test_mask], y_all[test_mask]
        sess_te = sessions_all[test_mask]
        src_te = sources_all[test_mask]

        # Aumentacion estrictamente dentro de Train
        X_tr_aug, y_tr_aug = build_augmented_train_set(
            X_tr,
            y_tr,
            mirror_augment=MIRROR_AUGMENT,
            copies_per_sample=AUGMENT_COPIES_PER_SAMPLE,
            seed=SEED + test_fold,
        )
        class_weight = compute_class_weights(y_tr_aug, num_classes)

        Y_tr_cat = to_categorical(y_tr_aug, num_classes=num_classes).astype(np.float32)
        Y_va_cat = to_categorical(y_va, num_classes=num_classes).astype(np.float32)
        Y_te_cat = to_categorical(y_te, num_classes=num_classes).astype(np.float32)

        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(SEED + test_fold)
        model = build_bilstm_model(num_classes)

        callbacks = [
            EarlyStopping(
                monitor="val_loss",
                patience=30,
                restore_best_weights=True,
                verbose=0,
            ),
            ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=10,
                min_lr=1e-5,
                verbose=0,
            ),
        ]

        history = model.fit(
            X_tr_aug,
            Y_tr_cat,
            validation_data=(X_va, Y_va_cat),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=CV_FIT_VERBOSE,
        )

        best_epoch = int(np.argmin(history.history["val_loss"])) + 1
        best_val_loss = float(np.min(history.history["val_loss"]))
        best_val_acc = float(history.history["val_categorical_accuracy"][best_epoch - 1])

        # Evaluacion en Test original (inedito)
        test_loss, _ = model.evaluate(X_te, Y_te_cat, batch_size=BATCH_SIZE, verbose=0)
        probs = model.predict(X_te, batch_size=BATCH_SIZE, verbose=0)
        preds = np.argmax(probs, axis=1)
        confs = np.max(probs, axis=1)

        test_acc = float(accuracy_score(y_te, preds))
        test_macro_f1 = float(f1_score(y_te, preds, average="macro", zero_division=0))

        # Evaluacion en Test espejo (simetria ambidiestra)
        X_te_mir = np.stack([mirror_sequence(seq) for seq in X_te], axis=0)
        test_loss_mir, _ = model.evaluate(X_te_mir, Y_te_cat, batch_size=BATCH_SIZE, verbose=0)
        probs_mir = model.predict(X_te_mir, batch_size=BATCH_SIZE, verbose=0)
        preds_mir = np.argmax(probs_mir, axis=1)
        confs_mir = np.max(probs_mir, axis=1)

        test_acc_mir = float(accuracy_score(y_te, preds_mir))
        test_macro_f1_mir = float(f1_score(y_te, preds_mir, average="macro", zero_division=0))

        fold_rows.append({
            "fold_test": f"F{test_fold}",
            "fold_val": f"F{val_fold}",
            "n_train_orig": len(X_tr),
            "n_train_aug": len(X_tr_aug),
            "n_val": len(X_va),
            "n_test": len(X_te),
            "best_epoch": best_epoch,
            "val_loss": round(best_val_loss, 4),
            "val_acc": round(best_val_acc, 4),
            "test_loss": round(float(test_loss), 4),
            "test_acc": round(test_acc, 4),
            "test_macro_f1": round(test_macro_f1, 4),
            "test_loss_mirror": round(float(test_loss_mir), 4),
            "test_acc_mirror": round(test_acc_mir, 4),
            "test_macro_f1_mirror": round(test_macro_f1_mir, 4),
        })

        oof_true.extend(y_te.tolist())
        oof_pred.extend(preds.tolist())
        oof_conf.extend(confs.tolist())
        oof_true_mir.extend(y_te.tolist())
        oof_pred_mir.extend(preds_mir.tolist())
        oof_conf_mir.extend(confs_mir.tolist())

        for t_idx, p_idx, c_val, s_id, src_name in zip(y_te, preds, confs, sess_te, src_te):
            if t_idx != p_idx:
                misclassified.append(
                    f"  [F{test_fold}] {src_name} ({s_id}) | Real: {actions[t_idx]} -> "
                    f"Pred: {actions[p_idx]} (conf: {c_val:.4f})"
                )

        print(
            f"Ronda {test_fold + 1:>2}/{N_FOLDS} (Test=F{test_fold}, Val=F{val_fold}) | "
            f"Mejor epoca: {best_epoch:>3} | Val Loss: {best_val_loss:.4f} | "
            f"Test Acc: {test_acc * 100:6.2f}% | Macro F1: {test_macro_f1:.4f} | "
            f"Espejo Acc: {test_acc_mir * 100:6.2f}%"
        )

    # ESTADISTICAS GLOBALES 10-FOLD CV
    df_folds = pd.DataFrame(fold_rows)
    df_folds.to_csv(csv_path, index=False, encoding="utf-8")

    accs = df_folds["test_acc"].to_numpy(dtype=np.float64)
    f1s = df_folds["test_macro_f1"].to_numpy(dtype=np.float64)
    losses = df_folds["test_loss"].to_numpy(dtype=np.float64)
    accs_mir = df_folds["test_acc_mirror"].to_numpy(dtype=np.float64)
    f1s_mir = df_folds["test_macro_f1_mirror"].to_numpy(dtype=np.float64)
    losses_mir = df_folds["test_loss_mirror"].to_numpy(dtype=np.float64)

    mean_acc, std_acc = float(np.mean(accs)), float(np.std(accs, ddof=1))
    mean_f1, std_f1 = float(np.mean(f1s)), float(np.std(f1s, ddof=1))
    mean_loss, std_loss = float(np.mean(losses)), float(np.std(losses, ddof=1))

    mean_acc_mir, std_acc_mir = float(np.mean(accs_mir)), float(np.std(accs_mir, ddof=1))
    mean_f1_mir, std_f1_mir = float(np.mean(f1s_mir)), float(np.std(f1s_mir, ddof=1))
    mean_loss_mir, std_loss_mir = float(np.mean(losses_mir)), float(np.std(losses_mir, ddof=1))

    # Prueba t de Student de una muestra (vs 80%) e IC 95%
    se_acc = std_acc / np.sqrt(N_FOLDS)
    t_crit = float(stats.t.ppf(0.975, df=N_FOLDS - 1))
    ci_low = (mean_acc - t_crit * se_acc) * 100.0
    ci_high = (mean_acc + t_crit * se_acc) * 100.0

    t_stat, p_two = stats.ttest_1samp(accs, popmean=HYPOTHESIS_TARGET)
    t_stat = float(t_stat)
    p_two = float(p_two)
    p_one = (p_two / 2.0) if t_stat > 0 else (1.0 - p_two / 2.0)

    # Metricas acumuladas Out-Of-Fold (260 secuencias originales)
    oof_true_arr = np.asarray(oof_true, dtype=np.int32)
    oof_pred_arr = np.asarray(oof_pred, dtype=np.int32)
    oof_conf_arr = np.asarray(oof_conf, dtype=np.float32)

    oof_acc = float(accuracy_score(oof_true_arr, oof_pred_arr))
    oof_macro_f1 = float(f1_score(oof_true_arr, oof_pred_arr, average="macro", zero_division=0))
    oof_weighted_f1 = float(f1_score(oof_true_arr, oof_pred_arr, average="weighted", zero_division=0))
    correct_mask = oof_true_arr == oof_pred_arr

    conf_all = float(np.mean(oof_conf_arr))
    conf_ok = float(np.mean(oof_conf_arr[correct_mask])) if np.any(correct_mask) else 0.0
    conf_err = float(np.mean(oof_conf_arr[~correct_mask])) if np.any(~correct_mask) else 0.0

    thr_mask = oof_conf_arr >= CONFIDENCE_THRESHOLD
    thr_cov = float(np.mean(thr_mask) * 100.0)
    thr_acc = float(accuracy_score(oof_true_arr[thr_mask], oof_pred_arr[thr_mask])) if np.any(thr_mask) else 0.0

    cls_rep = classification_report(
        oof_true_arr,
        oof_pred_arr,
        target_names=actions,
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(oof_true_arr, oof_pred_arr, labels=list(range(num_classes)))
    cm_text = format_confusion_matrix_text(cm, actions)

    save_confusion_matrix_plot(
        cm,
        actions,
        cm_plot_path,
        title=f"Matriz de Confusion Acumulada - Bi-LSTM 10-Fold CV (n = {n_total})",
    )

    # ENTRENAMIENTO DEL MODELO FINAL (90% TRAIN / 10% VAL)
    print("\n" + "=" * 72)
    print("ENTRENANDO MODELO FINAL DE PRODUCCION (90% TRAIN: F1-F9 | 10% VAL: F0)")
    print("=" * 72)

    final_val_mask = folds_all == 0
    final_train_mask = ~final_val_mask

    X_f_tr, y_f_tr = X_all[final_train_mask], y_all[final_train_mask]
    X_f_va, y_f_va = X_all[final_val_mask], y_all[final_val_mask]

    X_f_tr_aug, y_f_tr_aug = build_augmented_train_set(
        X_f_tr,
        y_f_tr,
        mirror_augment=MIRROR_AUGMENT,
        copies_per_sample=AUGMENT_COPIES_PER_SAMPLE,
        seed=SEED + 100,
    )
    final_class_weight = compute_class_weights(y_f_tr_aug, num_classes)

    Y_f_tr_cat = to_categorical(y_f_tr_aug, num_classes=num_classes).astype(np.float32)
    Y_f_va_cat = to_categorical(y_f_va, num_classes=num_classes).astype(np.float32)

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)
    final_model = build_bilstm_model(num_classes)
    final_model.summary()

    final_callbacks = [
        ModelCheckpoint(
            filepath=model_path,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=30,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=10,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    final_history = final_model.fit(
        X_f_tr_aug,
        Y_f_tr_cat,
        validation_data=(X_f_va, Y_f_va_cat),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=final_class_weight,
        callbacks=final_callbacks,
        verbose=FINAL_FIT_VERBOSE,
    )

    if not os.path.isfile(model_path):
        final_model.save(model_path)

    with open(labels_path, "w", encoding="utf-8") as f:
        f.write("\n".join(actions) + "\n")

    save_training_curves_plot(final_history, curves_path)

    final_best_ep = int(np.argmin(final_history.history["val_loss"])) + 1
    final_best_vloss = float(np.min(final_history.history["val_loss"]))
    final_best_vacc = float(final_history.history["val_categorical_accuracy"][final_best_ep - 1])
    final_best_tacc = float(final_history.history["categorical_accuracy"][final_best_ep - 1])

    # REPORTE COMPLETO EN TEXTO
    fold_table_lines = [
        "Fold  Val   Epoca   ValLoss   TestLoss   TestAcc   MacroF1   AccEspejo",
        "-" * 72,
    ]
    for r in fold_rows:
        fold_table_lines.append(
            f"{r['fold_test']:<5} {r['fold_val']:<5} {r['best_epoch']:>5}   "
            f"{r['val_loss']:>7.4f}   {r['test_loss']:>8.4f}   "
            f"{r['test_acc'] * 100:>6.2f}%   {r['test_macro_f1']:>7.4f}   "
            f"{r['test_acc_mirror'] * 100:>8.2f}%"
        )

    errors_block = (
        "\n".join(misclassified)
        if misclassified
        else "  Ningun error: 100% de aciertos sobre las 260 secuencias."
    )

    report_text = "\n".join([
        "=== REPORTE DE ENTRENAMIENTO Y EVALUACION ALIS (BI-LSTM - STRATIFIED 10-FOLD CV) ===",
        "",
        f"Dataset:                    {DATASET_10FOLD_PATH}",
        f"Clases ({num_classes}):                 {actions}",
        f"Forma de entrada:           ({EXPECTED_SEQ_LENGTH}, {EXPECTED_FEATURES})",
        f"Total de secuencias:        {n_total} (esquema 80% Train / 10% Val / 10% Test por ronda)",
        f"Aumentacion en Train:       Espejo={MIRROR_AUGMENT} | Copias cinematicas={AUGMENT_COPIES_PER_SAMPLE}",
        f"Hiperparametros:            epochs={EPOCHS}, batch={BATCH_SIZE}, lr={LEARNING_RATE}, label_smoothing=0.05, L2=1e-4",
        "",
        "--- Resultados por Pliegue (10-Fold CV) ---",
        *fold_table_lines,
        "",
        "--- Resumen Estadistico (Original - Media +/- DE muestral, k = 10) ---",
        f"Test Accuracy:              {mean_acc * 100:.2f}% +/- {std_acc * 100:.2f}%",
        f"Test Macro F1:              {mean_f1:.4f} +/- {std_f1:.4f}",
        f"Test Loss:                  {mean_loss:.4f} +/- {std_loss:.4f}",
        f"IC 95% (Accuracy):          [{ci_low:.2f}%, {ci_high:.2f}%]",
        f"Prueba t vs {HYPOTHESIS_TARGET * 100:.0f}%:            t = {t_stat:.4f} | p-valor (unilateral >80%) = {p_one:.6f} | p-valor (bilateral) = {p_two:.6f}",
        "",
        "--- Verificacion de Simetria Ambidiestra (Test Espejo, k = 10) ---",
        f"Test Accuracy (espejo):     {mean_acc_mir * 100:.2f}% +/- {std_acc_mir * 100:.2f}%",
        f"Test Macro F1 (espejo):     {mean_f1_mir:.4f} +/- {std_f1_mir:.4f}",
        f"Test Loss (espejo):         {mean_loss_mir:.4f} +/- {std_loss_mir:.4f}",
        "",
        f"--- Metricas Acumuladas Out-Of-Fold (Original, n = {n_total}) ---",
        f"Aciertos / Total:           {int(np.sum(correct_mask))} / {n_total}",
        f"Accuracy global:            {oof_acc * 100:.2f}% ({oof_acc:.4f})",
        f"Macro F1-Score:             {oof_macro_f1:.4f}",
        f"Weighted F1-Score:          {oof_weighted_f1:.4f}",
        f"Confianza media global:     {conf_all:.4f}",
        f"Confianza media aciertos:   {conf_ok:.4f}",
        f"Confianza media errores:    {conf_err:.4f}",
        f"Con umbral >= {CONFIDENCE_THRESHOLD:.2f}:         Accuracy = {thr_acc * 100:.2f}% (cobertura: {thr_cov:.1f}%)",
        "",
        "--- Reporte por Clase (Acumulado 10-Fold, Original) ---",
        cls_rep,
        "--- Matriz de Confusion Acumulada (Filas: Real | Columnas: Predicho) ---",
        cm_text,
        "",
        f"--- Detalle de Muestras Fallidas ({len(misclassified)}) ---",
        errors_block,
        "",
        "--- Modelo Final de Produccion (90% Train: F1-F9 | 10% Val: F0) ---",
        f"Train original / aumentado: {len(X_f_tr)} / {len(X_f_tr_aug)}",
        f"Val (F0, sin tocar):        {len(X_f_va)}",
        f"Epocas ejecutadas:          {len(final_history.history['loss'])}",
        f"Mejor epoca:                {final_best_ep}",
        f"Mejor Val Loss:             {final_best_vloss:.4f}",
        f"Mejor Val Accuracy:         {final_best_vacc * 100:.2f}% ({final_best_vacc:.4f})",
        f"Train Accuracy (mejor ep.): {final_best_tacc * 100:.2f}% ({final_best_tacc:.4f})",
        f"Modelo guardado en:         {model_path}",
        f"Etiquetas guardadas en:     {labels_path}",
        f"Curvas guardadas en:        {curves_path}",
        f"Matriz PNG guardada en:     {cm_plot_path}",
        f"CSV por pliegue en:         {csv_path}",
    ])

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text + "\n")

    print("\n" + report_text)


if __name__ == "__main__":
    main()