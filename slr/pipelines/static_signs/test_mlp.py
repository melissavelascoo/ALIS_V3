import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score)

from paths import (MLP_DATASET_DIR, MLP_MODEL_DIR,MLP_REPORTS_DIR)

dataset_test_path = MLP_DATASET_DIR / "test_images"
labels_path = MLP_MODEL_DIR / "labels.txt"
model_path = MLP_MODEL_DIR / "model.h5"
test_report_path = MLP_REPORTS_DIR / "test_report.txt"

# CONFIGURACION
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
MIN_DETECTION_CONFIDENCE = 0.5
NO_PRED_LABEL = "SIN_PREDICCION"

FEATURE_COLS = [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
CM_IMAGE_PATH = test_report_path.parent / "matriz_confusion_alis.png"

# UTILIDADES DE LECTURA, NORMALIZACION Y GRAFICO
def read_image_safe(img_path, cv2_mod):
    """Lee imagenes en Windows aunque la ruta tenga tildes o espacios."""
    data = np.fromfile(str(img_path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2_mod.imdecode(data, cv2_mod.IMREAD_COLOR)


def normalize_landmarks(coords_63):
    """Centra en la muneca (0) y escala por la distancia maxima desde el origen."""
    pts = np.asarray(coords_63, dtype=np.float32).reshape(21, 3)
    if not np.all(np.isfinite(pts)):
        return None
    pts = pts - pts[0]
    scale = float(np.max(np.linalg.norm(pts, axis=1)))
    if not np.isfinite(scale) or scale <= 1e-4:
        return None
    return (pts / scale).flatten()


def load_from_images(root_dir, classes, label_to_idx):
    """Recorre root_dir/<CLASE>/ (con o sin subcarpetas de sesion) y extrae 63 coords."""
    import cv2
    import mediapipe as mp

    class_dirs = sorted([d for d in root_dir.iterdir() if d.is_dir()])
    if not class_dirs:
        raise RuntimeError(f"No se encontraron subcarpetas por clase en: {root_dir}")

    ignored_dirs = [d.name for d in class_dirs if d.name.strip().upper() not in label_to_idx]
    valid_dirs = [d for d in class_dirs if d.name.strip().upper() in label_to_idx]
    if not valid_dirs:
        raise RuntimeError(
            f"Ninguna subcarpeta en {root_dir} coincide con las clases del modelo: {classes}"
        )

    valid_vectors = []
    valid_y_true = []
    records = []
    total_items = 0
    failed_read = 0
    sin_prediccion = 0

    mp_hands = mp.solutions.hands
    print(f"Modo detectado: IMAGENES ({root_dir})")
    if ignored_dirs:
        print(f"Carpetas omitidas (no estan en el modelo): {sorted(ignored_dirs)}")

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
    ) as hands:
        for class_dir in valid_dirs:
            label = class_dir.name.strip().upper()
            images = sorted(
                [p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in VALID_EXTS]
            )
            cls_ok = 0

            for img_path in images:
                total_items += 1
                image = read_image_safe(img_path, cv2)
                if image is None:
                    failed_read += 1
                    continue

                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                results = hands.process(image_rgb)

                if not results.multi_hand_landmarks:
                    sin_prediccion += 1
                    records.append((label, None))
                    continue

                coords = []
                for lm in results.multi_hand_landmarks[0].landmark:
                    coords.extend([lm.x, lm.y, lm.z])

                norm_vec = normalize_landmarks(coords)
                if norm_vec is None:
                    sin_prediccion += 1
                    records.append((label, None))
                    continue

                records.append((label, len(valid_vectors)))
                valid_vectors.append(norm_vec)
                valid_y_true.append(label_to_idx[label])
                cls_ok += 1

            print(f"  [{label}] Manos detectadas: {cls_ok}/{len(images)}")

    notes = []
    if ignored_dirs:
        notes.append(f"Carpetas omitidas: {sorted(ignored_dirs)}")

    return {
        "mode": "IMAGENES (end-to-end con MediaPipe Hands)",
        "total_items": total_items,
        "failed_read": failed_read,
        "sin_prediccion": sin_prediccion,
        "valid_vectors": valid_vectors,
        "valid_y_true": valid_y_true,
        "records": records,
        "notes": notes,
    }


def load_from_csv(csv_path, classes, label_to_idx):
    """Carga CSV con encabezado (x0..z20) o backup de 65 columnas sin encabezado."""
    lines = [ln.strip() for ln in csv_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"El CSV esta vacio: {csv_path}")

    has_header = "label" in [col.strip().lower() for col in lines[0].split(",")]
    if has_header:
        df = pd.read_csv(csv_path)
    else:
        df = pd.read_csv(csv_path, header=None)
        if df.shape[1] != 65:
            raise ValueError(
                f"CSV sin encabezado con {df.shape[1]} columnas (se esperaban 65: label, session + 63 coords)."
            )
        df.columns = ["label", "session"] + FEATURE_COLS

    missing = [c for c in ["label"] + FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas en el CSV: {missing[:10]} (total: {len(missing)}).")

    df["label"] = df["label"].astype(str).str.strip().str.upper()
    ignored_labels = sorted(set(df["label"].unique()) - set(classes))
    before_filter = len(df)
    df = df[df["label"].isin(classes)].reset_index(drop=True)
    ignored_rows = before_filter - len(df)

    if df.empty:
        raise ValueError("No quedaron filas validas tras filtrar las clases del modelo.")

    df[FEATURE_COLS] = df[FEATURE_COLS].apply(pd.to_numeric, errors="coerce")
    df[FEATURE_COLS] = df[FEATURE_COLS].replace([np.inf, -np.inf], np.nan)

    raw_vals = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    finite_vals = raw_vals[np.isfinite(raw_vals)]
    notes = []
    if ignored_rows > 0:
        notes.append(f"Filas omitidas ({ignored_rows}) de clases fuera del modelo: {ignored_labels}")
    if finite_vals.size > 0 and float(np.max(np.abs(finite_vals))) > 2.0:
        notes.append(
            "AVISO: Las coordenadas parecen estar en pixeles (max abs > 2.0). "
            "Si provienen de imagenes no cuadradas, la relacion de aspecto puede diferir de MediaPipe [0, 1]."
        )

    valid_vectors = []
    valid_y_true = []
    records = []
    sin_prediccion = 0

    for label, row_coords in zip(df["label"].tolist(), raw_vals):
        norm_vec = normalize_landmarks(row_coords)
        if norm_vec is None:
            sin_prediccion += 1
            records.append((label, None))
            continue
        records.append((label, len(valid_vectors)))
        valid_vectors.append(norm_vec)
        valid_y_true.append(label_to_idx[label])

    print(f"Modo detectado: CSV ({csv_path})")
    return {
        "mode": "CSV de landmarks (63 coordenadas renormalizadas)",
        "total_items": len(df),
        "failed_read": 0,
        "sin_prediccion": sin_prediccion,
        "valid_vectors": valid_vectors,
        "valid_y_true": valid_y_true,
        "records": records,
        "notes": notes,
    }


def save_confusion_matrix(cm, labels, output_path):
    """Guarda la matriz de confusion como imagen PNG a 300 dpi."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("NOTA: matplotlib no esta instalado; se omitio la matriz de confusion.")
        return

    size = max(8, len(labels) * 0.62)
    plt.figure(figsize=(size, size * 0.88))
    font_cell = 7 if len(labels) > 15 else 9

    try:
        import seaborn as sns

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=labels,
            yticklabels=labels,
            annot_kws={"size": font_cell},
            cbar_kws={"shrink": 0.8},
        )
    except ImportError:
        plt.imshow(cm, interpolation="nearest", cmap="Blues")
        plt.colorbar(shrink=0.8)
        ticks = np.arange(len(labels))
        plt.xticks(ticks, labels, rotation=45 if len(labels) > 15 else 0, fontsize=8)
        plt.yticks(ticks, labels, fontsize=8)
        thresh = cm.max() / 2.0 if cm.size else 0
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j] > 0:
                    plt.text(
                        j,
                        i,
                        str(cm[i, j]),
                        ha="center",
                        va="center",
                        fontsize=font_cell,
                        color="white" if cm[i, j] > thresh else "black",
                    )

    plt.title("Matriz de Confusión - Evaluación Externa ALIS (MLP)")
    plt.xlabel("Seña predicha")
    plt.ylabel("Seña real")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

# EVALUACION PRINCIPAL
def run_external_evaluation():
    for path in (dataset_test_path, model_path, labels_path):
        if not path.exists():
            raise FileNotFoundError(f"Falta el archivo o carpeta requerido: {path}")

    test_report_path.parent.mkdir(parents=True, exist_ok=True)

    model = tf.keras.models.load_model(str(model_path))
    classes = [
        line.strip().upper()
        for line in labels_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    num_classes = len(classes)
    label_to_idx = {label: idx for idx, label in enumerate(classes)}

    if dataset_test_path.is_dir():
        data = load_from_images(dataset_test_path, classes, label_to_idx)
    else:
        data = load_from_csv(dataset_test_path, classes, label_to_idx)

    records = data["records"]
    if not records:
        raise RuntimeError("No se pudo evaluar ninguna muestra valida.")

    valid_vectors = data["valid_vectors"]
    sin_pred = data["sin_prediccion"]
    evaluated_total = len(records)
    detected_total = len(valid_vectors)
    detection_rate = (detected_total / evaluated_total) * 100.0

    if detected_total > 0:
        x_valid = np.stack(valid_vectors, axis=0)
        y_true_idx = np.asarray(data["valid_y_true"], dtype=np.int32)
        y_true_cat = tf.keras.utils.to_categorical(y_true_idx, num_classes)

        test_loss, acc_detected = model.evaluate(x_valid, y_true_cat, verbose=0)
        y_pred_probs = model.predict(x_valid, verbose=0)
        y_pred_idx = np.argmax(y_pred_probs, axis=1)
        present_det_idx = sorted(set(y_true_idx.tolist()))
        f1_detected = float(
            f1_score(y_true_idx, y_pred_idx, labels=present_det_idx, average="macro", zero_division=0)
        )
    else:
        test_loss = float("nan")
        acc_detected = 0.0
        f1_detected = 0.0
        y_pred_idx = np.array([], dtype=np.int32)

    y_true_all = []
    y_pred_all = []
    for true_label, valid_pos in records:
        y_true_all.append(true_label)
        y_pred_all.append(NO_PRED_LABEL if valid_pos is None else classes[int(y_pred_idx[valid_pos])])

    present_classes = [c for c in classes if c in set(y_true_all)]
    absent_classes = [c for c in classes if c not in set(y_true_all)]

    acc_global = float(accuracy_score(y_true_all, y_pred_all))
    f1_global = float(
        f1_score(y_true_all, y_pred_all, labels=present_classes, average="macro", zero_division=0)
    )
    cls_report = classification_report(
        y_true_all,
        y_pred_all,
        labels=present_classes,
        digits=4,
        zero_division=0,
    )

    cm_labels = present_classes + ([NO_PRED_LABEL] if sin_pred > 0 else [])
    cm = confusion_matrix(y_true_all, y_pred_all, labels=cm_labels)
    save_confusion_matrix(cm, cm_labels, CM_IMAGE_PATH)

    extra_lines = list(data["notes"])
    if absent_classes:
        extra_lines.append(f"Clases del modelo ausentes en este dataset: {absent_classes}")

    report_lines = [
        "=== REPORTE DE EVALUACION MODELO ALIS (MLP) ===",
        "",
        f"Modo de evaluacion:         {data['mode']}",
        f"Fuente evaluada:            {dataset_test_path}",
        f"Modelo evaluado:            {model_path}",
        f"Clases evaluadas:           {len(present_classes)} / {num_classes}",
        f"Total elementos leidos:     {data['total_items']}",
        f"Errores de lectura:         {data['failed_read']}",
        f"Manos detectadas (OK):      {detected_total} ({detection_rate:.2f}%)",
        f"Sin prediccion:             {sin_pred} ({100.0 - detection_rate:.2f}%)",
        "",
        "--- Metricas Globales (incluye SIN_PREDICCION como fallo) ---",
        f"Exactitud global:           {acc_global:.4f} ({acc_global * 100:.2f}%)",
        f"Macro F1 global:            {f1_global:.4f}",
        "",
        "--- Metricas sobre Manos Detectadas ---",
        f"Test Loss:                  {test_loss:.4f}",
        f"Test Accuracy:              {acc_detected:.4f} ({acc_detected * 100:.2f}%)",
        f"Test Macro F1:              {f1_detected:.4f}",
        *(["", "--- Notas ---", *extra_lines] if extra_lines else []),
        "",
        "--- Reporte por Clase ---",
        cls_report.strip(),
        "",
        "--- Matriz de Confusion (filas=real, cols=predicho) ---",
        pd.DataFrame(cm, index=cm_labels, columns=cm_labels).to_string(),
        "",
        f"Matriz guardada en:         {CM_IMAGE_PATH}",
    ]

    report_text = "\n".join(report_lines)
    test_report_path.write_text(report_text, encoding="utf-8")
    print("\n" + report_text)
    print(f"\nReporte guardado en: {test_report_path}")


if __name__ == "__main__":
    run_external_evaluation()