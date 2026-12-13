import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tensorflow.keras import callbacks, layers, models, regularizers

from paths import ( MLP_DATASET_DIR, MLP_MODEL_DIR, MLP_SPLITS_DIR, MLP_REPORTS_DIR)

clean_csv = MLP_DATASET_DIR / "landmarks_clean.csv"
labels_path = MLP_MODEL_DIR / "labels.txt"
model_path = MLP_MODEL_DIR / "model.h5"
training_curves = MLP_REPORTS_DIR / "training_curves.png"
training_report = MLP_REPORTS_DIR / "training_report.txt"

# CONFIGURACION E HIPERPARAMETROS
SEED = 42
tf.keras.utils.set_random_seed(SEED)

EPOCHS = 120
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
L2_LAMBDA = 1e-4

# Clases excluidas: J y Z (dinamicas en Bi-LSTM), 0 (equivalente visual a O)
EXCLUDED_CLASSES = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "J", "Z"}

# Umbral de exactitud de la hipotesis (H: Accuracy >= 80%)
HYPOTHESIS_THRESHOLD = 0.80

# Entrena el modelo definitivo (9 sesiones Train + 1 Val) tras evaluar LOSO
TRAIN_FINAL_MODEL = True
FINAL_VAL_SESSION = "P10"

# Guarda los .h5 temporales de cada pliegue en reports/loso_folds/ (False ahorra disco)
SAVE_FOLD_MODELS = False

FEATURE_COLS = [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
LOSO_CONFUSION_MATRIX_PATH = training_report.parent / "loso_confusion_matrix.png"

model_path.parent.mkdir(parents=True, exist_ok=True)
labels_path.parent.mkdir(parents=True, exist_ok=True)
training_report.parent.mkdir(parents=True, exist_ok=True)
training_curves.parent.mkdir(parents=True, exist_ok=True)

# UTILIDADES DE PREPARACION, ARQUITECTURA Y GRAFICOS
def clean_and_filter_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza etiquetas/sesiones y descarta las clases en EXCLUDED_CLASSES."""
    df = df.copy()
    df["label"] = df["label"].astype(str).str.strip().str.upper()
    if "session" in df.columns:
        df["session"] = df["session"].astype(str).str.strip()
    return df[~df["label"].isin(EXCLUDED_CLASSES)].reset_index(drop=True)


def prepare_train_val(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    classes: list[str],
    label_to_idx: dict[str, int],
    seed: int,
):
    """Prepara tensores y aplica espejo horizontal exclusivamente en Train."""
    num_classes = len(classes)

    unknown_val = set(val_df["label"].unique()) - set(classes)
    if unknown_val:
        raise ValueError(
            f"Validation contiene clases no presentes en Train: {sorted(unknown_val)}."
        )

    x_train = train_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_train = tf.keras.utils.to_categorical(
        train_df["label"].map(label_to_idx).to_numpy(), num_classes
    )

    # Data Augmentation: espejo horizontal sobre eje X (origen en muneca)
    x_train_mirror = x_train.copy().reshape(-1, 21, 3)
    x_train_mirror[:, :, 0] *= -1.0
    x_train_mirror = x_train_mirror.reshape(-1, 63)

    x_train = np.concatenate([x_train, x_train_mirror], axis=0)
    y_train = np.concatenate([y_train, y_train], axis=0)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x_train))
    x_train = x_train[perm]
    y_train = y_train[perm]

    x_val = val_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y_val = tf.keras.utils.to_categorical(
        val_df["label"].map(label_to_idx).to_numpy(), num_classes
    )

    return x_train, y_train, x_val, y_val


def build_mlp(num_classes: int) -> tf.keras.Model:
    """Construye el MLP ligero de 63 coordenadas para senas estaticas."""
    model = models.Sequential([
        layers.Input(shape=(63,)),
        layers.Dense(
            128,
            activation="relu",
            kernel_regularizer=regularizers.l2(L2_LAMBDA),
        ),
        layers.Dropout(0.30),
        layers.Dense(
            64,
            activation="relu",
            kernel_regularizer=regularizers.l2(L2_LAMBDA),
        ),
        layers.Dropout(0.20),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_single_run(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    checkpoint_path=None,
    verbose: int = 0,
):
    """Entrena una instancia del MLP con EarlyStopping y ReduceLROnPlateau."""
    tf.keras.backend.clear_session()
    model = build_mlp(num_classes)

    cb_list = [
        callbacks.EarlyStopping(
            monitor="val_loss",
            patience=15,
            restore_best_weights=True,
            verbose=verbose,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=7,
            min_lr=1e-5,
            verbose=verbose,
        ),
    ]

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        cb_list.append(
            callbacks.ModelCheckpoint(
                filepath=str(checkpoint_path),
                monitor="val_loss",
                save_best_only=True,
                verbose=verbose,
            )
        )

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=cb_list,
        verbose=verbose,
    )
    return model, history


def save_confusion_matrix(cm: np.ndarray, classes: list[str], output_path) -> None:
    """Guarda la matriz de confusion acumulada en formato PNG (300 dpi)."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("NOTA: matplotlib no esta instalado; se omitio la matriz de confusion.")
        return

    plt.figure(figsize=(15, 13))
    try:
        import seaborn as sns

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=classes,
            yticklabels=classes,
            annot_kws={"size": 7},
            cbar_kws={"shrink": 0.8},
        )
    except ImportError:
        plt.imshow(cm, interpolation="nearest", cmap="Blues")
        plt.colorbar(shrink=0.8)
        ticks = np.arange(len(classes))
        plt.xticks(ticks, classes, fontsize=8)
        plt.yticks(ticks, classes, fontsize=8)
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
                        fontsize=6,
                        color="white" if cm[i, j] > thresh else "black",
                    )

    plt.title(f"Matriz de Confusión Acumulada LOSO - ALIS MLP ({len(classes)} clases)")
    plt.xlabel("Seña predicha")
    plt.ylabel("Seña real")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def format_hypothesis_test(acc_values: np.ndarray, threshold: float) -> list[str]:
    """Ejecuta prueba t de una muestra (H0: mu < threshold vs H1: mu >= threshold)."""
    n = len(acc_values)
    mean_acc = float(np.mean(acc_values))
    std_acc = float(np.std(acc_values, ddof=1)) if n > 1 else 0.0

    lines = [
        f"--- Contrastacion de Hipotesis (H1: Accuracy >= {threshold * 100:.0f}%) ---",
        f"Corridas independientes (n): {n}",
        f"Media muestral:              {mean_acc:.4f} ({mean_acc * 100:.2f}%)",
        f"Desviacion estandar (DE):    {std_acc:.4f} ({std_acc * 100:.2f}%)",
    ]

    if n < 2:
        lines.append("Nota: se requieren al menos 2 pliegues para la prueba t.")
        return lines

    if std_acc == 0.0:
        verdict = "Cumple" if mean_acc >= threshold else "No cumple"
        lines.append(f"DE = 0.0000 (todas las corridas iguales). Resultado: {verdict}.")
        return lines

    try:
        from scipy import stats

        t_stat, p_val = stats.ttest_1samp(
            acc_values, popmean=threshold, alternative="greater"
        )
        se = std_acc / np.sqrt(n)
        ci_low, ci_high = stats.t.interval(0.95, df=n - 1, loc=mean_acc, scale=se)
        decision = (
            "Se rechaza H0 (exactitud significativamente >= umbral, alpha = 0.05)"
            if p_val < 0.05
            else "No se rechaza H0 (p >= 0.05)"
        )
        lines.extend([
            f"IC 95% de la media:          [{ci_low:.4f}, {ci_high:.4f}]",
            f"Estadistico t (gl = {n - 1}):      {t_stat:.4f}",
            f"p-valor (una cola):          {p_val:.6e}",
            f"Decision:                    {decision}",
        ])
    except ImportError:
        lines.append("NOTA: scipy no esta instalado; se omitio el calculo de t y p-valor.")

    return lines

# EVALUACION CRUZADA LOSO (K = 10 PLIEGUES)
def run_loso_and_final_training() -> None:
    if not MLP_SPLITS_DIR.exists():
        raise FileNotFoundError(
            f"No se encontro la carpeta de pliegues LOSO en: {MLP_SPLITS_DIR}\n"
            "Ejecuta primero split.py."
        )

    fold_dirs = sorted(
        [d for d in MLP_SPLITS_DIR.iterdir() if d.is_dir() and d.name.startswith("fold_")]
    )
    if not fold_dirs:
        raise FileNotFoundError(
            f"No se encontraron subcarpetas 'fold_*' dentro de: {MLP_SPLITS_DIR}"
        )

    first_train = clean_and_filter_labels(pd.read_csv(fold_dirs[0] / "train.csv"))
    classes = sorted(first_train["label"].unique().tolist())
    num_classes = len(classes)
    if num_classes < 2:
        raise ValueError(
            f"Se necesitan al menos 2 clases para entrenar. Encontradas: {num_classes}"
        )

    label_to_idx = {label: idx for idx, label in enumerate(classes)}

    print("=" * 72)
    print(f"ENTRENAMIENTO Y EVALUACION LOSO ALIS (MLP - {num_classes} CLASES)")
    print("=" * 72)
    print(f"Clases excluidas:    {sorted(EXCLUDED_CLASSES)}")
    print(f"Pliegues detectados: {len(fold_dirs)}")
    print(f"Clases activas:      {classes}\n")

    fold_results = []
    all_y_true = []
    all_y_pred = []
    folds_artifacts_dir = training_report.parent / "loso_folds"

    for idx, fold_dir in enumerate(fold_dirs):
        fold_seed = SEED + idx
        tf.keras.utils.set_random_seed(fold_seed)

        train_df = clean_and_filter_labels(pd.read_csv(fold_dir / "train.csv"))
        val_df = clean_and_filter_labels(pd.read_csv(fold_dir / "val.csv"))
        test_df = clean_and_filter_labels(pd.read_csv(fold_dir / "test.csv"))

        if train_df.empty or val_df.empty or test_df.empty:
            raise ValueError(
                f"[{fold_dir.name}] Alguna particion quedo vacia tras excluir {sorted(EXCLUDED_CLASSES)}."
            )

        test_session = str(test_df["session"].iloc[0])
        val_session = str(val_df["session"].iloc[0])

        x_train, y_train, x_val, y_val = prepare_train_val(
            train_df, val_df, classes, label_to_idx, seed=fold_seed
        )

        ckpt_path = (
            folds_artifacts_dir / f"{fold_dir.name}.h5" if SAVE_FOLD_MODELS else None
        )

        model, history = train_single_run(
            x_train,
            y_train,
            x_val,
            y_val,
            num_classes=num_classes,
            checkpoint_path=ckpt_path,
            verbose=0,
        )

        val_loss, val_acc = model.evaluate(x_val, y_val, verbose=0)
        best_epoch = int(np.argmin(history.history["val_loss"])) + 1

        # Evaluacion sobre el voluntario inedito (Test) del pliegue
        x_test = test_df[FEATURE_COLS].to_numpy(dtype=np.float32)
        y_test_idx = test_df["label"].map(label_to_idx).to_numpy()
        y_test_cat = tf.keras.utils.to_categorical(y_test_idx, num_classes)

        test_loss, test_acc = model.evaluate(x_test, y_test_cat, verbose=0)
        y_pred_idx = np.argmax(model.predict(x_test, verbose=0), axis=1)
        test_macro_f1 = float(
            f1_score(y_test_idx, y_pred_idx, average="macro", zero_division=0)
        )

        all_y_true.append(y_test_idx)
        all_y_pred.append(y_pred_idx)

        fold_results.append({
            "fold": fold_dir.name,
            "test_session": test_session,
            "val_session": val_session,
            "n_test": len(test_df),
            "best_epoch": best_epoch,
            "val_loss": float(val_loss),
            "val_acc": float(val_acc),
            "test_loss": float(test_loss),
            "test_acc": float(test_acc),
            "test_macro_f1": test_macro_f1,
        })

        print(
            f"[{fold_dir.name}] Val({val_session}) Acc={val_acc:.4f} | "
            f"Test({test_session}) Acc={test_acc:.4f} | Macro F1={test_macro_f1:.4f} "
            f"(ep {best_epoch})"
        )

    results_df = pd.DataFrame(fold_results)
    acc_values = results_df["test_acc"].to_numpy(dtype=np.float64)
    mean_acc = results_df["test_acc"].mean()
    std_acc = results_df["test_acc"].std(ddof=1) if len(results_df) > 1 else 0.0
    mean_f1 = results_df["test_macro_f1"].mean()
    std_f1 = results_df["test_macro_f1"].std(ddof=1) if len(results_df) > 1 else 0.0
    mean_loss = results_df["test_loss"].mean()
    std_loss = results_df["test_loss"].std(ddof=1) if len(results_df) > 1 else 0.0

    # Reporte por clase y matriz de confusion acumulados sobre los 10 voluntarios
    y_true_all = np.concatenate(all_y_true)
    y_pred_all = np.concatenate(all_y_pred)
    label_indices = list(range(num_classes))

    cls_report = classification_report(
        y_true_all,
        y_pred_all,
        labels=label_indices,
        target_names=classes,
        digits=4,
        zero_division=0,
    )
    cm = confusion_matrix(y_true_all, y_pred_all, labels=label_indices)
    save_confusion_matrix(cm, classes, LOSO_CONFUSION_MATRIX_PATH)

    hypothesis_lines = format_hypothesis_test(acc_values, HYPOTHESIS_THRESHOLD)

    # ENTRENAMIENTO DEL MODELO DEFINITIVO PARA PRODUCCION (WEB)
    final_section_lines = []
    if TRAIN_FINAL_MODEL:
        if not clean_csv.exists():
            raise FileNotFoundError(
                f"No se encontro {clean_csv} para entrenar el modelo definitivo."
            )

        print("\n" + "=" * 72)
        print("ENTRENAMIENTO DE MODELO DEFINITIVO PARA PRODUCCION (FASTAPI)")
        print("=" * 72)

        tf.keras.utils.set_random_seed(SEED)
        full_df = clean_and_filter_labels(pd.read_csv(clean_csv))

        full_classes = sorted(full_df["label"].unique().tolist())
        if full_classes != classes:
            raise ValueError(
                "Las clases de clean_csv no coinciden con las de los pliegues LOSO.\n"
                f"Solo en CLEAN: {sorted(set(full_classes) - set(classes))} | "
                f"Solo en LOSO: {sorted(set(classes) - set(full_classes))}"
            )

        available_sessions = sorted(full_df["session"].unique())
        val_sess = (
            FINAL_VAL_SESSION
            if FINAL_VAL_SESSION in available_sessions
            else available_sessions[-1]
        )

        final_val_df = full_df[full_df["session"] == val_sess].reset_index(drop=True)
        final_train_df = full_df[full_df["session"] != val_sess].reset_index(drop=True)

        x_tr_f, y_tr_f, x_va_f, y_va_f = prepare_train_val(
            final_train_df, final_val_df, classes, label_to_idx, seed=SEED
        )

        print(
            f"Sesiones Train ({full_df['session'].nunique() - 1}): "
            f"{sorted(final_train_df['session'].unique())}"
        )
        print(f"Sesion Validation (EarlyStopping): {val_sess}")
        print(f"Muestras -> Train (con espejo): {len(x_tr_f)} | Val: {len(x_va_f)}\n")

        final_model, final_history = train_single_run(
            x_tr_f,
            y_tr_f,
            x_va_f,
            y_va_f,
            num_classes=num_classes,
            checkpoint_path=model_path,
            verbose=1,
        )

        labels_path.write_text("\n".join(classes) + "\n", encoding="utf-8")

        f_val_loss, f_val_acc = final_model.evaluate(x_va_f, y_va_f, verbose=0)
        f_best_epoch = int(np.argmin(final_history.history["val_loss"])) + 1

        final_section_lines = [
            "",
            "--- Modelo Definitivo para Despliegue Web ---",
            f"Sesiones Train:       {sorted(final_train_df['session'].unique())}",
            f"Sesion Validation:    {val_sess}",
            f"Muestras Train (aug): {len(x_tr_f)} | Val: {len(x_va_f)}",
            f"Epocas ejecutadas:    {len(final_history.history['loss'])} (mejor epoca: {f_best_epoch})",
            f"Val Loss final:       {f_val_loss:.4f}",
            f"Val Accuracy final:   {f_val_acc:.4f}",
            f"Artefacto guardado:   {model_path}",
            f"Etiquetas guardadas:  {labels_path}",
            f"Curvas guardadas:     {training_curves}",
        ]

        try:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            axes[0].plot(final_history.history["loss"], label="Train Loss")
            axes[0].plot(final_history.history["val_loss"], label="Val Loss")
            axes[0].set_title(f"Modelo Definitivo ({num_classes} clases) - Pérdida")
            axes[0].set_xlabel("Época")
            axes[0].set_ylabel("Loss")
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

            axes[1].plot(final_history.history["accuracy"], label="Train Accuracy")
            axes[1].plot(final_history.history["val_accuracy"], label="Val Accuracy")
            axes[1].set_title(f"Modelo Definitivo ({num_classes} clases) - Exactitud")
            axes[1].set_xlabel("Época")
            axes[1].set_ylabel("Accuracy")
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(training_curves, dpi=150)
            plt.close()
        except ImportError:
            print("NOTA: matplotlib no esta instalado; se omitio training_curves.png")

    # REPORTE CIENTIFICO AGREGADO
    report_lines = [
        "=== REPORTE DE VALIDACION CRUZADA LOSO Y ENTRENAMIENTO ALIS (MLP) ===",
        f"Clases excluidas:        {sorted(EXCLUDED_CLASSES)}",
        f"Clases activas ({num_classes}):     {classes}",
        f"Pliegues LOSO evaluados: {len(results_df)}",
        f"Total muestras Test:     {len(y_true_all)}",
        "",
        "--- Resultados por Pliegue (Voluntario No Visto) ---",
        results_df.to_string(index=False),
        "",
        "--- Metricas Cientificas Agregadas (Media +- DE) ---",
        f"Test Accuracy: {mean_acc:.4f} +- {std_acc:.4f}",
        f"Test Macro F1: {mean_f1:.4f} +- {std_f1:.4f}",
        f"Test Loss:     {mean_loss:.4f} +- {std_loss:.4f}",
        "",
        *hypothesis_lines,
        "",
        "--- Reporte por Clase Acumulado (10 Voluntarios No Vistos) ---",
        cls_report.strip(),
        f"Matriz de confusion:     {LOSO_CONFUSION_MATRIX_PATH}",
        *final_section_lines,
    ]

    report_text = "\n".join(report_lines)
    training_report.write_text(report_text, encoding="utf-8")
    print("\n" + report_text)
    print(f"\nReporte guardado en: {training_report}")


if __name__ == "__main__":
    run_loso_and_final_training()