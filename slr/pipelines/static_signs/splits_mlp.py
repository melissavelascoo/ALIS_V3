import numpy as np
import pandas as pd

from paths import MLP_DATASET_DIR, MLP_SPLITS_DIR

clean_csv = MLP_DATASET_DIR / "landmarks_clean.csv"

# CONFIGURACION LOSO (LEAVE-ONE-SIGNER-OUT, K = 10)
# Orden canonico de sesiones/voluntarios (se detectan automaticamente si hay mas/menos)
PREFERRED_SESSIONS = [
    "P01", "P02", "P03", "P04", "P05",
    "P06", "P07", "P08", "P09", "P10",
]

# Si es None, genera todos los pliegues LOSO (0 a N-1).
# Tambien puedes pasar una lista de indices, ej. [0, 1], para probar rapido.
SELECTED_FOLDS = None

# Si True, guarda cada pliegue en subcarpetas fold_01..fold_10 con train.csv, val.csv y test.csv.
# Si False, solo valida y muestra el resumen de los pliegues sin escribir archivos.
SAVE_FOLD_CSVS = True

META_COLS = ["label", "session", "image_file", "handedness"]
FEATURE_COLS = [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
EXPECTED_COLS = META_COLS + FEATURE_COLS  # 67 columnas totales


def get_ordered_sessions(df: pd.DataFrame) -> list[str]:
    """Ordena las sesiones respetando PREFERRED_SESSIONS y anexando cualquier otra."""
    present = set(df["session"].astype(str).str.strip().unique())
    ordered = [s for s in PREFERRED_SESSIONS if s in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def validate_partition_integrity(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    all_labels: set[str],
    fold_id: int,
) -> None:
    """Verifica que no haya fuga de sesion/voluntario ni clases faltantes."""
    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError(f"[Fold {fold_id}] Alguna particion quedo vacia.")

    s_train = set(train_df["session"].unique())
    s_val = set(val_df["session"].unique())
    s_test = set(test_df["session"].unique())

    if (s_train & s_val) or (s_train & s_test) or (s_val & s_test):
        raise RuntimeError(
            f"[Fold {fold_id}] Fuga de datos detectada entre sesiones: "
            f"Train={sorted(s_train)}, Val={sorted(s_val)}, Test={sorted(s_test)}"
        )

    for name, part in [("Train", train_df), ("Validation", val_df), ("Test", test_df)]:
        missing = all_labels - set(part["label"].unique())
        if missing:
            raise ValueError(
                f"[Fold {fold_id}] {name} no contiene las clases: {sorted(missing)}."
            )


def run_loso_split() -> None:
    if not clean_csv.exists():
        raise FileNotFoundError(
            f"No se encontro el dataset limpio en: {clean_csv}\n"
            "Ejecuta primero preprocess.py."
        )

    df = pd.read_csv(clean_csv)
    if df.empty:
        raise ValueError("El dataset limpio esta vacio.")

    missing_cols = [col for col in EXPECTED_COLS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"El dataset no tiene las 67 columnas esperadas.\n"
            f"Faltantes: {missing_cols[:10]} (total: {len(missing_cols)})."
        )

    df["label"] = df["label"].astype(str).str.strip().str.upper()
    df["session"] = df["session"].astype(str).str.strip()

    feat_matrix = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    if not np.all(np.isfinite(feat_matrix)):
        raise ValueError("Las caracteristicas contienen valores NaN o infinitos.")

    sessions = get_ordered_sessions(df)
    n_sessions = len(sessions)
    if n_sessions < 3:
        raise ValueError(
            f"Se necesitan al menos 3 sesiones para LOSO (Train/Val/Test). Encontradas: {n_sessions}"
        )

    all_labels = set(df["label"].unique())
    if SAVE_FOLD_CSVS:
        MLP_SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    fold_indices = (
        list(range(n_sessions))
        if SELECTED_FOLDS is None
        else [i for i in SELECTED_FOLDS if 0 <= i < n_sessions]
    )
    if not fold_indices:
        raise ValueError("SELECTED_FOLDS no contiene indices de pliegue validos.")

    print("=" * 65)
    print(f"PARTICION LOSO (LEAVE-ONE-SIGNER-OUT) | K = {n_sessions} SESIONES")
    print("=" * 65)
    print(f"Sesiones ({n_sessions}): {sessions}")
    print(f"Clases ({len(all_labels)}): {sorted(all_labels)}")
    print(f"Total filas limpias: {len(df)}\n")

    for fold_idx in fold_indices:
        # En cada ronda:
        # - test_sess: voluntario evaluado como no visto
        # - val_sess: siguiente voluntario en rotacion para validacion/early stopping
        # - train_sessions: los (K - 2) voluntarios restantes
        test_sess = sessions[fold_idx]
        val_sess = sessions[(fold_idx + 1) % n_sessions]
        train_sessions = [
            s for s in sessions if s != test_sess and s != val_sess
        ]

        train_df = df[df["session"].isin(train_sessions)].reset_index(drop=True)
        val_df = df[df["session"] == val_sess].reset_index(drop=True)
        test_df = df[df["session"] == test_sess].reset_index(drop=True)

        validate_partition_integrity(
            train_df=train_df,
            val_df=val_df,
            test_df=test_df,
            all_labels=all_labels,
            fold_id=fold_idx + 1,
        )

        fold_dir = MLP_SPLITS_DIR / f"fold_{fold_idx + 1:02d}_test_{test_sess}"
        if SAVE_FOLD_CSVS:
            fold_dir.mkdir(parents=True, exist_ok=True)
            train_df.to_csv(fold_dir / "train.csv", index=False)
            val_df.to_csv(fold_dir / "val.csv", index=False)
            test_df.to_csv(fold_dir / "test.csv", index=False)

        print(
            f"Fold {fold_idx + 1:02d} -> "
            f"Train: {len(train_df):5d} ({len(train_sessions)} sess) | "
            f"Val: {len(val_df):4d} ({val_sess}) | "
            f"Test: {len(test_df):4d} ({test_sess})"
        )

    if SAVE_FOLD_CSVS:
        print(f"\nPliegues guardados en: {MLP_SPLITS_DIR}")


if __name__ == "__main__":
    run_loso_split()