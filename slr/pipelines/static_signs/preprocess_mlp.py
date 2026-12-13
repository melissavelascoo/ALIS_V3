import numpy as np
import pandas as pd

from paths import MLP_DATASET_DIR, MLP_REPORTS_DIR

raw_csv = MLP_DATASET_DIR / "landmarks_raw.csv"
clean_csv = MLP_DATASET_DIR / "landmarks_clean.csv"
clean_csv_report = MLP_REPORTS_DIR / "cleaning_report.txt"

# CONFIGURACION DE ESQUEMA Y CLASES (63 COORDENADAS)
META_COLS = ["label", "session", "image_file", "handedness"]
FEATURE_COLS = [f"{axis}{i}" for i in range(21) for axis in ("x", "y", "z")]
EXPECTED_COLS = META_COLS + FEATURE_COLS

# Si es None, conserva todas las clases presentes en landmarks_raw.csv.
# Para las 24 letras estaticas clasicas de ALIS (sin J ni Z ni digitos):
ALLOWED_LABELS = {"A", "B", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y"}
#ALLOWED_LABELS = None
# Etiquetas a excluir si ALLOWED_LABELS es None (ej. {"J", "Z"} si van a dinamico)
EXCLUDE_LABELS = set()


def preprocess_static_landmarks():
    if not raw_csv.exists():
        raise FileNotFoundError(
            f"No se encontro el dataset crudo en: {raw_csv}\n"
            "Ejecuta primero extract_landmarks.py."
        )

    clean_csv.parent.mkdir(parents=True, exist_ok=True)
    clean_csv_report.parent.mkdir(parents=True, exist_ok=True)

    # CARGA Y VALIDACION DE ESQUEMA
    raw_df = pd.read_csv(raw_csv)
    missing_cols = [col for col in EXPECTED_COLS if col not in raw_df.columns]
    if missing_cols:
        raise ValueError(
            f"El archivo {raw_csv} no tiene las 67 columnas esperadas.\n"
            f"Faltantes: {missing_cols[:10]} (total: {len(missing_cols)})."
        )

    df = raw_df[EXPECTED_COLS].copy()
    initial_rows = len(df)

    # LIMPIEZA DE METADATOS, FILTRO DE CLASES Y VALORES NUMERICOS
    before_meta = len(df)
    df["label"] = df["label"].astype(str).str.strip().str.upper()
    df["session"] = df["session"].astype(str).str.strip()
    df["handedness"] = df["handedness"].astype(str).str.strip()

    df = df[
        (df["label"] != "")
        & (df["label"] != "NAN")
        & (df["session"] != "")
        & (df["session"] != "NAN")
    ].copy()
    removed_meta = before_meta - len(df)

    before_excluded = len(df)
    df = df[~df["label"].isin(EXCLUDE_LABELS)].copy()
    removed_excluded = before_excluded - len(df)

    before_filter = len(df)
    if ALLOWED_LABELS is not None:
        allowed_norm = {lbl.strip().upper() for lbl in ALLOWED_LABELS}
        df = df[df["label"].isin(allowed_norm)].copy()
    elif EXCLUDE_LABELS:
        excluded_norm = {lbl.strip().upper() for lbl in EXCLUDE_LABELS}
        df = df[~df["label"].isin(excluded_norm)].copy()
    removed_filtered_classes = before_filter - len(df)

    before_na = len(df)
    df[FEATURE_COLS] = df[FEATURE_COLS].apply(pd.to_numeric, errors="coerce")
    df[FEATURE_COLS] = df[FEATURE_COLS].replace([np.inf, -np.inf], np.nan)
    df.dropna(subset=FEATURE_COLS, inplace=True)
    removed_na = before_na - len(df)

    # DUPLICADOS EXACTOS Y MANOS COLAPSADAS
    before_dup = len(df)
    df.drop_duplicates(subset=["label", "session"] + FEATURE_COLS, inplace=True)
    removed_dup = before_dup - len(df)

    before_collapsed = len(df)
    coords_matrix = df[FEATURE_COLS].to_numpy(dtype=np.float32).reshape(-1, 21, 3)
    shifted = coords_matrix - coords_matrix[:, 0:1, :]  # Origen en la muneca (0)
    scales = np.max(np.linalg.norm(shifted, axis=2), axis=1)

    valid_mask = np.isfinite(scales) & (scales > 1e-4)
    df = df.loc[valid_mask].copy()
    shifted = shifted[valid_mask]
    scales = scales[valid_mask]
    removed_collapsed = before_collapsed - len(df)

    if df.empty:
        raise ValueError("No quedaron registros validos despues de la limpieza.")

    # NORMALIZACION GEOMETRICA VECTORIZADA (POR MUESTRA)
    normalized_coords = shifted / scales[:, np.newaxis, np.newaxis]
    if not np.all(np.isfinite(normalized_coords)):
        raise ValueError("Se detectaron valores no finitos tras la normalizacion.")

    df[FEATURE_COLS] = normalized_coords.reshape(-1, 63).astype(np.float32)
    df.reset_index(drop=True, inplace=True)

    # REPORTE Y GUARDADO
    class_counts = df.groupby("label").size()
    session_counts = df.groupby(["label", "session"]).size()
    per_session_totals = df.groupby("session").size()
    handedness_counts = df.groupby("handedness").size()

    report_lines = [
        "=== REPORTE DE LIMPIEZA Y PREPROCESAMIENTO ALIS (STATIC MLP - 63 COORDS) ===",
        f"Archivo origen:                 {raw_csv}",
        f"Filas iniciales:                {initial_rows}",
        f"Eliminadas por metadatos:        {removed_meta}",
        f"Eliminadas por clase excluida {sorted(EXCLUDE_LABELS)}: {removed_excluded}",
        f"Omitidas por filtro de clases:  {removed_filtered_classes}",
        f"Eliminadas por nulos/Inf:        {removed_na}",
        f"Eliminadas duplicadas exactas:  {removed_dup}",
        f"Eliminadas manos colapsadas:    {removed_collapsed}",
        f"Filas limpias finales:           {len(df)}",
        "",
        "--- Total por sesion ---",
        per_session_totals.to_string(),
        "",
        "--- Distribucion por clase ---",
        class_counts.to_string(),
        "",
        "--- Distribucion por clase y sesion ---",
        session_counts.to_string(),
        "",
        "--- Lateralidad detectada ---",
        handedness_counts.to_string(),
        "",
        f"Minimo por clase: {class_counts.min()} | Maximo por clase: {class_counts.max()}",
        f"Clases finales:   {len(class_counts)} | Sesiones: {df['session'].nunique()}",
    ]
    report_text = "\n".join(report_lines)

    df.to_csv(clean_csv, index=False)
    clean_csv_report.write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"\nDataset limpio guardado en: {clean_csv}")
    print(f"Reporte guardado en: {clean_csv_report}")


if __name__ == "__main__":
    preprocess_static_landmarks()