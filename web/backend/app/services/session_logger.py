"""Registro de sesiones de prueba en vivo (tiempos, estados y detecciones).

Por privacidad no almacena imágenes, video ni landmarks faciales crudos.
"""
from __future__ import annotations

import csv
import math
import os
import platform
import re
import threading
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

REPORTS_DIR = Path(__file__).resolve().parents[2] / "reports"
VALID_MODES = {"auto", "both", "static", "dynamic"}

CSV_FIELDS = [
    "seq",
    "timestamp",
    "elapsed_ms",
    "is_warmup",
    "mode",
    "rtt_ms",
    "overhead_ms",
    "server_ms",
    "decode_ms",
    "mediapipe_ms",
    "inference_ms",
    "final_state",
    "accepted",
    "model_used",
    "class_name",
    "confidence",
    "static_state",
    "static_label",
    "static_conf",
    "static_margin",
    "dynamic_state",
    "dynamic_label",
    "dynamic_conf",
    "dynamic_margin",
    "dynamic_votes",
    "dynamic_buffer",
    "dynamic_buffer_s",
    "dynamic_motion",
]


def _sanitize_label(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.strip())
    return cleaned.strip("_")[:48]


def _stats(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    mean = float(np.mean(arr))
    return {
        "n": n,
        "mean": mean,
        "median": float(np.median(arr)),
        "std": float(np.std(arr, ddof=1)) if n >= 2 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "p95": float(np.percentile(arr, 95)),
        "fps": (1000.0 / mean) if mean > 0.0 else 0.0,
    }


def _fmt_stats(title: str, stats: dict[str, float] | None, include_fps: bool = True) -> list[str]:
    if stats is None:
        return [f"  {title}: sin datos suficientes."]
    lines = [
        f"  {title} (n = {int(stats['n'])})",
        f"    Promedio: {stats['mean']:.2f} ms | Mediana: {stats['median']:.2f} ms | DE (ddof=1): {stats['std']:.2f} ms",
        f"    Minimo:   {stats['min']:.2f} ms | Maximo:  {stats['max']:.2f} ms | P95: {stats['p95']:.2f} ms",
    ]
    if include_fps:
        lines.append(f"    FPS equivalentes (1000 / promedio): {stats['fps']:.2f} FPS")
    return lines


def _fmt_counter(title: str, values: list[str]) -> list[str]:
    total = len(values)
    lines = [f"  {title} (n = {total}):"]
    if not total:
        lines.append("    Sin registros.")
        return lines
    for state_name, count in Counter(values).most_common():
        pct = (count / total) * 100.0
        lines.append(f"    - {state_name or 'vacio':<14} {count:>5} ({pct:5.1f}%)")
    return lines


def _round_opt(value: Any, digits: int = 4) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return round(num, digits) if math.isfinite(num) else None


class TestSessionLogger:
    def __init__(self, reports_dir: Path = REPORTS_DIR):
        self._guard = threading.RLock()
        self._reports_dir = reports_dir
        self._active = False
        self._session_id = ""
        self._label = ""
        self._notes = ""
        self._initial_mode = "both"
        self._warmup_frames = 10
        self._started_at = ""
        self._started_mono = 0.0
        self._model_status: dict[str, Any] = {}
        self._runtime_config: dict[str, Any] = {}
        self._client_info: dict[str, Any] = {}
        self._records: list[dict[str, Any]] = []
        self._events: list[dict[str, Any]] = []
        self._last_report: dict[str, Any] | None = None

    def _apply_rtt(self, frame_seq: int | None, rtt_ms: float | None) -> None:
        if frame_seq is None or rtt_ms is None:
            return
        if not math.isfinite(rtt_ms) or rtt_ms < 0.0:
            return
        idx = frame_seq - 1
        if 0 <= idx < len(self._records) and self._records[idx]["seq"] == frame_seq:
            rtt_val = round(float(rtt_ms), 3)
            server_val = float(self._records[idx]["server_ms"])
            self._records[idx]["rtt_ms"] = rtt_val
            self._records[idx]["overhead_ms"] = round(max(0.0, rtt_val - server_val), 3)

    def start(
        self,
        label: str = "",
        mode: str = "both",
        warmup_frames: int = 10,
        notes: str = "",
        model_status: dict[str, Any] | None = None,
        runtime_config: dict[str, Any] | None = None,
        client_info: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        norm_mode = mode.strip().lower()
        if norm_mode not in VALID_MODES:
            raise ValueError("Modo no válido para la sesión de prueba.")

        with self._guard:
            if self._active:
                raise RuntimeError("Ya hay una sesión de prueba activa. Detenla antes de iniciar otra.")
            now_dt = datetime.now()
            safe_label = _sanitize_label(label)
            stamp = now_dt.strftime("%Y%m%d_%H%M%S")
            self._session_id = f"web_test_{stamp}_{norm_mode}" + (f"_{safe_label}" if safe_label else "")
            self._label = label.strip()
            self._notes = notes.strip()
            self._initial_mode = norm_mode
            self._warmup_frames = max(0, int(warmup_frames))
            self._started_at = now_dt.strftime("%Y-%m-%d %H:%M:%S")
            self._started_mono = time.perf_counter()
            self._model_status = model_status or {}
            self._runtime_config = runtime_config or {}
            self._client_info = client_info or {}
            self._records = []
            self._events = []
            self._active = True
            return self.status()

    def record_frame(
        self,
        mode: str,
        result: dict[str, Any],
        timing: dict[str, Any] | None = None,
        prev_rtt_ms: float | None = None,
        prev_frame_seq: int | None = None,
    ) -> int | None:
        with self._guard:
            if not self._active:
                return None

            self._apply_rtt(prev_frame_seq, prev_rtt_ms)

            seq = len(self._records) + 1
            is_warmup = seq <= self._warmup_frames
            elapsed_ms = (time.perf_counter() - self._started_mono) * 1000.0
            t = timing or {}
            static_res = result.get("static") or {}
            dynamic_res = result.get("dynamic") or {}

            record = {
                "seq": seq,
                "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
                "elapsed_ms": round(elapsed_ms, 2),
                "is_warmup": is_warmup,
                "mode": mode,
                "rtt_ms": None,
                "overhead_ms": None,
                "server_ms": round(float(t.get("server_ms", 0.0)), 3),
                "decode_ms": round(float(t.get("decode_ms", 0.0)), 3),
                "mediapipe_ms": round(float(t.get("mediapipe_ms", 0.0)), 3),
                "inference_ms": round(float(t.get("inference_ms", 0.0)), 3),
                "final_state": result.get("state") or "",
                "accepted": bool(result.get("accepted")),
                "model_used": result.get("model_used") or "",
                "class_name": result.get("class_name") or "",
                "confidence": _round_opt(result.get("confidence"), 4),
                "static_state": static_res.get("state") or "",
                "static_label": static_res.get("label") or "",
                "static_conf": _round_opt(static_res.get("confidence"), 4),
                "static_margin": _round_opt(static_res.get("margin"), 4),
                "dynamic_state": dynamic_res.get("state") or "",
                "dynamic_label": dynamic_res.get("label") or "",
                "dynamic_conf": _round_opt(dynamic_res.get("confidence"), 4),
                "dynamic_margin": _round_opt(dynamic_res.get("margin"), 4),
                "dynamic_votes": dynamic_res.get("votes"),
                "dynamic_buffer": dynamic_res.get("buffer"),
                "dynamic_buffer_s": _round_opt(dynamic_res.get("buffer_seconds"), 2),
                "dynamic_motion": _round_opt(dynamic_res.get("motion"), 5),
            }
            self._records.append(record)

            if record["accepted"] and not is_warmup:
                used = record["model_used"]
                src = dynamic_res if used == "dynamic" else static_res
                self._events.append({
                    "seq": seq,
                    "elapsed_s": round(elapsed_ms / 1000.0, 2),
                    "timestamp": record["timestamp"],
                    "mode": mode,
                    "model_used": used,
                    "label": record["class_name"],
                    "confidence": record["confidence"],
                    "margin": _round_opt(src.get("margin"), 4),
                    "votes": src.get("votes"),
                    "motion": _round_opt(src.get("motion"), 5),
                })

            return seq

    def status(self) -> dict[str, Any]:
        with self._guard:
            total = len(self._records)
            measured = max(0, total - self._warmup_frames)
            elapsed = (time.perf_counter() - self._started_mono) if self._active else 0.0
            return {
                "active": self._active,
                "session_id": self._session_id if self._active else None,
                "label": self._label if self._active else "",
                "mode": self._initial_mode if self._active else None,
                "warmup_frames": self._warmup_frames,
                "frames_total": total if self._active else 0,
                "frames_measured": measured if self._active else 0,
                "detections": len(self._events) if self._active else 0,
                "elapsed_seconds": round(elapsed, 1),
                "last_report": self._last_report,
            }

    def _build_report_text(
        self,
        ended_at: str,
        duration_s: float,
        measured: list[dict[str, Any]],
        warmup_count: int,
        translated_text: str,
        stats_map: dict[str, dict[str, float] | None],
    ) -> str:
        static_info = self._model_status.get("static") or {}
        dynamic_info = self._model_status.get("dynamic") or {}
        modes_seen = sorted({r["mode"] for r in measured}) or [self._initial_mode]

        lines = [
            "========================================================================",
            "REPORTE DE PRUEBA EN TIEMPO REAL — PLATAFORMA WEB ALIS",
            "========================================================================",
            f"ID de sesion:             {self._session_id}",
            f"Etiqueta:                 {self._label or '(sin etiqueta)'}",
            f"Notas / condiciones:      {self._notes or '(sin notas)'}",
            f"Inicio:                   {self._started_at}",
            f"Fin:                      {ended_at}",
            f"Duracion total:           {duration_s:.2f} s",
            f"Modo inicial / usados:    {self._initial_mode} / {', '.join(modes_seen)}",
            f"Cuadros totales:          {len(self._records)} (calentamiento descartado: {warmup_count} | medidos: {len(measured)})",
            "",
            "--- Entorno y Captura ---",
            f"Sistema:                  {platform.platform()}",
            f"Python:                   {platform.python_version()} | CPUs logicos: {os.cpu_count() or 'N/D'}",
            f"Resolucion enviada:       {self._client_info.get('resolution') or 'N/D'}",
            f"Intervalo frontend (ms):  {self._client_info.get('scan_interval_ms') or 'N/D'}",
            f"Navegador (User-Agent):   {self._client_info.get('user_agent') or 'N/D'}",
            "",
            "--- Modelos Cargados y Parametros Activos ---",
            f"MLP estatico:             loaded={static_info.get('loaded')} | clases={len(static_info.get('classes') or [])} | archivo={static_info.get('model_filename')}",
            f"Bi-LSTM dinamico:         loaded={dynamic_info.get('loaded')} | clases={len(dynamic_info.get('classes') or [])} | archivo={dynamic_info.get('model_filename')} | seq={dynamic_info.get('sequence_length')}",
        ]

        if self._runtime_config:
            cfg_pairs = [f"{k}={v}" for k, v in self._runtime_config.items() if v is not None]
            lines.append(f"Parametros:               {', '.join(cfg_pairs)}")

        lines.extend([
            "Privacidad:               No se almacenan imagenes, video ni landmarks faciales.",
            "",
            "--- 1. Eficiencia Temporal (Latencia sobre cuadros medidos) ---",
            *_fmt_stats("Latencia total web (RTT: captura/JPEG + HTTP + servidor)", stats_map["rtt"]),
            *_fmt_stats("Sobrecarga estimada web (RTT - servidor)", stats_map["overhead"], include_fps=False),
            *_fmt_stats("Tiempo total en servidor (FastAPI -> predict)", stats_map["server"]),
            *_fmt_stats("  Desglose · Decodificacion JPEG + RGB", stats_map["decode"], include_fps=False),
            *_fmt_stats("  Desglose · MediaPipe (landmarks)", stats_map["mediapipe"], include_fps=False),
            *_fmt_stats("  Desglose · Inferencia Keras (todos los cuadros)", stats_map["inference_all"], include_fps=False),
            *_fmt_stats("  Desglose · Inferencia Keras (solo cuadros activos)", stats_map["inference_active"], include_fps=False),
            *_fmt_stats("Servidor · Ciclo completo (con inferencia activa)", stats_map["server_with_inf"]),
            *_fmt_stats("Servidor · Solo vision/filtros (sin inferencia)", stats_map["server_no_inf"]),
            *_fmt_stats("Intervalo efectivo entre cuadros consecutivos", stats_map["dt"]),
            "",
            "--- 2. Distribucion de Estados (estabilizacion en vivo) ---",
            *_fmt_counter("Estado final combinado", [r["final_state"] for r in measured]),
            *_fmt_counter("Estado MLP estatico", [r["static_state"] for r in measured]),
            *_fmt_counter("Estado Bi-LSTM dinamico", [r["dynamic_state"] for r in measured]),
            "",
            f"--- 3. Detecciones Confirmadas (total = {len(self._events)}) ---",
        ])

        if not self._events:
            lines.append("  No se registraron detecciones confirmadas despues del calentamiento.")
        else:
            lines.append("  #   Hora         t(s)   Modo     Motor    Etiqueta   Conf     Margen   Votos  Mov")
            for idx, ev in enumerate(self._events, start=1):
                conf_s = f"{ev['confidence']:.4f}" if ev["confidence"] is not None else "  -   "
                marg_s = f"{ev['margin']:.4f}" if ev["margin"] is not None else "  -   "
                votes_s = str(ev["votes"]) if ev["votes"] is not None else "-"
                mov_s = f"{ev['motion']:.4f}" if ev["motion"] is not None else "-"
                lines.append(
                    f"  {idx:<3} {ev['timestamp']} {ev['elapsed_s']:>6.2f}  "
                    f"{ev['mode']:<8} {ev['model_used']:<8} {ev['label']:<10} "
                    f"{conf_s:<8} {marg_s:<8} {votes_s:<6} {mov_s}"
                )

        if translated_text.strip():
            lines.extend([
                "",
                "--- 4. Texto Acumulado en Interfaz al Detener ---",
                f"  {translated_text.strip()}",
            ])

        lines.append("========================================================================")
        return "\n".join(lines) + "\n"

    def stop(
        self,
        last_rtt_ms: float | None = None,
        last_frame_seq: int | None = None,
        translated_text: str = "",
    ) -> dict[str, Any]:
        with self._guard:
            if not self._active:
                raise RuntimeError("No hay ninguna sesión de prueba activa.")

            self._apply_rtt(last_frame_seq, last_rtt_ms)
            duration_s = max(0.0, time.perf_counter() - self._started_mono)
            ended_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            measured = [r for r in self._records if not r["is_warmup"]]
            warmup_count = len(self._records) - len(measured)

            dt_values = [
                measured[i]["elapsed_ms"] - measured[i - 1]["elapsed_ms"]
                for i in range(1, len(measured))
                if measured[i]["elapsed_ms"] > measured[i - 1]["elapsed_ms"]
            ]

            stats_map = {
                "rtt": _stats([r["rtt_ms"] for r in measured if r["rtt_ms"] is not None]),
                "overhead": _stats([r["overhead_ms"] for r in measured if r["overhead_ms"] is not None]),
                "server": _stats([r["server_ms"] for r in measured]),
                "decode": _stats([r["decode_ms"] for r in measured]),
                "mediapipe": _stats([r["mediapipe_ms"] for r in measured]),
                "inference_all": _stats([r["inference_ms"] for r in measured]),
                "inference_active": _stats([r["inference_ms"] for r in measured if r["inference_ms"] > 0.0]),
                "server_with_inf": _stats([r["server_ms"] for r in measured if r["inference_ms"] > 0.0]),
                "server_no_inf": _stats([r["server_ms"] for r in measured if r["inference_ms"] <= 0.0]),
                "dt": _stats(dt_values),
            }

            report_text = self._build_report_text(
                ended_at=ended_at,
                duration_s=duration_s,
                measured=measured,
                warmup_count=warmup_count,
                translated_text=translated_text,
                stats_map=stats_map,
            )

            self._reports_dir.mkdir(parents=True, exist_ok=True)
            txt_path = self._reports_dir / f"{self._session_id}.txt"
            csv_path = self._reports_dir / f"{self._session_id}.csv"

            txt_path.write_text(report_text, encoding="utf-8")
            with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:
                writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
                writer.writeheader()
                writer.writerows(self._records)

            srv = stats_map["server"]
            rtt = stats_map["rtt"]
            summary = {
                "session_id": self._session_id,
                "label": self._label,
                "mode": self._initial_mode,
                "duration_seconds": round(duration_s, 2),
                "frames_total": len(self._records),
                "frames_warmup": warmup_count,
                "frames_measured": len(measured),
                "detections": len(self._events),
                "server_mean_ms": round(srv["mean"], 2) if srv else None,
                "server_p95_ms": round(srv["p95"], 2) if srv else None,
                "server_fps": round(srv["fps"], 2) if srv else None,
                "rtt_mean_ms": round(rtt["mean"], 2) if rtt else None,
                "rtt_p95_ms": round(rtt["p95"], 2) if rtt else None,
                "rtt_fps": round(rtt["fps"], 2) if rtt else None,
                "txt_filename": txt_path.name,
                "csv_filename": csv_path.name,
                "txt_path": str(txt_path),
                "csv_path": str(csv_path),
                "txt_url": f"/api/test-session/download/{txt_path.name}",
                "csv_url": f"/api/test-session/download/{csv_path.name}",
            }
            self._last_report = summary
            self._active = False
            return {"status": "saved", "report": summary}

    def resolve_report_path(self, filename: str) -> Path:
        if not filename or Path(filename).name != filename:
            raise ValueError("Nombre de archivo no válido.")
        base = self._reports_dir.resolve()
        candidate = (base / filename).resolve()
        if candidate.parent != base or candidate.suffix.lower() not in {".txt", ".csv"}:
            raise ValueError("Archivo no permitido.")
        if not candidate.is_file():
            raise FileNotFoundError("Reporte no encontrado.")
        return candidate


test_logger = TestSessionLogger()