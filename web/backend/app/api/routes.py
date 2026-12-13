"""Rutas HTTP para reconocimiento, estado de los modelos y registro de pruebas."""
from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.core.config import MAX_FRAME_BYTES
from app.services.classifier import recognition
from app.services.session_logger import test_logger

router = APIRouter(prefix="/api")


class TestSessionStartRequest(BaseModel):
    label: str = ""
    mode: str = "both"
    warmup_frames: int = Field(10, ge=0, le=100)
    notes: str = ""
    resolution: str = ""
    scan_interval_ms: int | None = None
    user_agent: str = ""
    reset_buffers: bool = True


class TestSessionStopRequest(BaseModel):
    last_rtt_ms: float | None = None
    last_frame_seq: int | None = None
    translated_text: str = ""


@router.get("/health")
async def health():
    return {"status": "ok", "service": "ALIS"}


@router.get("/model-status")
async def model_status():
    return await run_in_threadpool(recognition.status)


@router.post("/reset")
async def reset():
    return await run_in_threadpool(recognition.reset)


@router.post("/predict")
async def predict(
    frame: UploadFile = File(...),
    mode: str = Form("both"),
    prev_rtt_ms: float | None = Form(None),
    prev_frame_seq: int | None = Form(None),
):
    normalized_mode = mode.strip().lower()
    if normalized_mode not in {"auto", "both", "static", "dynamic"}:
        raise HTTPException(status_code=400, detail="Modo no válido.")
    if frame.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Se requiere una imagen JPEG, PNG o WEBP.")
    content = await frame.read(MAX_FRAME_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="La imagen está vacía.")
    if len(content) > MAX_FRAME_BYTES:
        raise HTTPException(status_code=413, detail="La imagen es demasiado grande.")
    try:
        result = await run_in_threadpool(recognition.predict, content, normalized_mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    frame_seq = test_logger.record_frame(
        mode=normalized_mode,
        result=result,
        timing=result.get("timing"),
        prev_rtt_ms=prev_rtt_ms,
        prev_frame_seq=prev_frame_seq,
    )
    if frame_seq is not None:
        result["test_frame_seq"] = frame_seq
    return result


@router.get("/test-session/status")
async def test_session_status():
    return test_logger.status()


@router.post("/test-session/start")
async def test_session_start(payload: TestSessionStartRequest):
    model_info = await run_in_threadpool(recognition.status)
    if payload.reset_buffers:
        await run_in_threadpool(recognition.reset)
    try:
        return test_logger.start(
            label=payload.label,
            mode=payload.mode,
            warmup_frames=payload.warmup_frames,
            notes=payload.notes,
            model_status=model_info,
            runtime_config=recognition.runtime_config(),
            client_info={
                "resolution": payload.resolution,
                "scan_interval_ms": payload.scan_interval_ms,
                "user_agent": payload.user_agent,
            },
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/test-session/stop")
async def test_session_stop(payload: TestSessionStopRequest | None = None):
    body = payload or TestSessionStopRequest()
    try:
        return await run_in_threadpool(
            test_logger.stop,
            body.last_rtt_ms,
            body.last_frame_seq,
            body.translated_text,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/test-session/download/{filename}")
async def test_session_download(filename: str):
    try:
        path = test_logger.resolve_report_path(filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    media_type = "text/plain; charset=utf-8" if path.suffix.lower() == ".txt" else "text/csv; charset=utf-8"
    return FileResponse(path, filename=path.name, media_type=media_type)