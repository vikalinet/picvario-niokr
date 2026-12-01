"""Распознавание на видео: загрузка -> фоновый разбор -> опрос хода ->
экспорт. Как /detect/video у логотипов (BackgroundTasks + опрос по job_id),
но без оркестратора — демо-масштаб, не продукт.

Это НЕ пункт 6 заявки (видеоиндексация сцен/шотов) — расширение пункта B
(распознавание лиц) на видео как источник. См. docs/status_baseline.html,
раздел 8."""

from __future__ import annotations

import csv
import io
import tempfile
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from face_service.video.jobs import JOBS, new_job
from face_service.video.processing import DEFAULT_SAMPLED_FPS, process_video

router = APIRouter(prefix="/api/video", tags=["video"])


@router.post("", status_code=202)
async def submit_video(
    background: BackgroundTasks,
    media: UploadFile = File(...),
    threshold: float = Form(0.35),
    sampled_fps: float = Form(DEFAULT_SAMPLED_FPS),
    max_frames: int = Form(0),
) -> dict:
    job_id = uuid.uuid4().hex
    suffix = Path(media.filename or "").suffix or ".mp4"
    handle = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)  # noqa: SIM115
    try:
        handle.write(await media.read())
    finally:
        handle.close()

    job = new_job(job_id)
    background.add_task(process_video, Path(handle.name), job_id, threshold,
                        sampled_fps=sampled_fps, max_frames=max_frames)
    return job


@router.get("/jobs/{job_id}")
def get_job(job_id: str, frames_from: int = 0) -> dict:
    """frames_from — сколько кадров клиент уже получил (опрос добирает только новые)."""
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "задача не найдена")
    if frames_from <= 0:
        return job
    return {**job, "frames": job["frames"][frames_from:]}


def _require_done(job_id: str) -> dict:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "задача не найдена")
    if job["status"] != "done":
        raise HTTPException(409, f"задача ещё не готова: {job['status']}")
    return job


@router.get("/jobs/{job_id}/export.json")
def export_json(job_id: str) -> dict:
    job = _require_done(job_id)
    return {"job_id": job_id, "frames": job["frames"], "presence": job["presence"]}


@router.get("/jobs/{job_id}/export.csv")
def export_csv(job_id: str) -> StreamingResponse:
    """Сводка по персоналиям — кто и когда появился. Не покадровый экспорт
    (для него есть export.json) и не трек (см. docstring модуля)."""
    job = _require_done(job_id)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["name", "first_seen_ms", "last_seen_ms", "frames_present", "best_sim"])
    for p in job["presence"]:
        writer.writerow([p["name"], p["first_seen_ms"], p["last_seen_ms"], p["frames_present"], p["best_sim"]])
    buffer.seek(0)
    return StreamingResponse(
        iter([buffer.getvalue()]), media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="video_{job_id[:8]}_presence.csv"'},
    )
