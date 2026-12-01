"""Состояние фоновых задач разбора видео — в памяти процесса (как store.jobs
у логотипов). При перезапуске сервиса теряется — это демо, не продукт."""

from __future__ import annotations

JOBS: dict[str, dict] = {}


def new_job(job_id: str) -> dict:
    job = {"job_id": job_id, "status": "queued", "error": None, "log": [], "frames": [], "presence": None}
    JOBS[job_id] = job
    return job
