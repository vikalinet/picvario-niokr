"""Фоновая обработка видео целиком: прореживание, распознавание по галерее,
сводка по персоналиям. Как и у логотипов — выполняется в процессе
(BackgroundTasks), без отдельного оркестратора: для продукта он нужен, здесь
важнее, чтобы работало и было видно, на каких числах.

Это НЕ трек лица (непрерывная траектория по кадрам, включая лица вне
галереи) — только покадровая сверка с уже известными людьми и сводка по
каждому имени (первое/последнее появление, число кадров). См. docs/status_
baseline.html, раздел 8.
"""

from __future__ import annotations

import time
from pathlib import Path

from face_service.gallery import load_gallery, rank_against_gallery
from face_service.pipeline import HEAVY_MODEL, process_frame, resize_for_display, to_b64_jpeg
from face_service.video.frames import iter_frames, probe, step_for
from face_service.video.jobs import JOBS

PROGRESS_PREVIEW_SIDE = 480

DEFAULT_SAMPLED_FPS = 1.0


def process_video(path: Path, job_id: str, threshold: float, sampled_fps: float = DEFAULT_SAMPLED_FPS,
                   max_frames: int = 0) -> None:
    """Исключения не поднимает: задача фоновая, об отказе сообщает job["status"]."""
    started = time.perf_counter()
    job = JOBS[job_id]
    job["status"] = "processing"
    try:
        info = probe(path)
        step = step_for(info.fps, sampled_fps)
        job["log"].append(
            f"Запись {info.duration_ms / 1000:.1f} с, {info.width}×{info.height}, "
            f"{info.fps:.2f} к/с — берём каждый {step}-й кадр."
        )
        data = load_gallery()
        if not data["faces"]:
            job["status"] = "failed"
            job["error"] = "галерея пуста — сначала добавь людей на вкладке «Галерея»"
            return

        presence: dict[str, dict] = {}
        for frame in iter_frames(path, step=step, limit=max_frames):
            faces = process_frame(frame.image)
            h, w = frame.image.shape[:2]
            face_results = []
            for face in faces:
                ranking = rank_against_gallery(face["emb"], data, HEAVY_MODEL, include_thumb=False)
                best = ranking[0] if ranking and ranking[0]["sims"][HEAVY_MODEL] >= threshold else None
                face_results.append({"bbox_frac": face["bbox_frac"], "score": face["score"], "match": best})
                if best:
                    p = presence.setdefault(best["name"], {
                        "name": best["name"], "first_seen_ms": frame.timestamp_ms,
                        "last_seen_ms": frame.timestamp_ms, "frames_present": 0, "best_sim": 0.0,
                    })
                    p["last_seen_ms"] = frame.timestamp_ms
                    p["frames_present"] += 1
                    p["best_sim"] = max(p["best_sim"], best["sims"][HEAVY_MODEL])

            summary = ", ".join(f"{f['match']['name']} ({f['match']['sims'][HEAVY_MODEL]})" for f in face_results if f["match"])
            job["log"].append(f"{frame.timestamp_ms} мс: {summary or ('лиц не найдено' if not faces else 'не распознаны')}")
            job["frames"].append({
                "timestamp_ms": frame.timestamp_ms,
                "frame_b64": to_b64_jpeg(resize_for_display(frame.image, PROGRESS_PREVIEW_SIDE)),
                "faces": face_results,
            })

        job["presence"] = sorted(presence.values(), key=lambda p: p["last_seen_ms"] - p["first_seen_ms"], reverse=True)
        job["log"].append(f"Готово: {len(job['frames'])} кадров, узнано персон: {len(presence)}, "
                           f"{time.perf_counter() - started:.1f} с.")
        job["status"] = "done"
    except Exception as error:  # noqa: BLE001 — фон: отказ должен попасть в статус, не в необработанное исключение
        job["status"] = "failed"
        job["error"] = f"{type(error).__name__}: {error}"
        job["log"].append(f"Ошибка: {job['error']}")
    finally:
        path.unlink(missing_ok=True)
