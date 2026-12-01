"""POST /detect/*, GET /jobs/*, GET /brand-exposure/* — детекция логотипов и экспозиция бренда.

/detect/image работает на реальном конвейере (см. logo_service.pipeline): предложения
регионов первой ступенью плюс сопоставление с галереей эталонов второй.

/detect/video разбирает запись покадрово с прореживанием и считает экспозицию бренда:
длительность присутствия и занимаемую долю площади кадра. Работа длительная, поэтому
задача принимается и выполняется в фоне: состояние опрашивается через /jobs/{id},
готовый отчёт забирается через /brand-exposure/{id}.
"""

from __future__ import annotations

import io
import tempfile
import uuid
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from logo_service.brands import BrandDictionary
from logo_service.pipeline import LogoPipeline, get_pipeline
from logo_service.schemas import (
    BrandExposureReport,
    DetectionResult,
    JobStatus,
    JobStatusEnum,
)
from logo_service.store import store
from logo_service.video.processing import DEFAULT_SAMPLED_FPS, process_video, to_detection

router = APIRouter(tags=["detect"])


@router.post("/detect/image", response_model=DetectionResult)
async def detect_image(
    media: UploadFile,
    pipeline: LogoPipeline = Depends(get_pipeline),
) -> DetectionResult:
    try:
        image = Image.open(io.BytesIO(await media.read())).convert("RGB")
    except UnidentifiedImageError as error:
        raise HTTPException(status_code=422, detail="Файл не является изображением") from error

    media_id = str(uuid.uuid4())
    dictionary = BrandDictionary.load()
    detections = [to_detection(found, dictionary) for found in pipeline.detect(image)]
    return DetectionResult(media_id=media_id, detections=detections)


@router.post("/detect/video", response_model=JobStatus, status_code=202)
async def detect_video(
    media: UploadFile,
    background: BackgroundTasks,
    sampled_fps: float = DEFAULT_SAMPLED_FPS,
    max_frames: int = 0,
    pipeline: LogoPipeline = Depends(get_pipeline),
) -> JobStatus:
    """Ставит запись в обработку и сразу возвращает задачу.

    Ответ приходит до окончания работы: минута записи обрабатывается порядка
    тридцати секунд на видеокарте и минуты на процессоре. Состояние опрашивается
    через /jobs/{id}, готовый отчёт забирается через /brand-exposure/{id}.
    """
    media_id = str(uuid.uuid4())
    job_id = str(uuid.uuid4())

    # Файл кладётся на диск, а не держится в памяти: записи бывают крупными, а
    # декодеру всё равно нужен путь.
    suffix = Path(media.filename or "").suffix or ".mp4"
    # Без with: файл должен пережить этот запрос — его читает и затем удаляет
    # фоновая обработка (process_video).
    handle = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)  # noqa: SIM115
    try:
        handle.write(await media.read())
    finally:
        handle.close()

    job = JobStatus(job_id=job_id, status=JobStatusEnum.queued, media_id=media_id)
    store.jobs[job_id] = job
    background.add_task(
        process_video,
        Path(handle.name),
        job_id,
        media_id,
        pipeline,
        sampled_fps=sampled_fps,
        max_frames=max_frames,
    )
    return job


@router.get("/jobs/{job_id}", response_model=JobStatus)
async def get_job(job_id: str, frames_from: int = 0) -> JobStatus:
    """Состояние задачи. frames_from — сколько кадров клиент уже получил.

    Кадры хода обработки несут превью, и без этого параметра каждый опрос
    отдавал бы их все заново: для минутной записи — сотни превью на запрос,
    раз в секунду. С ним опрос забирает только новые.
    """
    job = store.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Задача не найдена")
    if frames_from <= 0:
        return job
    return job.model_copy(update={"frames": job.frames[frames_from:]})


@router.get("/brand-exposure/{job_id}", response_model=BrandExposureReport)
async def get_brand_exposure(job_id: str) -> BrandExposureReport:
    report = store.exposure_reports.get(job_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Отчёт по экспозиции бренда не найден")
    return report
