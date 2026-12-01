"""Сохранённые результаты проверки картинки — «История» в интерфейсе.

Явное сохранение, не автоматическое — см. check_history.py. Детекции
присылает браузер (уже посчитаны при проверке, пересчитывать незачем);
детектор/кодировщик/режим сервис берёт из собственного состояния, а не из
запроса — иначе сохранённая история описывала бы не то, чем действительно
считалось.
"""

from __future__ import annotations

import io
import json
import shutil
import uuid

from fastapi import APIRouter, Depends, Form, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import ValidationError
from starlette.responses import Response

from logo_service import check_history, model_info
from logo_service.check_archive import CheckArchiveIngestor, get_check_archive_ingestor
from logo_service.gallery_db import GALLERY_DIR
from logo_service.pipeline import LogoPipeline, get_pipeline
from logo_service.schemas import Detection

router = APIRouter(prefix="/api/checks", tags=["checks"])

IMAGE_MEDIA_TYPE = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp"}


@router.post("", include_in_schema=False)
async def save_check(
    media: UploadFile,
    detections: str = Form(...),
    source_name: str = Form(""),
    batch_id: str = Form(""),
    batch_name: str = Form(""),
    pipeline: LogoPipeline = Depends(get_pipeline),
) -> dict:
    data = await media.read()
    try:
        image = Image.open(io.BytesIO(data))
        width, height = image.size
        image_format = image.format
    except UnidentifiedImageError as error:
        raise HTTPException(status_code=422, detail="Файл не является изображением") from error

    try:
        parsed = [Detection(**item) for item in json.loads(detections)]
    except (json.JSONDecodeError, ValidationError, TypeError) as error:
        raise HTTPException(status_code=422, detail=f"Некорректные детекции: {error}") from error

    check_id = check_history.save(
        image=data,
        image_format=image_format,
        width=width,
        height=height,
        source_name=source_name or media.filename or "без имени",
        detector=pipeline.detector_name,
        encoder=pipeline.encoder_name,
        preset=pipeline.preset_name,
        detections=[item.model_dump() for item in parsed],
        batch_id=batch_id or None,
        batch_name=batch_name,
        # Снимок нужен только первому кадру загрузки; остальным он ни к чему,
        # а хеш весов и чтение реестра — лишняя работа на каждом кадре.
        models=None
        if batch_id and check_history.batch_exists(batch_id)
        else model_info.describe_models(pipeline),
    )
    return {"id": check_id}


@router.get("", include_in_schema=False)
async def list_checks(limit: int = 60, batch: str | None = None) -> dict:
    return {"checks": check_history.list_all(min(max(limit, 1), 1000), batch)}


@router.get("/batches", include_in_schema=False)
async def list_batches(limit: int = 20, offset: int = 0) -> dict:
    return {"batches": check_history.list_batches(min(max(limit, 1), 100), max(offset, 0))}


@router.delete("/batches/{batch_id}", status_code=204, response_model=None, include_in_schema=False)
async def delete_batch(batch_id: str) -> None:
    if not check_history.delete_batch(batch_id):
        raise HTTPException(status_code=404, detail="Загрузка не найдена")


@router.post("/archive", include_in_schema=False)
async def upload_archive(
    media: UploadFile,
    pipeline: LogoPipeline = Depends(get_pipeline),
    ingestor: CheckArchiveIngestor = Depends(get_check_archive_ingestor),
) -> dict:
    """Один ZIP-архив — тот же путь, что выбор нескольких картинок сразу, без
    отдельной кнопки «папка» (см. ImageDetect.tsx, isZip). Сам приём (сеть) и
    разбор (детекция на каждой картинке — минуты, не секунды) разнесены:
    здесь архив только сохраняется на диск и уходит в фоновый поток, ответ —
    сразу; ход виден через GET /archive/status/{batch_id}. Без разделения
    ответ не вернулся бы, пока не обработан весь архив — ровно то, от чего уже
    избавились в загрузке набора (annotation/archive_ingest.py)."""
    name = media.filename or "архив.zip"
    if not name.lower().endswith(".zip"):
        raise HTTPException(status_code=422, detail="Нужен ZIP-архив")
    batch = str(uuid.uuid4())
    tmp_dir = GALLERY_DIR / "_tmp_uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / f"{batch}.zip"
    with tmp_path.open("wb") as out:
        shutil.copyfileobj(media.file, out)
    ingestor.start(pipeline, tmp_path, name, batch)
    return {"batch_id": batch}


@router.get("/archive/status/{batch_id}", include_in_schema=False)
async def archive_status(
    batch_id: str, ingestor: CheckArchiveIngestor = Depends(get_check_archive_ingestor)
) -> dict:
    """Ход фонового разбора архива этой партии — опрос, пока идёт загрузка."""
    status = ingestor.status(batch_id)
    if status is None:
        detail = "Партия не найдена — разбор не запускался или сервис перезапускался"
        raise HTTPException(status_code=404, detail=detail)
    return status


@router.get("/{check_id}/image", include_in_schema=False)
async def check_image(check_id: str) -> Response:
    found = check_history.get_image(check_id)
    if found is None:
        raise HTTPException(status_code=404, detail="Результат не найден")
    data, image_format = found
    media_type = IMAGE_MEDIA_TYPE.get(image_format or "", "application/octet-stream")
    return Response(content=data, media_type=media_type)


@router.get("/{check_id}/thumb", include_in_schema=False)
async def check_thumb(check_id: str) -> Response:
    """Уменьшенная копия кадра для сетки истории — не полноразмерный исходник.

    Отдавать в плитку исходник из БД (мегабайты на кадр) — то, из-за чего
    открытая пачка грузилась минутами. Миниатюра кэшируется на диске
    (check_history.thumbnail), поэтому повторные заходы её не пересчитывают.
    """
    data = check_history.thumbnail(check_id)
    if data is None:
        raise HTTPException(status_code=404, detail="Результат не найден")
    return Response(
        content=data,
        media_type="image/jpeg",
        # Кадр неизменяем — браузер может кэшировать надолго.
        headers={"Cache-Control": "private, max-age=86400"},
    )


@router.delete("/{check_id}", status_code=204, response_model=None, include_in_schema=False)
async def delete_check(check_id: str) -> None:
    if not check_history.delete(check_id):
        raise HTTPException(status_code=404, detail="Результат не найден")
