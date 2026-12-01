"""Сохранённые результаты проверки видео — «История» для записей.

Как и у картинок (routes_checks.py): явное сохранение по завершении разбора,
не каждого промежуточного кадра. Кадры и отчёт браузер уже получил из /jobs
и /brand-exposure — пересчитывать не нужно, детектор/кодировщик/режим сервис
берёт из собственного состояния, не из того, что прислал клиент.

Превью записи (компактный mp4) сервер сделал ещё при разборе, до статуса
done; сохранение получает media_id и привязывает готовый файл к строке
истории. GET /{id}/video отдаёт его с поддержкой Range — без этого браузер
не сможет перематывать запись.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Form, HTTPException, Request
from pydantic import TypeAdapter, ValidationError
from starlette.responses import StreamingResponse

from logo_service import video_history
from logo_service.pipeline import LogoPipeline, get_pipeline
from logo_service.schemas import BrandExposureReport, FrameProgress

router = APIRouter(prefix="/api/video-checks", tags=["video-checks"])

_frames_adapter = TypeAdapter(list[FrameProgress])

# Кусок файла на итерацию отдачи. 64 КиБ — достаточно, чтобы браузер не
# простаивал, и мало, чтобы не держать в памяти целую запись.
CHUNK_SIZE = 64 * 1024


@router.post("", include_in_schema=False)
async def save_video_check(
    frames: str = Form(...),
    exposure_report: str | None = Form(None),
    source_name: str = Form(""),
    media_id: str = Form(""),
    pipeline: LogoPipeline = Depends(get_pipeline),
) -> dict:
    try:
        parsed_frames = _frames_adapter.validate_json(frames)
    except ValidationError as error:
        raise HTTPException(status_code=422, detail=f"Некорректные кадры: {error}") from error

    parsed_report: dict[str, Any] | None = None
    if exposure_report:
        try:
            parsed_report = BrandExposureReport.model_validate_json(exposure_report).model_dump()
        except ValidationError as error:
            raise HTTPException(status_code=422, detail=f"Некорректный отчёт: {error}") from error

    check_id = video_history.save(
        source_name=source_name or "без имени",
        detector=pipeline.detector_name,
        encoder=pipeline.encoder_name,
        preset=pipeline.preset_name,
        frames=[item.model_dump() for item in parsed_frames],
        exposure_report=parsed_report,
        # Нет превью (ffmpeg недоступен, старый клиент без media_id) — история
        # останется с покадровым просмотром, сохранение от этого не падает.
        video_name=video_history.preview_name(media_id),
    )
    return {"id": check_id}


@router.get("", include_in_schema=False)
async def list_video_checks(limit: int = 60) -> dict:
    return {"checks": video_history.list_all(min(max(limit, 1), 200))}


@router.get("/{check_id}", include_in_schema=False)
async def video_check_detail(check_id: str) -> dict:
    detail = video_history.get_detail(check_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Результат не найден")
    return detail


@router.get("/{check_id}/video", include_in_schema=False)
async def video_check_video(check_id: str, request: Request) -> StreamingResponse:
    path = video_history.video_file(check_id)
    if path is None:
        raise HTTPException(status_code=404, detail="Запись не найдена")

    size = path.stat().st_size
    bounds = _range_bounds(request.headers.get("range"), size)
    first, last = bounds if bounds is not None else (0, size - 1)
    length = last - first + 1

    headers = {
        "Accept-Ranges": "bytes",
        "Content-Length": str(length),
        # Файл неизменяем: он создан один раз при разборе и живёт до удаления
        # записи из истории. Повторное открытие берётся из кеша браузера.
        "Cache-Control": "private, max-age=86400",
    }
    if bounds is not None:
        headers["Content-Range"] = f"bytes {first}-{last}/{size}"

    return StreamingResponse(
        _file_chunks(path, first, length),
        status_code=206 if bounds is not None else 200,
        media_type="video/mp4",
        headers=headers,
    )


@router.delete("/{check_id}", status_code=204, response_model=None, include_in_schema=False)
async def delete_video_check(check_id: str) -> None:
    if not video_history.delete(check_id):
        raise HTTPException(status_code=404, detail="Результат не найден")


def _range_bounds(header: str | None, size: int) -> tuple[int, int] | None:
    """Границы (первый и последний байт включительно) из заголовка Range.

    None — отдать файл целиком: заголовка нет, он не по формату или диапазон
    неудовлетворим. Поддержки Range в FileResponse установленной версии
    Starlette нет, поэтому разбор здесь свой — но он и нужен-то для одного
    случая: `bytes=...` из тега <video>.
    """
    if not header or not header.startswith("bytes=") or size <= 0:
        return None
    spec = header[len("bytes=") :].split(",", 1)[0].strip()
    first_text, separator, last_text = spec.partition("-")
    if not separator:
        return None
    try:
        if first_text:
            first = int(first_text)
            last = int(last_text) if last_text else size - 1
        else:
            # bytes=-N — последние N байт: так браузер иногда просит хвост mp4
            # с индексом, если файл отдан без faststart.
            length = int(last_text)
            if length <= 0:
                return None
            first = max(size - length, 0)
            last = size - 1
    except ValueError:
        return None
    if first < 0 or first >= size or first > last:
        return None
    return first, min(last, size - 1)


def _file_chunks(path: Path, offset: int, length: int) -> Iterator[bytes]:
    """Кусок файла с нужного смещения — файл читается по мере отдачи, а не
    целиком в память: записи бывают крупными."""
    with path.open("rb") as handle:
        handle.seek(offset)
        remaining = length
        while remaining > 0:
            chunk = handle.read(min(CHUNK_SIZE, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk
