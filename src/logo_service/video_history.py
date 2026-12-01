"""Сохранённые результаты проверки видео — переживают перезапуск сервиса.

Хранит не исходный файл записи, а то, что уже посчитано при разборе:
покадровые миниатюры с находками (JobStatus.frames), отчёт по экспозиции
бренда и компактное mp4-превью записи (video/preview.py). Превью нужно, чтобы
история показывала запись плавно: из миниатюр 2,5 кадра в секунду плавный
показ не собрать. Список (list_all) не отдаёт ни кадры, ни файл — их может
быть много, достаточно полей сводки.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import delete as sa_delete
from sqlalchemy import select

from logo_service.gallery_db import GALLERY_DIR, get_engine, video_checks

# Превью лежат рядом с базой галереи: этот каталог уже смонтирован томом в
# deploy/logos/docker-compose.yml, поэтому переживает пересоздание контейнера.
# Переопределяется в тестах, чтобы не писать в настоящий data/gallery.
VIDEO_PREVIEW_DIR_ENV = "LOGO_VIDEO_PREVIEW_DIR"
# Превью, не попавшее в историю (вкладку закрыли до сохранения), иначе
# копилось бы вечно: разбор уже закончен, а записи в базе нет.
ORPHAN_MAX_AGE_HOURS = 24


def video_dir() -> Path:
    """Каталог превью — читается на каждый вызов, а не при импорте: тесты
    задают его переменной окружения уже после загрузки модуля."""
    override = os.environ.get(VIDEO_PREVIEW_DIR_ENV, "").strip()
    return Path(override) if override else GALLERY_DIR / "video_previews"


def preview_path(media_id: str) -> Path:
    """Куда process_video кладёт превью. Имя — media_id: записи в истории
    ещё нет, она появляется только после сохранения результата."""
    return video_dir() / f"{_safe_name(media_id)}.mp4"


def preview_name(media_id: str) -> str | None:
    """Имя готового превью для сохранения в историю; None — превью не вышло."""
    if not media_id:
        return None
    path = preview_path(media_id)
    return path.name if path.is_file() else None


def video_file(check_id: str) -> Path | None:
    """Файл превью сохранённой проверки; None — видео нет или уже удалено."""
    engine = get_engine()
    with engine.connect() as connection:
        row = connection.execute(
            select(video_checks.c.video_name).where(video_checks.c.id == check_id)
        ).first()
    if row is None or not row.video_name:
        return None
    path = video_dir() / Path(row.video_name).name
    return path if path.is_file() else None


def save(
    source_name: str,
    detector: str,
    encoder: str,
    preset: str,
    frames: list[dict[str, Any]],
    exposure_report: dict[str, Any] | None,
    video_name: str | None = None,
) -> str:
    check_id = str(uuid.uuid4())
    engine = get_engine()
    with engine.begin() as connection:
        connection.execute(
            video_checks.insert().values(
                id=check_id,
                created_at=datetime.now(UTC).isoformat(timespec="seconds"),
                source_name=source_name,
                detector=detector,
                encoder=encoder,
                preset=preset,
                frames=json.dumps(frames, ensure_ascii=False),
                exposure_report=json.dumps(exposure_report, ensure_ascii=False) if exposure_report else None,
                video_name=video_name,
            )
        )
    # Заодно убираем превью, до истории не дошедшие: сохранение — та точка,
    # где и так трогаем диск, отдельный фон для этого не нужен.
    prune_orphans()
    return check_id


def prune_orphans(max_age_hours: int = ORPHAN_MAX_AGE_HOURS) -> int:
    """Удалить превью, на которые не ссылается ни одна запись истории.

    Свежие не трогаем: сохранение может идти прямо сейчас, между концом
    разбора и запросом клиента. Возвращает число удалённых файлов.
    """
    directory = video_dir()
    if not directory.is_dir():
        return 0
    engine = get_engine()
    with engine.connect() as connection:
        referenced = {
            row.video_name
            for row in connection.execute(select(video_checks.c.video_name)).all()
            if row.video_name
        }
    cutoff = time.time() - max_age_hours * 3600
    removed = 0
    for path in directory.iterdir():
        if not path.is_file() or path.name in referenced:
            continue
        try:
            if path.stat().st_mtime > cutoff:
                continue
            path.unlink()
        except OSError:
            continue
        removed += 1
    return removed


def list_all(limit: int = 60) -> list[dict[str, Any]]:
    engine = get_engine()
    with engine.connect() as connection:
        rows = connection.execute(
            select(
                video_checks.c.id,
                video_checks.c.created_at,
                video_checks.c.source_name,
                video_checks.c.detector,
                video_checks.c.encoder,
                video_checks.c.preset,
                video_checks.c.exposure_report,
                video_checks.c.video_name,
            )
            .order_by(video_checks.c.created_at.desc())
            .limit(limit)
        ).all()
    return [
        {
            "id": row.id,
            "created_at": row.created_at,
            "source_name": row.source_name,
            "detector": row.detector,
            "encoder": row.encoder,
            "preset": row.preset,
            "exposure_report": json.loads(row.exposure_report) if row.exposure_report else None,
            # Без кадров и файла: сводке достаточно знать, есть ли плавный просмотр.
            "has_video": bool(row.video_name),
        }
        for row in rows
    ]


def get_detail(check_id: str) -> dict[str, Any] | None:
    engine = get_engine()
    with engine.connect() as connection:
        row = connection.execute(select(video_checks).where(video_checks.c.id == check_id)).first()
    if row is None:
        return None
    return {
        "id": row.id,
        "created_at": row.created_at,
        "source_name": row.source_name,
        "detector": row.detector,
        "encoder": row.encoder,
        "preset": row.preset,
        "frames": json.loads(row.frames),
        "exposure_report": json.loads(row.exposure_report) if row.exposure_report else None,
        "has_video": bool(row.video_name),
    }


def delete(check_id: str) -> bool:
    engine = get_engine()
    with engine.begin() as connection:
        row = connection.execute(
            select(video_checks.c.video_name).where(video_checks.c.id == check_id)
        ).first()
        result = connection.execute(sa_delete(video_checks).where(video_checks.c.id == check_id))
    # Файл — после строки в базе: если удаление строки не удалось, превью
    # останется живым и запись не сломается.
    if row is not None and row.video_name:
        (video_dir() / Path(row.video_name).name).unlink(missing_ok=True)
    return result.rowcount > 0


def clear_all() -> None:
    engine = get_engine()
    with engine.begin() as connection:
        connection.execute(sa_delete(video_checks))
    directory = video_dir()
    if directory.is_dir():
        for path in directory.iterdir():
            if path.is_file():
                try:
                    path.unlink()
                except OSError:
                    continue


def _safe_name(value: str) -> str:
    """Имя файла из идентификатора: только буквы, цифры, дефис и подчёркивание.

    Идентификаторы приходят с клиента (media_id при сохранении), и без этого
    «../» в значении увёл бы путь за каталог превью.
    """
    return "".join(character for character in value if character.isalnum() or character in "-_")


__all__ = [
    "clear_all",
    "delete",
    "get_detail",
    "list_all",
    "preview_name",
    "preview_path",
    "prune_orphans",
    "save",
    "video_dir",
    "video_file",
]
