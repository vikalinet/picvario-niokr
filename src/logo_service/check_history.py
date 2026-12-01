"""Сохранённые результаты проверки картинки — переживают перезапуск сервиса.

Сохранение — явным действием оператора («Сохранить результат»), не каждой
проверки подряд: при переключении детектора/кодировщика/режима один и тот же
кадр проверяется заново автоматически (ImageDetect.tsx, rerunKey), и
автосохранение каждого прогона захламило бы галерею повторами.

Детекции уже посчитаны к моменту сохранения — повторный прогон конвейера не
нужен, сохраняются готовый результат и то, чем он получен (детектор,
кодировщик, режим — из уже разрешённого pipeline, не из того, что прислал
браузер: для истории важна настоящая конфигурация сервиса, а не то, что
клиент о ней думает).
"""

from __future__ import annotations

import io
import json
import uuid
from datetime import UTC, datetime
from typing import Any

from PIL import Image
from sqlalchemy import case, func, select
from sqlalchemy import delete as sa_delete

from logo_service.gallery_db import GALLERY_DIR, check_batches, check_results, get_engine

# Миниатюры для сетки истории. Исходник кадра лежит в БД целиком
# (check_results.image) — отдавать его в плитку сетки слишком тяжело, поэтому
# уменьшенная копия кешируется на диске (в томе галереи) по неизменяемому id.
THUMB_SIDE = 480
THUMB_DIR = GALLERY_DIR / "check_thumbs"


def save(
    image: bytes,
    image_format: str | None,
    width: int,
    height: int,
    source_name: str,
    detector: str,
    encoder: str,
    preset: str,
    detections: list[dict[str, Any]],
    batch_id: str | None = None,
    batch_name: str = "",
    models: dict[str, Any] | None = None,
) -> str:
    """Без batch_id кадр — отдельная загрузка из одного кадра. Загрузка создаётся
    при первом сохранённом кадре и дальше только пополняется: снимок моделей
    фиксируется один раз, по первому кадру."""
    check_id = str(uuid.uuid4())
    batch_id = batch_id or str(uuid.uuid4())
    now = datetime.now(UTC).isoformat(timespec="seconds")
    engine = get_engine()
    with engine.begin() as connection:
        if (
            connection.execute(select(check_batches.c.id).where(check_batches.c.id == batch_id)).first()
            is None
        ):
            connection.execute(
                check_batches.insert().values(
                    id=batch_id,
                    created_at=now,
                    name=batch_name or source_name,
                    models=json.dumps(models or {}, ensure_ascii=False),
                )
            )
        connection.execute(
            check_results.insert().values(
                id=check_id,
                created_at=now,
                source_name=source_name,
                width=width,
                height=height,
                image=image,
                image_format=image_format,
                detector=detector,
                encoder=encoder,
                preset=preset,
                detections=json.dumps(detections, ensure_ascii=False),
                batch_id=batch_id,
            )
        )
    return check_id


def list_all(limit: int = 60, batch_id: str | None = None) -> list[dict[str, Any]]:
    engine = get_engine()
    query = (
        select(
            check_results.c.id,
            check_results.c.created_at,
            check_results.c.source_name,
            check_results.c.width,
            check_results.c.height,
            check_results.c.detector,
            check_results.c.encoder,
            check_results.c.preset,
            check_results.c.detections,
        )
        .order_by(check_results.c.created_at.desc())
        .limit(limit)
    )
    if batch_id is not None:
        # Внутри загрузки — в порядке обработки, как шла пачка.
        query = (
            query.where(check_results.c.batch_id == batch_id)
            .order_by(None)
            .order_by(check_results.c.created_at)
        )
    with engine.connect() as connection:
        rows = connection.execute(query).all()
    return [
        {
            "id": row.id,
            "created_at": row.created_at,
            "source_name": row.source_name,
            "width": row.width,
            "height": row.height,
            "detector": row.detector,
            "encoder": row.encoder,
            "preset": row.preset,
            "detections": json.loads(row.detections),
        }
        for row in rows
    ]


def batch_exists(batch_id: str) -> bool:
    with get_engine().connect() as connection:
        return (
            connection.execute(select(check_batches.c.id).where(check_batches.c.id == batch_id)).first()
            is not None
        )


def _adopt_legacy_checks() -> None:
    """Кадры, сохранённые до появления загрузок, — каждый отдельной загрузкой,
    с тем немногим, что про модели известно (имена, без версий весов)."""
    engine = get_engine()
    with engine.begin() as connection:
        rows = connection.execute(
            select(check_results)
            .with_only_columns(
                check_results.c.id,
                check_results.c.created_at,
                check_results.c.source_name,
                check_results.c.detector,
                check_results.c.encoder,
                check_results.c.preset,
            )
            .where(check_results.c.batch_id.is_(None))
        ).all()
        for row in rows:
            batch_id = str(uuid.uuid4())
            legacy = {"legacy": True, "detector": row.detector, "encoder": row.encoder, "preset": row.preset}
            connection.execute(
                check_batches.insert().values(
                    id=batch_id,
                    created_at=row.created_at,
                    name=row.source_name,
                    models=json.dumps(legacy, ensure_ascii=False),
                )
            )
            connection.execute(
                check_results.update().where(check_results.c.id == row.id).values(batch_id=batch_id)
            )


def list_batches(limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
    """Загрузки, новые сверху: сколько кадров, на скольких найден логотип, чем считали.

    offset — для подгрузки страницами с интерфейса (CheckHistory.tsx): список
    загрузок растёт без ограничения, и отдавать его целиком при каждом заходе
    на страницу незачем.
    """
    _adopt_legacy_checks()
    engine = get_engine()
    with engine.connect() as connection:
        rows = connection.execute(
            select(check_batches).order_by(check_batches.c.created_at.desc()).limit(limit).offset(offset)
        ).all()
        counts = {
            row.batch_id: (row.total, row.found)
            for row in connection.execute(
                select(
                    check_results.c.batch_id,
                    func.count().label("total"),
                    func.sum(case((check_results.c.detections != "[]", 1), else_=0)).label("found"),
                ).group_by(check_results.c.batch_id)
            )
        }
    return [
        {
            "id": row.id,
            "created_at": row.created_at,
            "name": row.name,
            "models": json.loads(row.models),
            "total": counts.get(row.id, (0, 0))[0],
            "found": int(counts.get(row.id, (0, 0))[1] or 0),
        }
        for row in rows
    ]


def delete_batch(batch_id: str) -> bool:
    engine = get_engine()
    with engine.begin() as connection:
        check_ids = [
            row.id
            for row in connection.execute(
                select(check_results.c.id).where(check_results.c.batch_id == batch_id)
            )
        ]
        connection.execute(sa_delete(check_results).where(check_results.c.batch_id == batch_id))
        result = connection.execute(sa_delete(check_batches).where(check_batches.c.id == batch_id))
    _drop_thumbs(check_ids)
    return result.rowcount > 0


def get_image(check_id: str) -> tuple[bytes, str | None] | None:
    engine = get_engine()
    with engine.connect() as connection:
        row = connection.execute(
            select(check_results.c.image, check_results.c.image_format).where(check_results.c.id == check_id)
        ).first()
    return (row.image, row.image_format) if row else None


def thumbnail(check_id: str, side: int = THUMB_SIDE) -> bytes | None:
    """Уменьшенная копия сохранённого кадра с кэшем на диске.

    Нужна сетке истории: полноразмерный кадр из БД в плитке грузится слишком
    долго (десятки МБ на открытую пачку). Ключ (id кадра) не меняется, поэтому
    кэш не нужно инвалидировать — миниатюра живёт до удаления кадра.
    """
    path = THUMB_DIR / f"{check_id}_{side}.jpg"
    if path.exists():
        return path.read_bytes()
    found = get_image(check_id)
    if found is None:
        return None
    data, _image_format = found
    with Image.open(io.BytesIO(data)) as opened:
        # Для JPEG draft просит декодер выдать сразу уменьшенную копию, не
        # разворачивая 40-мегапиксельный кадр целиком в память: для снимков
        # 7800×5200 это разница в сотни МБ и секунды на генерацию миниатюры.
        opened.draft("RGB", (side, side))
        image = opened.convert("RGB")
    image.thumbnail((side, side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=82)
    payload = buffer.getvalue()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return payload


def _drop_thumbs(check_ids: list[str]) -> None:
    """Убрать кэш миниатюр для удалённых кадров. Отсутствие — не ошибка."""
    if not THUMB_DIR.exists():
        return
    for check_id in check_ids:
        for stale in THUMB_DIR.glob(f"{check_id}_*.jpg"):
            stale.unlink(missing_ok=True)


def delete(check_id: str) -> bool:
    engine = get_engine()
    with engine.begin() as connection:
        batch_id = connection.execute(
            select(check_results.c.batch_id).where(check_results.c.id == check_id)
        ).scalar()
        result = connection.execute(sa_delete(check_results).where(check_results.c.id == check_id))
        # Убрали последний кадр загрузки — сама загрузка без кадров не нужна.
        if (
            batch_id
            and not connection.execute(
                select(check_results.c.id).where(check_results.c.batch_id == batch_id).limit(1)
            ).first()
        ):
            connection.execute(sa_delete(check_batches).where(check_batches.c.id == batch_id))
    _drop_thumbs([check_id])
    return result.rowcount > 0


def clear_all() -> None:
    engine = get_engine()
    with engine.begin() as connection:
        connection.execute(sa_delete(check_results))
        connection.execute(sa_delete(check_batches))
    if THUMB_DIR.exists():
        for stale in THUMB_DIR.glob("*.jpg"):
            stale.unlink(missing_ok=True)
