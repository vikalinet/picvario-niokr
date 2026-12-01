"""Регистрация бренда, которая переживает перезапуск сервиса.

В базе (gallery_db.py) хранятся только исходные эталоны (байт в байт, как
загружены) и параметры регистрации (сколько синтетических вариантов,
начальное значение генератора) — не готовые эмбеддинги и не превью. При
восстановлении после перезапуска регистрация прогоняется заново тем же
кодом, что и обычная загрузка через POST /classes: так галерея всегда
посчитана ТЕКУЩИМ кодировщиком, а не сериализованным и способным молча
устареть при его смене (в проекте кодировщик уже менялся несколько раз —
см. notes/progress.md).

register() — общая точка входа и для живой загрузки через API (routes_classes.py),
и для восстановления при старте (reload_into, вызывается из pipeline.get_pipeline()
отложенным импортом — иначе цикл: pipeline → gallery_persistence → pipeline).
"""

from __future__ import annotations

import base64
import io
import random
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from PIL import Image
from sqlalchemy import delete as sa_delete
from sqlalchemy import select

from logo_service.gallery_db import (
    gallery_classes,
    gallery_descriptions,
    gallery_exemplars,
    get_engine,
)
from logo_service.schemas import LogoClass, LogoClassCreated
from logo_service.store import store
from logo_service.synth import onboarding
from logo_service.synth.generator import flatten_on_neutral

if TYPE_CHECKING:
    from logo_service.pipeline import LogoPipeline

MAX_PREVIEWS = 40  # сколько вариантов показывать оператору (до 5 эталонов по 8)
PREVIEW_SIDE = 220  # сторона превью в пикселях


def to_data_uri(image: Image.Image, side: int = PREVIEW_SIDE) -> str:
    """Уменьшенная копия варианта как data URI — вкладывается прямо в ответ.

    Прозрачный фон заменяется нейтральным (flatten_on_neutral), а не чёрным:
    иначе чёрная надпись на фирменном PNG исчезает в превью.
    """
    preview = flatten_on_neutral(image)
    preview.thumbnail((side, side), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    preview.save(buffer, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def save(
    class_id: str,
    name: str,
    raw_exemplars: list[tuple[bytes, str | None]],
    synthetic_variants: int,
    seed: int,
    description: str = "",
) -> None:
    """raw_exemplars — (байты, Image.format) на каждый эталон, сохраняются байт в байт."""
    engine = get_engine()
    with engine.begin() as connection:
        connection.execute(sa_delete(gallery_exemplars).where(gallery_exemplars.c.class_id == class_id))
        connection.execute(sa_delete(gallery_classes).where(gallery_classes.c.class_id == class_id))
        connection.execute(sa_delete(gallery_descriptions).where(gallery_descriptions.c.class_id == class_id))
        connection.execute(
            gallery_classes.insert().values(
                class_id=class_id,
                name=name,
                synthetic_variants=synthetic_variants,
                seed=seed,
                created_at=datetime.now(UTC).isoformat(timespec="seconds"),
            )
        )
        if description.strip():
            connection.execute(
                gallery_descriptions.insert().values(class_id=class_id, description=description.strip())
            )
        if raw_exemplars:
            connection.execute(
                gallery_exemplars.insert(),
                [
                    {"class_id": class_id, "position": index, "data": data, "image_format": image_format}
                    for index, (data, image_format) in enumerate(raw_exemplars)
                ],
            )


def delete(class_id: str) -> None:
    engine = get_engine()
    with engine.begin() as connection:
        connection.execute(sa_delete(gallery_exemplars).where(gallery_exemplars.c.class_id == class_id))
        connection.execute(sa_delete(gallery_classes).where(gallery_classes.c.class_id == class_id))
        connection.execute(sa_delete(gallery_descriptions).where(gallery_descriptions.c.class_id == class_id))


def clear_all() -> None:
    engine = get_engine()
    with engine.begin() as connection:
        connection.execute(sa_delete(gallery_exemplars))
        connection.execute(sa_delete(gallery_classes))
        connection.execute(sa_delete(gallery_descriptions))


def _iter_persisted() -> list[tuple[str, str, list[Image.Image], int, int, str]]:
    """(class_id, name, эталоны, synthetic_variants, seed, описание) для каждого бренда."""
    engine = get_engine()
    found = []
    with engine.connect() as connection:
        classes = connection.execute(select(gallery_classes).order_by(gallery_classes.c.created_at)).all()
        for row in classes:
            exemplar_rows = connection.execute(
                select(gallery_exemplars.c.data)
                .where(gallery_exemplars.c.class_id == row.class_id)
                .order_by(gallery_exemplars.c.position)
            ).all()
            if not exemplar_rows:
                continue
            description = connection.execute(
                select(gallery_descriptions.c.description).where(
                    gallery_descriptions.c.class_id == row.class_id
                )
            ).scalar()
            try:
                images: list[Image.Image] = [
                    Image.open(io.BytesIO(exemplar.data)) for exemplar in exemplar_rows
                ]
                for image in images:
                    image.load()  # прочитать до закрытия потока BytesIO
                found.append(
                    (
                        str(row.class_id),
                        str(row.name),
                        images,
                        int(row.synthetic_variants),
                        int(row.seed),
                        str(description or ""),
                    )
                )
            except (OSError, ValueError) as error:
                print(f"[gallery] бренд «{row.name}» ({row.class_id}) повреждён, пропущен: {error}")
    return found


def register(
    name: str,
    images: list[Image.Image],
    synthetic_variants: int,
    seed: int,
    pipeline: LogoPipeline,
    *,
    class_id: str | None = None,
    persist: bool = True,
    raw_exemplars: list[tuple[bytes, str | None]] | None = None,
    description: str = "",
) -> LogoClassCreated:
    """Регистрирует бренд в конвейере и в сервисном хранилище (store.py).

    persist=True (обычная загрузка через API) сохраняет исходные эталоны и
    описание в базу — нужен raw_exemplars. persist=False (восстановление при
    старте) только регистрирует в памяти — запись в базе уже есть, это её
    источник.
    """
    description = description.strip()
    variants = onboarding.generate_per_exemplar(images, synthetic_variants, random.Random(seed))
    flat = [flatten_on_neutral(image) for image in images]
    # Деградированные записи — не опция, в отличие от обычной синтетики: их
    # число измерено (onboarding.DEGRADED_PER_CLASS) и подключается всегда.
    degraded = onboarding.generate_degraded(images, random.Random(seed))

    pipeline.register_class(name, flat, variants.images, degraded)
    logo_class = LogoClass(
        class_id=class_id or str(uuid.uuid4()),
        name=name,
        exemplar_count=len(flat),
        synthetic_count=len(variants.images),
        degraded_count=len(degraded),
        description=description,
    )
    store.classes[logo_class.class_id] = logo_class
    labels = variants.labels or [""] * len(variants.images)
    store.exemplar_previews[logo_class.class_id] = [to_data_uri(image) for image in flat]
    store.synthetic_previews[logo_class.class_id] = [
        {"изображение": to_data_uri(image), "размер": label}
        for image, label in zip(variants.images[:MAX_PREVIEWS], labels[:MAX_PREVIEWS], strict=True)
    ]
    store.generation_notes[logo_class.class_id] = {"способ": variants.method, "пояснение": variants.note}
    store.exemplar_originals[logo_class.class_id] = images
    store.registration_seed[logo_class.class_id] = seed
    store.registration_synthetic[logo_class.class_id] = synthetic_variants
    store.class_descriptions[logo_class.class_id] = description

    if persist:
        if raw_exemplars is None:
            raise ValueError("persist=True требует raw_exemplars")
        save(logo_class.class_id, name, raw_exemplars, synthetic_variants, seed, description)

    return LogoClassCreated(
        **logo_class.model_dump(),
        способ_генерации=variants.method,
        пояснение=variants.note,
        превью=store.synthetic_previews[logo_class.class_id],
    )


def reload_into(pipeline: LogoPipeline) -> int:
    """Восстанавливает все сохранённые бренды в только что созданный конвейер.

    Вызывается один раз, из get_pipeline() при первом обращении (см.
    pipeline.py) — отложенным импортом, не при загрузке модуля: иначе
    pipeline.py и этот модуль импортировали бы друг друга по кругу.
    Сбой одного бренда не должен останавливать запуск сервиса целиком —
    отмечается в журнале и пропускается.
    """
    restored = 0
    for class_id, name, images, synthetic_variants, seed, description in _iter_persisted():
        try:
            register(
                name,
                images,
                synthetic_variants,
                seed,
                pipeline,
                class_id=class_id,
                persist=False,
                description=description,
            )
            restored += 1
        except Exception as error:
            print(f"[gallery] не удалось восстановить бренд «{name}» ({class_id}): {error}")
    return restored
