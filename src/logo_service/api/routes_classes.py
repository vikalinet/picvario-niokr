"""POST /classes — регистрация логотипа по 1-5 эталонам (ТЗ, стр. 14, 16).

Регистрация не переобучает модели: эталоны кодируются в эмбеддинги и кладутся в
галерею. Это и обеспечивает требование ТЗ по скорости онбординга класса.

При регистрации выполняется автогенерация синтетических вариантов эталона —
отдельное требование ТЗ (стр. 14). Число вариантов задаётся параметром
запроса: бюджет времени велик (норматив — 5 минут на класс, фактическая
регистрация занимает доли секунды), поэтому ограничением служит не время, а
полезность дополнительных вариантов.

Сама регистрация (эмбеддинги, превью, сохранение на диск для восстановления
после перезапуска) — в gallery_persistence.py, общей точке входа с
восстановлением при старте.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

from fastapi import APIRouter, Depends, Form, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

from logo_service import gallery_persistence
from logo_service.pipeline import LogoPipeline, get_pipeline
from logo_service.schemas import LogoClass, LogoClassCreated
from logo_service.store import store
from logo_service.synth import quality_check

ROOT = Path(__file__).resolve().parents[3]

router = APIRouter(prefix="/classes", tags=["classes"])

MIN_EXEMPLARS = 1
MAX_EXEMPLARS = 5
MAX_SYNTHETIC = 64


@router.post("", response_model=LogoClassCreated, status_code=201)
async def register_class(
    name: str,
    exemplars: list[UploadFile],
    synthetic_variants: int = Query(
        8,
        ge=0,
        le=MAX_SYNTHETIC,
        description="Сколько синтетических вариантов сгенерировать на эталон; 0 — не генерировать",
    ),
    seed: int = Query(7, description="Начальное значение генератора — для воспроизводимости"),
    description: str = Form(
        "",
        description=(
            "Необязательное описание логотипа по-английски: форма, цвет, видимые надписи. "
            "Используется только исследовательским текстовым правилом, не обычной проверкой."
        ),
    ),
    pipeline: LogoPipeline = Depends(get_pipeline),
) -> LogoClass:
    if not (MIN_EXEMPLARS <= len(exemplars) <= MAX_EXEMPLARS):
        raise HTTPException(
            status_code=422,
            detail=(
                f"Ожидается {MIN_EXEMPLARS}-{MAX_EXEMPLARS} эталонных изображений, получено {len(exemplars)}"
            ),
        )
    if any(c.name == name for c in store.classes.values()):
        raise HTTPException(status_code=409, detail=f"Класс '{name}' уже зарегистрирован")

    images: list[Image.Image] = []
    raw_exemplars: list[tuple[bytes, str | None]] = []
    for upload in exemplars:
        data = await upload.read()
        try:
            # Прозрачность сохраняется: по ней генератор решает, можно ли
            # компоновать логотип на настоящую фотографию. Приведение к RGB
            # здесь обесценило бы синтетику — композиция стала бы невозможна.
            image = Image.open(io.BytesIO(data))
        except UnidentifiedImageError as error:
            raise HTTPException(
                status_code=422, detail=f"Файл '{upload.filename}' не является изображением"
            ) from error
        images.append(image)
        # Байты как загружены — для восстановления после перезапуска
        # (gallery_persistence.py); формат — тем же открытием, не повторным.
        raw_exemplars.append((data, image.format))

    return gallery_persistence.register(
        name,
        images,
        synthetic_variants,
        seed,
        pipeline,
        raw_exemplars=raw_exemplars,
        description=description,
    )


@router.get("", response_model=list[LogoClass])
async def list_classes(_pipeline: LogoPipeline = Depends(get_pipeline)) -> list[LogoClass]:
    # Зависимость не используется напрямую — само обращение к ней восстанавливает
    # сохранённые бренды при самом первом запросе после старта (см. get_pipeline
    # в pipeline.py). Без неё здесь после перезапуска список был бы пуст, пока
    # какой-нибудь другой маршрут не тронет конвейер первым.
    return list(store.classes.values())


@router.get("/{class_id}/preview", include_in_schema=False)
async def class_preview(class_id: str, _pipeline: LogoPipeline = Depends(get_pipeline)) -> dict:
    """Эталоны и сгенерированные варианты бренда — для показа в интерфейсе."""
    logo_class = store.classes.get(class_id)
    if logo_class is None:
        raise HTTPException(status_code=404, detail="Класс не найден")

    notes = store.generation_notes.get(class_id, {})
    return {
        "name": logo_class.name,
        "exemplar_count": logo_class.exemplar_count,
        "synthetic_count": logo_class.synthetic_count,
        "degraded_count": logo_class.degraded_count,
        "description": logo_class.description,
        "эталоны": store.exemplar_previews.get(class_id, []),
        "варианты": store.synthetic_previews.get(class_id, []),
        "способ_генерации": notes.get("способ", ""),
        "пояснение": notes.get("пояснение", ""),
    }


@router.get("/{class_id}/quality", include_in_schema=False)
async def class_quality(class_id: str, pipeline: LogoPipeline = Depends(get_pipeline)) -> dict:
    """Насколько уверенно распознаётся бренд и что можно поправить.

    Вызов отдельный, а не часть регистрации: девять прогонов конвейера заняли
    бы около двух секунд, а оперативность ввода — измеренная характеристика,
    заявленная в отчёте. При пакетной загрузке пятнадцати логотипов, которую
    предусматривает техническое задание, встроенная диагностика превратила бы
    секунды в полминуты без всякой к тому нужды.
    """
    logo_class = store.classes.get(class_id)
    if logo_class is None:
        raise HTTPException(status_code=404, detail="Класс не найден")

    exemplars = store.exemplar_originals.get(class_id)
    if not exemplars:
        raise HTTPException(
            status_code=409,
            detail="Исходные эталоны недоступны: класс зарегистрирован до перезапуска сервиса",
        )

    report = quality_check.check(
        logo_class.name,
        exemplars,
        pipeline,
        seed=store.registration_seed.get(class_id, 7),
        known_confusions=confused_before(logo_class.name),
    )
    return {"name": logo_class.name, **report.to_dict()}


def confused_before(name: str) -> list[str]:
    """Бренды, с которыми этот уже путали при проверке разметки.

    Второй сигнал в дополнение к сходству эталонов, и он надёжнее: сходство
    предсказывает путаницу, а журнал её подтверждает — расхождение отмечено
    человеком на настоящем кадре.
    """
    path = ROOT / "data" / "photos_ru" / "corrections.json"
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []

    others: list[str] = []
    for record in payload.get("records", []):
        for item in record.get("discrepancies", []):
            if item.get("kind") != "mislabelled":
                continue
            expected, predicted = item.get("class_name"), item.get("predicted")
            if expected == name and predicted and predicted not in others:
                others.append(predicted)
            elif predicted == name and expected and expected not in others:
                others.append(expected)
    return others[:3]


@router.get("/{class_id}", response_model=LogoClass)
async def get_class(class_id: str, _pipeline: LogoPipeline = Depends(get_pipeline)) -> LogoClass:
    logo_class = store.classes.get(class_id)
    if logo_class is None:
        raise HTTPException(status_code=404, detail="Класс не найден")
    return logo_class


@router.delete("", response_model=None)
async def clear_classes(pipeline: LogoPipeline = Depends(get_pipeline)) -> dict:
    """Убирает из галереи все бренды разом.

    Нужно, чтобы показать ввод нового бренда с чистого листа: повторная
    регистрация уже известного имени отклоняется с кодом 409.
    """
    names = [c.name for c in store.classes.values()]
    for name in names:
        pipeline.gallery.remove(name)
    store.classes.clear()
    store.synthetic_previews.clear()
    store.exemplar_previews.clear()
    store.generation_notes.clear()
    store.exemplar_originals.clear()
    store.registration_seed.clear()
    store.registration_synthetic.clear()
    store.class_descriptions.clear()
    pipeline.invalidate_comparison_caches()
    gallery_persistence.clear_all()
    return {"removed": len(names), "names": names}


@router.delete("/{class_id}", status_code=204, response_model=None)
async def delete_class(class_id: str, pipeline: LogoPipeline = Depends(get_pipeline)) -> None:
    logo_class = store.classes.get(class_id)
    if logo_class is None:
        raise HTTPException(status_code=404, detail="Класс не найден")
    # Убирать нужно и из галереи: иначе эмбеддинги остаются и бренд
    # продолжает находиться, хотя в перечне классов его уже нет.
    pipeline.gallery.remove(logo_class.name)
    del store.classes[class_id]
    store.synthetic_previews.pop(class_id, None)
    store.exemplar_previews.pop(class_id, None)
    store.generation_notes.pop(class_id, None)
    store.exemplar_originals.pop(class_id, None)
    store.registration_seed.pop(class_id, None)
    store.registration_synthetic.pop(class_id, None)
    store.class_descriptions.pop(class_id, None)
    pipeline.invalidate_comparison_caches()
    gallery_persistence.delete(class_id)
