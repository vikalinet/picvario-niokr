"""Вспомогательные данные для интерфейса распознавания (frontend/src/app/detect).

Страницы интерфейса отданы Next.js (frontend/, см. main.py) — этот модуль
отдаёт только данные: измеренные показатели, пресеты порогов, детекторы,
тестовые кадры. До переноса на Next.js (до 22.10) здесь же отдавались и сами
HTML-страницы; теперь их нет, остались только /api/*.

Методы с префиксом /api/demo обслуживают только показ (подставить готовые
эталоны, перечислить тестовые кадры) и не входят в контракт интеграции
с Picvario.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from logo_service.pipeline import (
    DETECTOR_INFO,
    ENCODER_INFO,
    LogoPipeline,
    detector_available,
    encoder_calibrated,
    get_pipeline,
    negatives_dir,
    resolve_preset,
)

ROOT = Path(__file__).resolve().parents[3]
SAMPLES_DIR = ROOT / "data" / "synthetic" / "images"
RESULTS_DIR = ROOT / "data" / "results"

# Показываются измерения на РЕАЛЬНЫХ фотографиях, а не на синтетической выборке.
# Синтетика заметно легче: на ней mAP@0.5 доходит до 0,533, тогда как на 1200
# реальных кадрах — 0,275. Показ синтетических чисел рядом с целевым значением
# ТЗ 0,78 создавал бы ложное впечатление близости к цели.
CONFIGURATIONS = [
    ("real_1ex", "1 эталон"),
    ("real_3ex_base", "3 эталона"),
    ("real_logoness_off", "3 эталона + отрыв"),
    ("real_logoness_on", "3 эталона + отрыв + логотипность"),
]

router = APIRouter(tags=["web"])


@router.get("/api/metrics", include_in_schema=False)
async def metrics() -> dict:
    """Показатели последних прогонов испытаний — читаются из сохранённых сводок."""
    configurations = []
    for tag, title in CONFIGURATIONS:
        path = RESULTS_DIR / f"summary_{tag}.json"
        if not path.exists():
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        # Значения берутся безопасно: сводки накапливались по мере развития
        # проекта, и у ранних прогонов часть полей отсутствует. Отсутствие поля
        # не должно ронять всю панель — недостающее показывается прочерком.
        configurations.append(
            {
                "tag": tag,
                "title": title,
                "proposal_recall": summary.get("proposal_recall@0.5"),
                "classification_accuracy": summary.get("classification_accuracy_on_hits"),
                "mAP": summary.get("mAP@0.5"),
                "recall": summary.get("recall"),
                "precision": summary.get("precision"),
                "sec_per_image": summary.get("sec_per_image"),
                "images": summary.get("images"),
                "classes": summary.get("classes"),
                "objects": summary.get("objects_total"),
            }
        )
    return {"configurations": configurations}


@router.get("/api/demo/samples", include_in_schema=False)
async def list_samples(limit: int = 24) -> dict:
    if not SAMPLES_DIR.exists():
        return {"samples": []}
    names = sorted(path.name for path in SAMPLES_DIR.glob("*.jpg"))
    return {"samples": names[:limit]}


@router.get("/api/demo/samples/{name}", include_in_schema=False)
async def get_sample(name: str) -> FileResponse:
    path = (SAMPLES_DIR / name).resolve()
    # Не выпускаем запрос за пределы каталога выборки.
    if not path.is_file() or SAMPLES_DIR.resolve() not in path.parents:
        raise HTTPException(status_code=404, detail="Кадр не найден")
    return FileResponse(path)


@router.get("/api/presets", include_in_schema=False)
async def list_presets(pipeline: LogoPipeline = Depends(get_pipeline)) -> dict:
    """Пресеты порогов — поставляемый артефакт конфигурации (требование ТЗ, стр. 16-17).

    Отдаются вместе с измеренными характеристиками, чтобы оператор выбирал
    рабочую точку по числам, а не наугад.
    """
    # Пороги разрешаются под текущий кодировщик: оператору надо видеть те
    # значения, по которым работает сервис, а не весь набор вариантов.
    # Не у каждого кодировщика откалиброваны ВСЕ режимы (например, у clip нет
    # исследовательских) — такой режим просто не показываем, а не роняем
    # список целиком. Каждый режим дополнительно рассчитан на свою группу
    # детекторов (поле "детекторы" в presets.json: owlvit/owlv2 отдельно от
    # дообученного/объединения) — на чужой группе его числа ничего не
    # измеряют, и показывать его там было бы обманом.
    presets = {}
    for key, value in pipeline.config.get("presets", {}).items():
        required_detectors = value.get("detectors")
        if required_detectors and pipeline.detector_name not in required_detectors:
            continue
        try:
            presets[key] = resolve_preset(value, pipeline.encoder_key)
        except KeyError:
            continue
    # Сколько негативов реально лежит на диске. Пресет объявляет желаемое число,
    # но каталог воспроизводится скриптом и в репозиторий не входит, поэтому на
    # чужой установке его может не быть. Без этой проверки интерфейс обещал бы
    # работающий механизм там, где он выключен.
    source = negatives_dir(pipeline.encoder_name)
    available = len(list(source.glob("*.jpg"))) if source.exists() else 0
    return {
        "current": pipeline.preset_name,
        # Состав конвейера показывается рядом с режимами: пороги измерены именно
        # для этой пары, и без неё числа ниже не имеют смысла.
        "детектор": pipeline.detector_name,
        "кодировщик": pipeline.encoder_name,
        "негативов_доступно": available,
        "presets": [
            {
                "id": key,
                "название": value.get("название", key),
                "применение": value.get("применение", ""),
                "отрыв": value.get("margin_threshold"),
                # Негативы включены не во всех режимах: измерено, что при
                # строгом отрыве они ухудшают mAP. Оператор должен видеть,
                # работает ли механизм на выбранной рабочей точке.
                "негативов": value.get("background_prototypes", 0),
                "измерено": value.get("измерено_сквозным_прогоном", {}),
            }
            for key, value in presets.items()
        ],
    }


@router.get("/api/detectors", include_in_schema=False)
async def list_detectors(pipeline: LogoPipeline = Depends(get_pipeline)) -> dict:
    """Детекторы первой ступени для показа: какой сейчас и какие доступны."""
    return {
        "current": pipeline.detector_name,
        "detectors": [
            {"id": key, **info, "доступен": detector_available(key)} for key, info in DETECTOR_INFO.items()
        ],
    }


@router.post("/api/detectors/{name}", include_in_schema=False)
def set_detector(name: str, pipeline: LogoPipeline = Depends(get_pipeline)) -> dict:
    # Обычная, не async: первая загрузка модели занимает секунды, и FastAPI
    # выполнит её в пуле потоков, не останавливая остальные запросы.
    if name in DETECTOR_INFO and not detector_available(name):
        raise HTTPException(
            status_code=409, detail="Веса дообученного детектора не найдены (LOGO_STAGE1_WEIGHTS)"
        )
    try:
        pipeline.set_detector(name)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return {"current": pipeline.detector_name}


@router.get("/api/encoders", include_in_schema=False)
async def list_encoders(pipeline: LogoPipeline = Depends(get_pipeline)) -> dict:
    """Кодировщики второй ступени для показа: какой сейчас и какие доступны."""
    return {
        "current": pipeline.encoder_name,
        "encoders": [
            {"id": key, **info, "откалиброван": encoder_calibrated(key)} for key, info in ENCODER_INFO.items()
        ],
    }


@router.post("/api/encoders/{name}", include_in_schema=False)
def set_encoder(name: str, pipeline: LogoPipeline = Depends(get_pipeline)) -> dict:
    # Обычная, не async: перерегистрация брендов (gallery_persistence.reload_into)
    # небыстрая, FastAPI выполнит её в пуле потоков, не останавливая остальные запросы.
    if name in ENCODER_INFO and not encoder_calibrated(name):
        raise HTTPException(
            status_code=409,
            detail=f"Пороги для кодировщика «{name}» откалиброваны не для всех режимов — "
            "часть режимов станет недоступна.",
        )
    try:
        pipeline.set_encoder(name)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return {"current": pipeline.encoder_name}


@router.post("/api/presets/{name}", include_in_schema=False)
async def set_preset(name: str, pipeline: LogoPipeline = Depends(get_pipeline)) -> dict:
    # Каждый режим рассчитан на свою группу детекторов (поле "детекторы" в
    # presets.json) — на чужой группе его числа ничего не измеряют.
    required_detectors = pipeline.config.get("presets", {}).get(name, {}).get("detectors")
    if required_detectors and pipeline.detector_name not in required_detectors:
        raise HTTPException(
            status_code=409,
            detail=f"Режим «{name}» рассчитан на детектор из: {', '.join(required_detectors)}; "
            f"сейчас выбран «{pipeline.detector_name}».",
        )
    try:
        preset = pipeline.set_preset(name)
    except KeyError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return {"current": pipeline.preset_name, "применённые_пороги": preset}
