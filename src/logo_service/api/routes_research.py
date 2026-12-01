"""POST /detect/compare — один кадр через несколько конфигураций распознавания.

Нужен для показа «было и стало»: поставляемая версия, лучшая исследовательская
и та же лучшая без синтетических вариантов эталона. Обычное распознавание и
его история не меняются; сравнение — отдельный экран и отдельный ответ.

Маршрут намеренно не трогает выбранные в сервисе детектор, режим и кодировщик:
все варианты считаются кэшированными детекторами и отдельными галереями под
общей блокировкой конвейера.
"""

from __future__ import annotations

import io
import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from logo_service.brands import BrandDictionary
from logo_service.pipeline import (
    DETECTOR_INFO,
    TEXT_MODE,
    TEXT_WEIGHT,
    LogoPipeline,
    VariantResult,
    VariantSpec,
    comparison_encoder_name,
    get_pipeline,
)
from logo_service.presets import resolve_preset
from logo_service.schemas import (
    CompareEncoderOption,
    CompareOptions,
    CompareResult,
    CompareVariant,
    GalleryComposition,
)
from logo_service.store import store
from logo_service.video.processing import to_detection

router = APIRouter(tags=["detect"])

BestModel = Literal["finetuned", "ensemble"]

# Что подписываем у карточки варианта. Тексты — часть честного показа: рядом с
# «без синтетики» должно быть видно, что пороги под этот состав не
# перекалиброваны, иначе разницу примут за измеренный оптимум.
GALLERY_TITLES = {
    "full": "Полная галерея: эталоны, синтетика, деградированные записи",
    "exemplars": "Только исходные эталоны — без синтетики и без деградированных записей",
    "exemplars_degraded": "Исходные эталоны и деградированные записи — без синтетических вариантов",
}


def compare_specs(no_synth_model: BestModel) -> list[VariantSpec]:
    """Шесть карточек: поставка, оба «лучших», текст и два состава без синтетики.

    «Лучших» в проекте две: дообученный детектор (полнота первой ступени выше)
    и объединение OWL-ViT + дообученного (выше AP50 на незнакомых брендах, но
    дороже). Показываем обе, чтобы не выбирать за оператора. Без синтетики —
    тоже оба состава: строго только эталоны и эталоны с деградированными
    записями; второй показывает, не объясняется ли разница одной деградацией.
    Текстовая карточка использует зафиксированное правило «название +
    описание, вес 3».
    """
    return [
        VariantSpec(
            id="delivered",
            title="Как в поставке",
            subtitle="OWL-ViT + SigLIP, полная галерея",
            detector="owlvit",
            preset="balanced",
            gallery="full",
        ),
        VariantSpec(
            id="best_finetuned",
            title="Лучшая: дообученный детектор",
            subtitle=GALLERY_TITLES["full"],
            detector="finetuned",
            preset="research_balanced",
            gallery="full",
        ),
        VariantSpec(
            id="best_text",
            title="Лучшая + описание логотипа",
            subtitle="Название + описание, вес 3; полная галерея",
            detector="finetuned",
            preset="research_balanced",
            gallery="full",
            text=True,
        ),
        VariantSpec(
            id="best_ensemble",
            title="Лучшая: объединение OWL-ViT + дообученный",
            subtitle=GALLERY_TITLES["full"],
            detector="ensemble",
            preset="research_balanced",
            gallery="full",
        ),
        VariantSpec(
            id="no_synth",
            title=f"Без синтетики: только эталоны · {DETECTOR_INFO[no_synth_model]['название']}",
            subtitle=GALLERY_TITLES["exemplars"],
            detector=no_synth_model,
            preset="research_balanced",
            gallery="exemplars",
        ),
        VariantSpec(
            id="no_synth_degraded",
            title=f"Без синтетики: эталоны + деградированные · {DETECTOR_INFO[no_synth_model]['название']}",
            subtitle=GALLERY_TITLES["exemplars_degraded"],
            detector=no_synth_model,
            preset="research_balanced",
            gallery="exemplars_degraded",
        ),
    ]


def variant_notes(pipeline: LogoPipeline, spec: VariantSpec, result: VariantResult) -> list[str]:
    notes: list[str] = []
    if spec.gallery != "full":
        notes.append(
            "Пороги этого режима измерены на полной галерее. На выбранном составе они не "
            "перекалиброваны, поэтому карточка показывает разницу, а не оптимальную настройку."
        )
    if result.available:
        preset = resolve_preset(pipeline.config["presets"][spec.preset], pipeline.encoder_key)
        requested = int(preset.get("background_prototypes", 0))
        if requested > 0 and result.background_applied < requested:
            notes.append(
                f"Фоновых прототипов подключено {result.background_applied} из {requested}: "
                "каталог негативов не найден или в нём меньше файлов, чем просит режим."
            )
    if spec.detector in ("finetuned", "ensemble"):
        notes.append(
            "Исследовательские веса обучены на QMUL-OpenLogo (лицензия только для "
            "некоммерческого исследования) — в поставку не входят."
        )
    if spec.preset.startswith("research_") and (result.encoder or pipeline.encoder_name) == "siglip":
        notes.append(
            "Режим измерен с дообученным SigLIP (LOGO_ENCODER), а сейчас выбран базовый "
            "SigLIP: пороги под него не перекалиброваны, числа будут отличаться."
        )
    if spec.text:
        notes.append(
            "Текст: название + описание, вес 3. Измерено: описание помогает прежде всего "
            "знакам без слов; AP50 почти не растёт, ложные срабатывания могут вырасти. "
            "Описания должны быть на английском — на русском правило не измерялось."
        )
        if result.text_prototypes:
            notes.append(f"Описание применено к брендам: {result.text_prototypes}.")
    return notes


def compare_variant(
    pipeline: LogoPipeline,
    spec: VariantSpec,
    result: VariantResult,
    dictionary: BrandDictionary,
) -> CompareVariant:
    preset_title = pipeline.config["presets"][spec.preset].get("название", spec.preset)
    return CompareVariant(
        id=spec.id,
        title=spec.title,
        subtitle=spec.subtitle,
        detector=spec.detector,
        detector_title=str(DETECTOR_INFO[spec.detector]["название"]),
        encoder=result.encoder or pipeline.encoder_name,
        preset=spec.preset,
        preset_title=preset_title,
        gallery_mode=spec.gallery,
        gallery=GalleryComposition(
            exemplars=result.exemplars,
            synthetic=result.synthetic,
            degraded=result.degraded,
        ),
        background_applied=result.background_applied,
        detections=[to_detection(found, dictionary) for found in result.detections],
        seconds=round(result.seconds, 3),
        available=result.available,
        unavailable_reason=result.unavailable_reason,
        text_prototypes=result.text_prototypes,
        notes=variant_notes(pipeline, spec, result),
    )


@router.get("/api/compare/options", response_model=CompareOptions, include_in_schema=False)
def compare_options() -> CompareOptions:
    """Что доступно исследовательскому сравнению: кодировщики и описания."""
    try:
        comparison_encoder_name("finetuned")
        finetuned_available = True
        finetuned_reason = ""
    except FileNotFoundError as error:
        finetuned_available = False
        finetuned_reason = str(error)
    descriptions = sum(1 for description in store.class_descriptions.values() if description.strip())
    return CompareOptions(
        encoders=[
            CompareEncoderOption(
                id="base",
                title="Базовый SigLIP (как в поставке)",
                available=True,
            ),
            CompareEncoderOption(
                id="finetuned",
                title="Дообученный SigLIP (исследование)",
                available=finetuned_available,
                reason=finetuned_reason,
            ),
        ],
        descriptions=descriptions,
        text_weight=TEXT_WEIGHT,
        text_mode=TEXT_MODE,
    )


@router.post("/detect/compare", response_model=CompareResult, include_in_schema=False)
def compare(
    media: UploadFile,
    no_synth_model: BestModel = "finetuned",
    encoder: Literal["base", "finetuned"] = "base",
    pipeline: LogoPipeline = Depends(get_pipeline),
) -> CompareResult:
    """Сравнение на одном кадре. Тяжёлый синхронный маршрут — FastAPI выполняет
    его в пуле потоков, не останавливая остальные запросы."""
    try:
        image = Image.open(io.BytesIO(media.file.read())).convert("RGB")
    except UnidentifiedImageError as error:
        raise HTTPException(status_code=422, detail="Файл не является изображением") from error

    if pipeline.encoder_key != "siglip":
        raise HTTPException(
            status_code=409,
            detail=(
                "Сравнение доступно с кодировщиком SigLIP: исследовательские режимы "
                f"откалиброваны для него, сейчас выбран «{pipeline.encoder_name}»."
            ),
        )

    specs = compare_specs(no_synth_model)
    results = pipeline.detect_variants(image, specs, encoder_kind=encoder)
    dictionary = BrandDictionary.load()
    return CompareResult(
        media_id=str(uuid.uuid4()),
        width=image.width,
        height=image.height,
        variants=[
            compare_variant(pipeline, spec, result, dictionary)
            for spec, result in zip(specs, results, strict=True)
        ],
    )
