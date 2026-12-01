"""Pydantic-модели контракта API — форматы соответствуют ТЗ (COCO-style JSON, стр. 16-17)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field


class LogoClass(BaseModel):
    class_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    exemplar_count: int
    synthetic_count: int = 0  # сгенерировано вариантов эталона при регистрации
    degraded_count: int = 0  # из них — заведомо ухудшенных, для мелких областей (см. synth/onboarding.py)
    description: str = ""  # описание логотипа для текстового правила; пусто — не применяется
    forbidden_combinations: list[str] = Field(default_factory=list)


class LogoClassCreated(LogoClass):
    """Ответ на регистрацию: класс и сведения об автогенерации вариантов.

    Способ генерации и превью возвращаются только здесь, при создании: они
    описывают разовое событие ввода бренда, а не состояние класса.
    """

    способ_генерации: str = ""
    пояснение: str = ""
    # Каждый элемент: изображение как data URI и ступень размера.
    превью: list[dict[str, str]] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class BBox(BaseModel):
    """COCO-style: x/y — верхний левый угол, ширина/высота в пикселях."""

    x: float
    y: float
    width: float
    height: float


class Detection(BaseModel):
    class_id: str
    class_name: str
    bbox: BBox
    confidence: float
    timecode_ms: int | None = None  # заполняется для видео
    # Бренд, к которому отнесён класс по словарю. Класс остаётся в ответе:
    # он говорит, какой именно знак найден — символьный или словесный, — а это
    # сведение из отчёта иначе теряется.
    brand_id: str = ""
    brand_name: str = ""


class DetectionResult(BaseModel):
    media_id: str
    detections: list[Detection]


class GalleryComposition(BaseModel):
    """Сколько записей каждого рода участвовало в сопоставлении."""

    exemplars: int = 0
    synthetic: int = 0
    degraded: int = 0


class CompareVariant(BaseModel):
    """Один прогон кадра в исследовательском сравнении."""

    id: str
    title: str
    subtitle: str = ""
    detector: str
    detector_title: str
    encoder: str
    preset: str
    preset_title: str
    gallery_mode: str
    gallery: GalleryComposition = Field(default_factory=GalleryComposition)
    background_applied: int = 0
    detections: list[Detection] = Field(default_factory=list)
    seconds: float = 0.0
    available: bool = True
    unavailable_reason: str = ""
    # Сколько брендов получили текстовый прототип (описание логотипа).
    text_prototypes: int = 0
    # Оговорки, без которых результат можно понять неправильно: нет
    # негативов, пороги не перекалиброваны под этот состав галереи.
    notes: list[str] = Field(default_factory=list)


class CompareResult(BaseModel):
    media_id: str
    width: int
    height: int
    variants: list[CompareVariant] = Field(default_factory=list)


class CompareEncoderOption(BaseModel):
    id: str
    title: str
    available: bool
    reason: str = ""


class CompareOptions(BaseModel):
    encoders: list[CompareEncoderOption] = Field(default_factory=list)
    descriptions: int = 0
    text_weight: float = 0.0
    text_mode: str = ""


class JobStatusEnum(StrEnum):
    queued = "queued"
    processing = "processing"
    done = "done"
    failed = "failed"


class FrameProgress(BaseModel):
    """Один обработанный кадр хода разбора видео — превью и находки на нём.

    width/height — размер ИСХОДНОГО кадра, а не превью: рамки в detections
    посчитаны конвейером в этих координатах. Картинка в image — уменьшенная
    миниатюра (см. video/processing.py PROGRESS_PREVIEW_SIDE), и без исходного
    размера масштаб рамок при показе взялся бы от размера миниатюры, а не
    кадра, — рамки разошлись бы с тем, что на картинке.
    """

    timestamp_ms: int
    width: int
    height: int
    image: str  # data URI, миниатюра
    detections: list[Detection] = Field(default_factory=list)


class JobStatus(BaseModel):
    job_id: str
    status: JobStatusEnum
    media_id: str
    error: str | None = None
    # Построчный ход разбора — что нашлось на каждом обработанном кадре, по
    # мере поступления. Строки только добавляются и не переписываются: при
    # опросе оператор должен увидеть весь процесс с начала, а не только
    # последнее состояние, и обрыв соединения посреди работы не должен
    # выглядеть так, будто ничего не происходило.
    log: list[str] = Field(default_factory=list)
    # Кадры с превью — тем же путём показываются рамки, что и на /detect/image.
    # Список тоже только растёт; фронтенд сам решает, показывать все или
    # только последний.
    frames: list[FrameProgress] = Field(default_factory=list)


class BrandExposure(BaseModel):
    class_id: str
    class_name: str
    # Бренд, в который сведены варианты исполнения. Поле добавлено вместе со
    # словарём брендов: без сведения экспозиция бренда, представленного
    # несколькими классами, делилась между ними.
    brand_id: str = ""
    brand_name: str = ""
    # Классы, из которых сложился бренд: пользователю полезно видеть, что
    # Heineken набран и символьным знаком, и словесным.
    source_classes: list[str] = Field(default_factory=list)
    duration_ms: int
    avg_frame_area_share: float  # доля площади кадра, средняя по всем детекциям класса
    # Поля ниже добавлены к первоначальному контракту; прежние сохранены, чтобы
    # уже начатая интеграция на стороне Picvario не сломалась.
    max_frame_area_share: float = 0.0
    appearances: int = 0  # число непрерывных отрезков присутствия
    first_seen_ms: int = 0
    last_seen_ms: int = 0
    frames_present: int = 0
    best_confidence: float = 0.0


class BrandExposureReport(BaseModel):
    job_id: str
    media_id: str
    exposures: list[BrandExposure]
    # Условия измерения. Без них длительность нельзя истолковать: она измеряется
    # с точностью до шага прореживания, и принять её за точную было бы ошибкой.
    video_duration_ms: int = 0
    source_fps: float = 0.0
    sampled_fps: float = 0.0
    frames_processed: int = 0
    duration_granularity_ms: int = 0
    seconds_spent: float = 0.0
    # Пары брендов, объявленные в словаре несочетаемыми и встреченные в записи
    # вместе. Толкование требования ТЗ о «запретных сочетаниях» направлено
    # заказчику на согласование.
    forbidden_pairs: list[list[str]] = Field(default_factory=list)


class Brand(BaseModel):
    """Запись словаря брендов (заявка, стр. 14 и 16)."""

    id: str
    name: str
    classes: list[str] = Field(default_factory=list)
    synonyms: list[str] = Field(default_factory=list)
    forbidden_with: list[str] = Field(default_factory=list)


class BrandDictionaryView(BaseModel):
    brands: list[Brand]
    total_brands: int
    total_classes: int
    brands_with_variants: int
