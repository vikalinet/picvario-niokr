"""Проверка распознаваемости бренда при регистрации.

Оператор загружает эталоны и до сих пор узнавал о том, что бренд плохо
распознаётся, лишь когда не находил его на кадрах, — и не понимал, что с этим
делать. Между тем всё нужное уже есть: генератор собирает варианты эталона с
разметкой по построению, значит распознаваемость можно **измерить** прямо при
регистрации, а не обещать.

**Проверочные варианты обязаны отличаться от попавших в галерею.** Иначе
проверка спрашивает у галереи о том, что в неё и положено, и отвечает
неизменным «распознаётся уверенно». Разные варианты обеспечиваются другим
начальным значением генератора; фоны берутся из того же набора, но сочетание
фона, материала и размера иное. Это та же ошибка, на которой мы однажды уже
завысили оценку трудных негативов, подобрав их число по той же половине
выборки, на которой мерили.

**Чего проверка не даёт.** Логотип на проверочных кадрах накладывается, а не
снимается. Это верхняя оценка: на полевых съёмках результат будет скромнее.
Говорить о ней следует как о сравнительной — «этот бренд распознаётся хуже
прочих зарегистрированных», — а не как об обещании.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from PIL import Image

from logo_service.synth.generator import compose
from logo_service.synth.onboarding import SCALE_STEPS, has_transparency, load_backgrounds

# Начальное значение генератора проверочных кадров. Отличается от значения,
# с которым собирались варианты для галереи, — в этом весь смысл проверки.
CHECK_SEED_OFFSET = 10_007

# Сколько проверочных кадров на ступень размера. Три ступени по три кадра дают
# девять прогонов конвейера, то есть около двух секунд на процессоре при
# нормативе в пять минут. Больше кадров дало бы более устойчивую оценку, но
# различать «три из трёх» и «девять из девяти» оператору незачем.
FRAMES_PER_STEP = 3

# Отрыв, ниже которого бренды считаются путающимися между собой. Значение
# измерено: у верных детекций отрыв 0,103, у ложных 0,026.
CONFUSION_MARGIN = 0.05


@dataclass
class SizeResult:
    label: str
    frames: int
    found: int

    @property
    def share(self) -> float:
        return self.found / self.frames if self.frames else 0.0


@dataclass
class Warning:
    code: str
    title: str
    explanation: str
    action: str


@dataclass
class QualityReport:
    verdict: str = ""
    summary: str = ""
    found: int = 0
    frames: int = 0
    by_size: list[SizeResult] = field(default_factory=list)
    warnings: list[Warning] = field(default_factory=list)
    caveat: str = ""
    skipped: str = ""

    def to_dict(self) -> dict:
        return {
            "оценка": self.verdict,
            "сводка": self.summary,
            "найден_на": self.found,
            "кадров": self.frames,
            "по_размеру": [
                {"размер": item.label, "кадров": item.frames, "найден": item.found} for item in self.by_size
            ],
            "предупреждения": [
                {"код": w.code, "заголовок": w.title, "пояснение": w.explanation, "что_сделать": w.action}
                for w in self.warnings
            ],
            "оговорка": self.caveat,
            "не_выполнена": self.skipped,
        }


# Ступени размера в понятиях кадра, а не пикселей: оператору «меньше сотой доли
# кадра» говорит больше, чем «менее 32 точек по высоте».
SIZE_WORDS = {
    "крупный": "крупно, больше четверти кадра",
    "средний": "средне, около десятой доли",
    "мелкий": "мелко, меньше сотой доли",
}

CAVEAT = (
    "Проверка выполнена на изображениях, собранных из ваших эталонов. На настоящих "
    "съёмках результат будет скромнее: оценка годится для сравнения брендов между "
    "собой, а не как обещание."
)


def _aspect_ratio(image: Image.Image) -> float:
    width, height = image.size
    return max(width, height) / max(1, min(width, height))


def build_frames(
    exemplars: list[Image.Image], seed: int
) -> list[tuple[str, Image.Image, tuple[int, int, int, int]]]:
    """Проверочные кадры: логотип на фоне, с известной по построению разметкой."""
    transparent = [image for image in exemplars if has_transparency(image)]
    backgrounds, _ = load_backgrounds()
    if not transparent or not backgrounds:
        return []

    rng = random.Random(seed + CHECK_SEED_OFFSET)
    frames = []
    for label, scale_range, _ in SCALE_STEPS:
        for _ in range(FRAMES_PER_STEP):
            logo = transparent[rng.randrange(len(transparent))].convert("RGBA")
            background = Image.open(rng.choice(backgrounds))
            sample = compose(background, logo, "", rng, scale_range=scale_range)
            frames.append((label, sample.image, sample.bbox))
    return frames


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if right <= left or bottom <= top:
        return 0.0
    overlap = (right - left) * (bottom - top)
    union = aw * ah + bw * bh - overlap
    return overlap / union if union else 0.0


def _verdict(found: int, frames: int, small: SizeResult | None) -> tuple[str, str]:
    if not frames:
        return "", ""
    share = found / frames
    if share >= 0.8:
        return (
            "уверенно",
            f"**Бренд распознаётся уверенно.** Найден на {found} проверочных изображениях из {frames}.",
        )
    if share >= 0.5 and small is not None and small.share < 0.5:
        return "кроме мелких", (
            f"**Бренд распознаётся, но не на мелких изображениях.** Найден на {found} из "
            f"{frames}: когда логотип занимает меньше сотой доли кадра, он теряется."
        )
    if share >= 0.5:
        return "с оговорками", (
            f"**Бренд распознаётся не всегда.** Найден на {found} проверочных изображениях "
            f"из {frames}. Ниже — что можно поправить."
        )
    return "плохо", (
        f"**Бренд распознаётся плохо.** Найден на {found} проверочных изображениях из "
        f"{frames}. Ниже — что можно поправить."
    )


def collect_warnings(
    exemplars: list[Image.Image],
    by_size: list[SizeResult],
    confusable: list[tuple[str, float]],
    known_confusions: list[str],
) -> list[Warning]:
    """Только те предупреждения, что сработали, и каждое с действием.

    Формулировки без наших терминов: «полнота», «отрыв» и mAP оператору ничего
    не говорят, а подсказать действие обязаны.
    """
    warnings: list[Warning] = []

    small = next((item for item in by_size if item.label == "мелкий"), None)
    if small and small.share < 0.5:
        warnings.append(
            Warning(
                code="small",
                title="Логотип теряется на мелких изображениях.",
                explanation="Это общее свойство: чем меньше знак в кадре, тем труднее его найти.",
                action="Добавьте эталон, снятый с расстояния, — такой, каким логотип обычно "
                "попадает в кадр на ваших съёмках.",
            )
        )

    if any(_aspect_ratio(image) >= 3.0 for image in exemplars):
        warnings.append(
            Warning(
                code="elongated",
                title="Вытянутое начертание.",
                explanation="Узкие и длинные знаки теряются чаще компактных: по высоте они "
                "оказываются мелкими даже когда занимают заметную ширину.",
                action="Дайте несколько эталонов с разных ракурсов; одного для такого начертания мало.",
            )
        )

    for other, _margin in confusable:
        warnings.append(
            Warning(
                code="confusable",
                title=f"Похож на бренд «{other}».",
                explanation="Эти два знака система будет путать между собой.",
                action="Добавьте эталоны, на которых различие видно яснее, — либо выберите "
                "режим «Точность»: он реже показывает лишнее, хотя и находит меньше.",
            )
        )

    for other in known_confusions:
        warnings.append(
            Warning(
                code="confused_before",
                title=f"Оператор уже путал этот бренд с «{other}».",
                explanation="Расхождение отмечено при проверке разметки, а не предсказано "
                "по сходству эталонов.",
                action="Проверьте, не следует ли объединить их в один бренд в словаре, "
                "либо добавьте эталоны, различающие их.",
            )
        )

    return warnings


def check(
    name: str,
    exemplars: list[Image.Image],
    pipeline,
    seed: int = 7,
    known_confusions: list[str] | None = None,
) -> QualityReport:
    """Измеряет распознаваемость только что зарегистрированного бренда."""
    frames = build_frames(exemplars, seed)
    if not frames:
        return QualityReport(
            skipped=(
                "Проверка не выполнена: она собирает кадры наложением логотипа на фон, а для "
                "этого нужен эталон с прозрачным фоном. Загрузите фирменный PNG — тогда, "
                "помимо проверки, заметно вырастет и качество распознавания."
            )
        )

    counters: dict[str, SizeResult] = {
        label: SizeResult(label=SIZE_WORDS.get(label, label), frames=0, found=0)
        for label, _, _ in SCALE_STEPS
    }

    for label, image, bbox in frames:
        counters[label].frames += 1
        detections = pipeline.detect(image)
        hit = any(d.class_name == name and _iou(d.bbox, bbox) >= 0.5 for d in detections)
        if hit:
            counters[label].found += 1

    # Порядок от крупного к мелкому: так таблица читается сверху вниз как
    # ухудшение, а не вперемешку.
    by_size = [counters[label] for label in ("крупный", "средний", "мелкий") if label in counters]
    found = sum(item.found for item in by_size)
    total = sum(item.frames for item in by_size)

    confusable = _find_confusable(name, pipeline)
    small = next((item for item in by_size if item.label == SIZE_WORDS["мелкий"]), None)
    verdict, summary = _verdict(found, total, small)

    return QualityReport(
        verdict=verdict,
        summary=summary,
        found=found,
        frames=total,
        by_size=by_size,
        warnings=collect_warnings(exemplars, by_size, confusable, known_confusions or []),
        caveat=CAVEAT,
    )


def _find_confusable(name: str, pipeline) -> list[tuple[str, float]]:
    """Уже зарегистрированные бренды, с которыми новый будет путаться.

    Считается даром: эталоны нового бренда уже закодированы и лежат в галерее,
    остаётся сравнить их с прочими записями. Оператор узнаёт о будущей путанице
    при регистрации, а не из ошибочных детекций спустя неделю.
    """
    gallery = getattr(pipeline, "gallery", None)
    if gallery is None:
        return []
    entry = gallery.entries.get(name)
    if entry is None:
        return []

    import torch

    from logo_service.embedder.clip_gallery import BACKGROUND_CLASS

    found = []
    for other_name, other in gallery.entries.items():
        if other_name in (name, BACKGROUND_CLASS):
            continue
        similarity = float(torch.matmul(entry.embeddings, other.embeddings.T).max())
        own = float(torch.matmul(entry.embeddings, entry.embeddings.T).mean())
        if own - similarity < CONFUSION_MARGIN:
            found.append((other_name, round(own - similarity, 4)))
    found.sort(key=lambda item: item[1])
    return found[:3]
