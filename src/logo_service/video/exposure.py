"""Экспозиция бренда: длительность присутствия и занимаемая площадь.

Требование технического задания (стр. 14): измерять длительность присутствия
бренда в видеозаписи и долю площади кадра, которую он занимает.

**Как считается длительность.** Кадры берутся с прореживанием, поэтому каждый
обработанный кадр представляет отрезок времени до следующего. Бренд, найденный
в кадре, засчитывается присутствующим на этом отрезке. Длительность — сумма
таких отрезков, и её точность равна шагу прореживания. Это ограничение метода,
а не погрешность измерения, поэтому шаг возвращается вместе с отчётом.

**Почему не трекинг.** Сопровождение отдельных экземпляров логотипа по кадрам
дало бы больше — например, число появлений каждого конкретного знака. Но для
экспозиции бренда это лишнее: оценивается бренд, а не экземпляр. Отдельные
появления считаются проще — по разрывам в присутствии, и этого достаточно, чтобы
отличить логотип, висевший минуту, от мелькавшего десять раз по секунде.

**Сведение вариантов в бренд.** Один бренд бывает представлен несколькими
классами: символьный знак, словесный знак, историческое начертание. В
применяемом эталонном наборе это 108 классов из 352. Накопитель получает
функцию приведения и сводит классы к бренду **при разборе каждого кадра**, а не
при сведении итогов. Порядок существен: складывать готовые длительности нельзя,
поскольку в кадре, где виден и символ, и надпись, бренд присутствует один раз,
а сложение засчитало бы его дважды.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import pairwise


@dataclass
class BrandTrace:
    """Накопитель по одному бренду."""

    frames: int = 0
    area_shares: list[float] = field(default_factory=list)
    timestamps_ms: list[int] = field(default_factory=list)
    best_score: float = 0.0
    # Классы, из которых сложился бренд. Нужны отчёту: пользователю полезно
    # знать, что Heineken набран и звездой, и надписью.
    classes: set[str] = field(default_factory=set)


@dataclass
class BrandSummary:
    class_name: str  # идентификатор бренда после сведения
    duration_ms: int
    avg_frame_area_share: float
    max_frame_area_share: float
    appearances: int  # число непрерывных отрезков присутствия
    first_seen_ms: int
    last_seen_ms: int
    frames_present: int
    best_score: float
    brand_name: str = ""  # читаемое название бренда
    source_classes: tuple[str, ...] = ()  # какие классы в него сведены


class ExposureAccumulator:
    """Собирает детекции по кадрам и сводит их в показатели экспозиции."""

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        step_ms: int,
        resolve: Callable[[str], tuple[str, str]] | None = None,
    ) -> None:
        self.frame_area = max(1, frame_width * frame_height)
        # Каждый обработанный кадр представляет отрезок до следующего.
        self.step_ms = max(1, step_ms)
        self.traces: dict[str, BrandTrace] = defaultdict(BrandTrace)
        self.frames_seen = 0
        # Приведение класса к бренду. По умолчанию класс сам себе бренд: без
        # словаря сервис работает, просто варианты не сводятся.
        self.resolve = resolve or (lambda name: (name, name))
        self.brand_names: dict[str, str] = {}

    def add_frame(self, timestamp_ms: int, detections) -> None:
        """Детекции одного кадра. Бренд засчитывается один раз независимо от
        числа его рамок: экспозиция измеряет присутствие бренда, а не количество
        знаков на кадре. Площадь при этом берётся суммарная по всем его рамкам —
        два логотипа занимают вдвое больше места, и это существенно.

        Группировка ведётся по бренду, а не по классу: рамка символьного знака
        и рамка словесного знака одного бренда попадают в одну запись, и кадр
        засчитывается ему единожды."""
        self.frames_seen += 1
        by_brand: dict[str, list] = defaultdict(list)
        source_classes: dict[str, set[str]] = defaultdict(set)
        for detection in detections:
            brand_id, brand_name = self.resolve(detection.class_name)
            by_brand[brand_id].append(detection)
            source_classes[brand_id].add(detection.class_name)
            self.brand_names[brand_id] = brand_name

        for brand_id, items in by_brand.items():
            trace = self.traces[brand_id]
            trace.frames += 1
            trace.timestamps_ms.append(timestamp_ms)
            area = sum(box.bbox[2] * box.bbox[3] for box in items)
            trace.area_shares.append(min(1.0, area / self.frame_area))
            trace.best_score = max(trace.best_score, max(i.score for i in items))
            trace.classes |= source_classes[brand_id]

    def _appearances(self, timestamps: list[int]) -> int:
        """Число непрерывных отрезков присутствия.

        Разрыв больше одного шага прореживания считается новым появлением.
        Допуск в полтора шага, а не ровно в шаг: при переменной частоте кадров
        отметки времени слегка плывут, и строгое сравнение дробило бы одно
        непрерывное присутствие на множество мнимых.
        """
        if not timestamps:
            return 0
        tolerance = self.step_ms * 1.5
        appearances = 1
        for previous, current in pairwise(timestamps):
            if current - previous > tolerance:
                appearances += 1
        return appearances

    def summarize(self) -> list[BrandSummary]:
        result = []
        for brand_id, trace in self.traces.items():
            if not trace.frames:
                continue
            result.append(
                BrandSummary(
                    class_name=brand_id,
                    brand_name=self.brand_names.get(brand_id, brand_id),
                    source_classes=tuple(sorted(trace.classes)),
                    duration_ms=trace.frames * self.step_ms,
                    avg_frame_area_share=round(sum(trace.area_shares) / len(trace.area_shares), 4),
                    max_frame_area_share=round(max(trace.area_shares), 4),
                    appearances=self._appearances(trace.timestamps_ms),
                    first_seen_ms=min(trace.timestamps_ms),
                    last_seen_ms=max(trace.timestamps_ms),
                    frames_present=trace.frames,
                    best_score=round(trace.best_score, 4),
                )
            )
        result.sort(key=lambda s: s.duration_ms, reverse=True)
        return result
