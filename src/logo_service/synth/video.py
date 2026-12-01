"""Генератор синтетических видеозаписей с известной экспозицией бренда.

Та же мысль, что и у генератора изображений: если запись собрана нами, то
длительность присутствия каждого бренда и занимаемая им доля кадра известны
**по построению**. Значит показатели экспозиции можно не объявлять, а измерять —
сравнивая отчёт сервиса с тем, что закладывалось при сборке.

Это закрывает разрыв, который иначе пришлось бы просто оговаривать: точность
измерения длительности упирается в шаг прореживания, и без эталонных записей
величину погрешности можно было бы только вывести из рассуждений.

**Чего генератор не заменяет.** Логотип здесь накладывается на кадр, а не
снимается камерой. Сжатие видео, смена фокуса, зерно матрицы и прочие свойства
настоящей съёмки воспроизводятся лишь отчасти — смазом от движения и шумом.
Поэтому такие записи годятся для проверки расчёта экспозиции и плохо годятся
для оценки качества распознавания.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from logo_service.synth.generator import (
    MATERIALS,
    apply_lighting,
    apply_material,
    apply_motion_blur,
    apply_noise,
    apply_perspective,
    load_rgba,
)


@dataclass
class Appearance:
    """Один непрерывный отрезок присутствия бренда в записи."""

    brand: str
    start_ms: int
    end_ms: int
    frames: int
    avg_area_share: float
    max_area_share: float

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


@dataclass
class ClipTruth:
    """Эталонная разметка записи — то, что должен показать отчёт по экспозиции."""

    fps: float
    frames: int
    width: int
    height: int
    duration_ms: int
    appearances: list[Appearance] = field(default_factory=list)

    def by_brand(self) -> dict[str, list[Appearance]]:
        grouped: dict[str, list[Appearance]] = {}
        for item in self.appearances:
            grouped.setdefault(item.brand, []).append(item)
        return grouped

    def total_ms(self, brand: str) -> int:
        return sum(a.duration_ms for a in self.by_brand().get(brand, []))


def _plan_appearances(
    rng: random.Random,
    frames: int,
    brands: list[str],
    per_brand: tuple[int, int],
) -> dict[str, list[tuple[int, int]]]:
    """Отрезки присутствия в номерах кадров, по брендам.

    Отрезки одного бренда разводятся паузой не короче десятой доли записи:
    слишком близкие сливаются при прореживании в одно появление, и тогда
    эталонная разметка расходилась бы с любым правильным измерением.
    """
    gap = max(2, frames // 10)
    plan: dict[str, list[tuple[int, int]]] = {}
    for brand in brands:
        count = rng.randint(*per_brand)
        spans: list[tuple[int, int]] = []
        attempts = 0
        while len(spans) < count and attempts < count * 40:
            attempts += 1
            length = rng.randint(max(2, frames // 20), max(3, frames // 4))
            start = rng.randint(0, max(0, frames - length - 1))
            end = start + length
            if all(end + gap < s or start - gap > e for s, e in spans):
                spans.append((start, end))
        plan[brand] = sorted(spans)
    return plan


def _prepare_logo(logo: Image.Image, rng: random.Random) -> Image.Image:
    """Однократные искажения логотипа — те же группы, что у генератора картинок.

    Применяются один раз на отрезок, а не покадрово: логотип на предмете не
    меняет материал и ракурс от кадра к кадру. Покадрово меняются только
    положение, размер и смаз.
    """
    prepared = apply_perspective(logo, rng)
    prepared = apply_material(prepared, rng.choice(MATERIALS), rng)
    return apply_lighting(prepared, rng)


def generate(
    exemplars: dict[str, Path],
    background: Image.Image,
    output: Path,
    seconds: float = 12.0,
    fps: float = 25.0,
    size: tuple[int, int] = (640, 480),
    per_brand: tuple[int, int] = (1, 2),
    scale_range: tuple[float, float] = (0.10, 0.28),
    seed: int = 7,
) -> ClipTruth:
    """Собирает запись и возвращает её эталонную разметку.

    Логотип на отрезке движется и меняет размер: неподвижная вставка проверяла
    бы только арифметику, тогда как в настоящей съёмке бренд смещается вместе с
    предметом, на котором он нанесён.
    """
    rng = random.Random(seed)
    width, height = size
    frames = int(seconds * fps)
    canvas = background.convert("RGB").resize(size)

    logos = {name: _prepare_logo(load_rgba(path), rng) for name, path in exemplars.items()}
    plan = _plan_appearances(rng, frames, list(logos), per_brand)

    # Траектория каждого отрезка задаётся заранее: начальное и конечное
    # положение, начальный и конечный размер. Внутри отрезка — равномерное
    # движение между ними.
    tracks: dict[tuple[str, int], dict] = {}
    for brand, spans in plan.items():
        for index, (start, end) in enumerate(spans):
            scale_from = rng.uniform(*scale_range)
            scale_to = scale_from * rng.uniform(0.75, 1.35)
            tracks[(brand, index)] = {
                "span": (start, end),
                "from": (rng.uniform(0.05, 0.7), rng.uniform(0.05, 0.7)),
                "to": (rng.uniform(0.05, 0.7), rng.uniform(0.05, 0.7)),
                "scale": (scale_from, min(0.45, scale_to)),
            }

    writer = cv2.VideoWriter(str(output), cv2.VideoWriter.fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Не удалось создать видеофайл {output}: нет кодека mp4v")

    # Площади по кадрам — для эталонной разметки.
    areas: dict[tuple[str, int], list[float]] = {key: [] for key in tracks}

    try:
        for frame_index in range(frames):
            frame = canvas.copy()
            moved = False
            for (brand, index), track in tracks.items():
                start, end = track["span"]
                if not start <= frame_index <= end:
                    continue
                progress = (frame_index - start) / max(1, end - start)

                scale = track["scale"][0] + (track["scale"][1] - track["scale"][0]) * progress
                logo = logos[brand]
                box_width = max(8, int(width * scale))
                box_height = max(8, int(box_width * logo.height / logo.width))
                resized = logo.resize((box_width, box_height), Image.Resampling.LANCZOS)

                x_rel = track["from"][0] + (track["to"][0] - track["from"][0]) * progress
                y_rel = track["from"][1] + (track["to"][1] - track["from"][1]) * progress
                x = int(x_rel * width)
                y = int(y_rel * height)
                # Рамка держится внутри кадра: вышедшая за край доля площади
                # исказила бы эталонную разметку.
                x = max(0, min(x, width - box_width))
                y = max(0, min(y, height - box_height))

                frame.paste(resized, (x, y), resized)
                areas[(brand, index)].append(box_width * box_height / (width * height))
                moved = True

            if moved:
                frame = apply_motion_blur(frame, rng, max_shift=3)
            frame = apply_noise(frame, rng)
            writer.write(cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR))
    finally:
        writer.release()

    truth = ClipTruth(
        fps=fps,
        frames=frames,
        width=width,
        height=height,
        duration_ms=int(frames / fps * 1000),
    )
    for (brand, index), track in sorted(tracks.items()):
        start, end = track["span"]
        shares = areas[(brand, index)]
        if not shares:
            continue
        truth.appearances.append(
            Appearance(
                brand=brand,
                # Кадр start виден с момента start/fps и до следующего кадра;
                # отрезок [start, end] занимает end - start + 1 кадров.
                start_ms=int(start / fps * 1000),
                end_ms=int((end + 1) / fps * 1000),
                frames=len(shares),
                avg_area_share=round(sum(shares) / len(shares), 4),
                max_area_share=round(max(shares), 4),
            )
        )
    truth.appearances.sort(key=lambda a: (a.brand, a.start_ms))
    return truth


def save_truth(truth: ClipTruth, path: Path) -> None:
    payload = asdict(truth)
    payload["_о_разметке"] = (
        "Разметка получена по построению: длительности и доли площади заданы при "
        "сборке записи, а не размечены вручную. Отчёт сервиса по экспозиции "
        "сравнивается с этими значениями напрямую."
    )
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
