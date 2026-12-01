"""Покадровый разбор видеозаписи с прореживанием.

Обрабатывать каждый кадр незачем и накладно. Техническое задание требует
скорости вдвое выше реального времени — около 0,02 секунды на кадр, — тогда как
конвейер тратит 0,203 секунды. Разрыв в десять раз, и сменой моделей он не
закрывается: OWLv2 при втрое большей цене делает положение только хуже.

Зато логотип держится в кадре секундами, а не мгновениями. Поэтому кадры берутся
с прореживанием: при шаге в десять кадров минута записи (1500 кадров при 25 к/с)
обрабатывается за 150 проходов, то есть около 30 секунд — ровно в требование.

**Плата за это названа прямо:** длительность присутствия становится кратной шагу
прореживания — при 2,5 кадра в секунду это 0,4 секунды.

Шаг задаёт лишь **нижнюю** границу погрешности, достижимую при безошибочном
распознавании. Замер на записях с разметкой по построению (scripts/measure_exposure.py)
показал, что действительная ошибка определяется качеством распознавания и в
несколько раз больше: ложные срабатывания дробят отрезки присутствия и завышают
длительность. Поэтому шаг возвращается с отчётом как шаг, а не как точность.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
from PIL import Image


@dataclass
class VideoInfo:
    fps: float
    frame_count: int
    duration_ms: int
    width: int
    height: int


@dataclass
class SampledFrame:
    index: int  # номер кадра в исходной записи
    timestamp_ms: int  # положение на временной оси
    image: Image.Image


def probe(path: Path) -> VideoInfo:
    """Характеристики записи без её разбора."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Не удалось открыть видеофайл: {path.name}")
    try:
        fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
        frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        capture.release()

    # Битые или потоковые файлы сообщают нулевую частоту; берём обычные 25 к/с,
    # иначе расчёт длительности обратится в деление на ноль.
    if fps <= 0:
        fps = 25.0
    duration_ms = int(frames / fps * 1000) if frames else 0
    return VideoInfo(fps=fps, frame_count=frames, duration_ms=duration_ms, width=width, height=height)


def step_for(fps: float, target_fps: float) -> int:
    """Шаг прореживания, дающий примерно target_fps обработанных кадров в секунду."""
    return max(1, round(fps / target_fps)) if target_fps > 0 else 1


def iter_frames(path: Path, step: int = 1, limit: int = 0) -> Iterator[SampledFrame]:
    """Кадры записи с заданным шагом.

    Кадры читаются подряд и лишние отбрасываются, а не перематываются позиционно:
    перемотка по номеру кадра у многих кодеков неточна и на записях с длинными
    группами кадров возвращает не то, что запрошено. Последовательное чтение
    медленнее декодирует, но даёт именно те кадры, номера которых мы записываем
    в отчёт.
    """
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Не удалось открыть видеофайл: {path.name}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    index = 0
    produced = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if index % step == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                yield SampledFrame(
                    index=index,
                    timestamp_ms=int(index / fps * 1000),
                    image=Image.fromarray(rgb),
                )
                produced += 1
                if limit and produced >= limit:
                    break
            index += 1
    finally:
        capture.release()
