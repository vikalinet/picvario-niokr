"""Покадровый разбор видеозаписи с прореживанием.

Как в logo_detection (video/frames.py) — лицо держится в кадре секундами, не
мгновениями, поэтому обрабатывать каждый кадр незачем. Кадры читаются
подряд и лишние отбрасываются, а не перематываются позиционно: перемотка по
номеру кадра у многих кодеков неточна.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class VideoInfo:
    fps: float
    frame_count: int
    duration_ms: int
    width: int
    height: int


@dataclass
class SampledFrame:
    index: int
    timestamp_ms: int
    image: np.ndarray


def probe(path: Path) -> VideoInfo:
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

    if fps <= 0:
        fps = 25.0
    duration_ms = int(frames / fps * 1000) if frames else 0
    return VideoInfo(fps=fps, frame_count=frames, duration_ms=duration_ms, width=width, height=height)


def step_for(fps: float, target_fps: float) -> int:
    """Шаг прореживания, дающий примерно target_fps обработанных кадров в секунду."""
    return max(1, round(fps / target_fps)) if target_fps > 0 else 1


def iter_frames(path: Path, step: int = 1, limit: int = 0) -> Iterator[SampledFrame]:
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
                yield SampledFrame(index=index, timestamp_ms=int(index / fps * 1000), image=frame)
                produced += 1
                if limit and produced >= limit:
                    break
            index += 1
    finally:
        capture.release()
