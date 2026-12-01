"""Детекция + эмбеддинги одного загруженного файла.

Обёртка над scripts/live_demo.py (тот же код, что в замерах BFW/RFW).
Детектор и эмбеддеры — модули-синглтоны, грузятся один раз на процесс.
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import live_demo as ld  # noqa: E402

ld.ort.set_default_logger_severity(3)

_ALL_MODELS = list(ld.REC_PATHS)
MODELS = [label for label, path in ld.REC_PATHS.items() if Path(path).exists()]
HEAVY_MODEL = next((label for label in MODELS if "ResNet50" in label), MODELS[-1] if MODELS else "")

_detector: ld.Scrfd | None = None
_embedders: dict[str, ld.Embedder] = {}


def detector() -> ld.Scrfd:
    global _detector
    if _detector is None:
        _detector = ld.Scrfd(ld.DET_PATH)
    return _detector


def embedder(label: str) -> ld.Embedder:
    if label not in _embedders:
        _embedders[label] = ld.Embedder(ld.REC_PATHS[label])
    return _embedders[label]


def to_b64_jpeg(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("не удалось закодировать JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def b64_to_bytes(data_uri: str) -> bytes:
    return base64.b64decode(data_uri.split(",", 1)[1])


def resize_for_display(image: np.ndarray, max_side: int = 480) -> np.ndarray:
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    return cv2.resize(image, (int(w * scale), int(h * scale))) if scale < 1.0 else image


def process_frame(image: np.ndarray) -> list[dict]:
    """Все лица на одном УЖЕ ДЕКОДИРОВАННОМ кадре (BGR, numpy) — общее для
    фото (process_image) и кадров видео (video/processing.py). Список лиц:
    кроп+эмбеддинги+bbox_frac — доля ширины/высоты ИСХОДНОГО кадра, не кадра
    для показа, чтобы рамка не зависела от масштаба показа."""
    found = ld.detect_faces(detector(), image)
    h, w = image.shape[:2]
    faces = []
    for bbox, kps, score in found:
        crop = ld.align(image, kps)
        emb = {label: embedder(label).embed(crop) for label in MODELS}
        x1, y1, x2, y2 = bbox
        bbox_frac = [float(max(0.0, x1 / w)), float(max(0.0, y1 / h)),
                     float(min(1.0, x2 / w)), float(min(1.0, y2 / h))]
        faces.append({"score": round(score, 3), "crop_b64": to_b64_jpeg(crop), "emb": emb, "bbox_frac": bbox_frac})
    return faces


def process_image(filename: str, data: bytes) -> dict:
    """Все лица на одном загруженном файле + сам кадр (без впечатанных рамок).
    При ошибке — только filename/error, faces пуст."""
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return {"filename": filename, "error": "не удалось прочитать файл как изображение", "faces": []}
    faces = process_frame(image)
    if not faces:
        return {"filename": filename, "error": "лицо не найдено", "faces": []}
    return {"filename": filename, "frame_b64": to_b64_jpeg(resize_for_display(image)), "faces": faces}
