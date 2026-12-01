"""Хранилище разметки собственного набора фотографий.

Реализует требование технического задания о полуавтоматической разметке и
подтверждении авторазметки оператором: конвейер предлагает области, оператор
их правит, результат сохраняется здесь.

Рабочий формат — плоский словарь по имени файла, а не COCO. Причина: разметка
правится по одному кадру и многократно, а COCO с его сквозными числовыми
идентификаторами для инкрементального редактирования неудобен. Выгрузка в COCO
выполняется отдельно, из этого же файла (scripts/export_annotations.py).

Отдельно фиксируется статус «логотипа нет в кадре». Это не потеря, а измерение:
файлы выгружаются по принадлежности к категории бренда, и доля отклонённых
кадров показывает засорённость источника — её надо знать и указать в отчёте.
"""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

Status = Literal["pending", "annotated", "rejected"]

VALID_STATUSES: tuple[str, ...] = ("pending", "annotated", "rejected")


@dataclass
class Box:
    bbox: tuple[int, int, int, int]  # x, y, ширина, высота — COCO-style
    class_name: str
    # Поворот рамки вокруг её центра, градусы по часовой стрелке. bbox при этом
    # описывает рамку ДО поворота: так угол и размеры правятся независимо, а
    # нулевой угол даёт обычную прямую рамку, как в прежней разметке.
    angle: float = 0.0

    @staticmethod
    def parse(payload: dict, width: int, height: int) -> Box:
        """Разбор с приведением в границы кадра: оператор рисует мышью и заезжает за край."""
        raw = payload.get("bbox") or []
        if len(raw) != 4:
            raise ValueError("Рамка должна задаваться четырьмя числами: x, y, ширина, высота")
        x, y, w, h = (round(float(v)) for v in raw)
        angle = normalize_angle(float(payload.get("angle") or 0.0))
        if angle == 0.0:
            x, y = max(0, min(x, width - 1)), max(0, min(y, height - 1))
            w, h = max(1, min(w, width - x)), max(1, min(h, height - y))
        else:
            # Углы повёрнутой рамки законно выходят за пределы её прямого
            # вида, поэтому обрезать по кадру нельзя — исказится форма.
            # В кадре держится центр, а размер — не больше диагонали кадра.
            w = max(1, min(w, width + height))
            h = max(1, min(h, width + height))
            cx = max(0, min(x + w / 2, width))
            cy = max(0, min(y + h / 2, height))
            x, y = round(cx - w / 2), round(cy - h / 2)

        class_name = str(payload.get("class_name") or "").strip()
        if not class_name:
            raise ValueError("У рамки не указан бренд")
        return Box((x, y, w, h), class_name, angle)

    def corners(self) -> list[tuple[float, float]]:
        """Четыре угла повёрнутой рамки по часовой стрелке от левого верхнего."""
        x, y, w, h = self.bbox
        cx, cy = x + w / 2, y + h / 2
        radians = math.radians(self.angle)
        cos, sin = math.cos(radians), math.sin(radians)
        return [
            (cx + dx * cos - dy * sin, cy + dx * sin + dy * cos)
            for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2))
        ]

    def envelope(self, width: int, height: int) -> tuple[int, int, int, int]:
        """Прямая рамка, описанная вокруг повёрнутой, в пределах кадра.

        Детектор и COCO работают с прямыми рамками, поэтому для обучения,
        статистики размеров и сравнения с подсказками конвейера берётся она.
        """
        if self.angle == 0.0:
            return self.bbox
        xs = [px for px, _ in self.corners()]
        ys = [py for _, py in self.corners()]
        x0, y0 = max(0, math.floor(min(xs))), max(0, math.floor(min(ys)))
        x1, y1 = min(width, math.ceil(max(xs))), min(height, math.ceil(max(ys)))
        return (x0, y0, max(1, x1 - x0), max(1, y1 - y0))

    def to_dict(self) -> dict:
        payload: dict = {"bbox": list(self.bbox), "class_name": self.class_name}
        if self.angle:
            payload["angle"] = self.angle
        return payload


def normalize_angle(angle: float) -> float:
    """Угол в пределах (-180, 180], округлённый до десятых градуса."""
    angle = round(angle % 360.0, 1)
    if angle > 180.0:
        angle -= 360.0
    return 0.0 if abs(angle) < 0.05 else angle


@dataclass
class ImageRecord:
    width: int
    height: int
    status: Status = "pending"
    boxes: list[Box] = field(default_factory=list)
    updated: str | None = None

    def to_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "status": self.status,
            "boxes": [b.to_dict() for b in self.boxes],
            "updated": self.updated,
        }

    @staticmethod
    def from_dict(payload: dict) -> ImageRecord:
        return ImageRecord(
            width=int(payload["width"]),
            height=int(payload["height"]),
            status=payload.get("status", "pending"),
            boxes=[
                Box(tuple(b["bbox"]), b["class_name"], float(b.get("angle", 0.0)))
                for b in payload.get("boxes", [])
            ],
            updated=payload.get("updated"),
        )


class AnnotationStore:
    """Разметка на диске в одном JSON. Запись атомарная — сеанс разметки длинный,
    и терять его из-за прерывания на середине записи недопустимо."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.images: dict[str, ImageRecord] = {}
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            self.images = {}
            return
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        self.images = {key: ImageRecord.from_dict(value) for key, value in payload.get("images", {}).items()}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "images": {key: record.to_dict() for key, record in sorted(self.images.items())},
        }
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        # Пишем во временный файл рядом и подменяем — на случай прерывания.
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=self.path.parent, delete=False, suffix=".tmp"
        ) as handle:
            handle.write(text)
            temporary = Path(handle.name)
        temporary.replace(self.path)

    def get(self, key: str) -> ImageRecord | None:
        return self.images.get(key)

    def put(self, key: str, width: int, height: int, status: Status, boxes: list[Box]) -> ImageRecord:
        if status not in VALID_STATUSES:
            raise ValueError(f"Недопустимый статус '{status}'")
        if status == "annotated" and not boxes:
            raise ValueError("Кадр отмечен как размеченный, но ни одной рамки не задано")
        if status == "rejected" and boxes:
            raise ValueError("Кадр отмечен как не содержащий логотип, но рамки заданы")

        record = ImageRecord(
            width=width,
            height=height,
            status=status,
            boxes=boxes,
            updated=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        self.images[key] = record
        self.save()
        return record

    def remove(self, keys: list[str]) -> None:
        """Убрать разметку удалённых картинок — одной записью на диск."""
        for key in keys:
            self.images.pop(key, None)
        self.save()

    def stats(self) -> dict:
        counts = {status: 0 for status in VALID_STATUSES}
        boxes = 0
        for record in self.images.values():
            counts[record.status] = counts.get(record.status, 0) + 1
            boxes += len(record.boxes)
        return {**counts, "boxes": boxes}


__all__ = ["VALID_STATUSES", "AnnotationStore", "Box", "ImageRecord", "Status", "asdict"]
