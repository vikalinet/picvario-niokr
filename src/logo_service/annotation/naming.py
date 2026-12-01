"""Автоназвание подсказок по уже подписанной разметке.

Разметчик подписал рамку «milka» — на следующих кадрах похожая область
приходит в подсказке уже с этим названием. Эталоны — сами подписанные рамки
набора: регистрировать бренд в галерее второй ступени для этого не нужно, а
новый бренд начинает узнаваться с первой подписанной рамки.

Сравнение — тем же кодировщиком второй ступени (SigLIP), что и распознавание:
близость к названию = максимум по его рамкам, как в ClipGallery. Название
ставится, только если ближайшее заметно ближе второго: при равенстве двух
названий угадывать хуже, чем оставить «логотип».

Пороги НЕ измерены: это подсказка, которую человек всё равно видит и правит.
Каждая правка подсказанного названия попадает в журнал как «назвал чужим
брендом» — по журналу пороги и подбираются (отчёт для аналитика, путаница).
"""

from __future__ import annotations

import threading
from collections.abc import Callable

import torch
from PIL import Image

from logo_service.annotation.dataset import GENERIC_CLASS, Dataset
from logo_service.annotation.store import Box

# Косинусная близость SigLIP «картинка — картинка». Для одного знака в разных
# кадрах в наших пробах 0,6–0,9 — берём верхнюю часть, лишнее название хуже
# пропущенного: его надо заметить, чтобы исправить.
NAME_MIN_SIMILARITY = 0.80
NAME_MIN_MARGIN = 0.03
# Самые свежие рамки каждого названия: старые правки могли быть сделаны до
# переименования и слияния, а сотни эталонов на бренд только замедляют.
EXAMPLES_PER_NAME = 20

Embed = Callable[[list[Image.Image]], torch.Tensor]
Exemplar = tuple[str, str, Box]  # название, кадр, рамка


def exemplars(dataset: Dataset, exclude_key: str | None = None) -> list[Exemplar]:
    """Подписанные рамки набора, по EXAMPLES_PER_NAME самых свежих на название.

    Кадр, для которого строится подсказка, исключается: узнать рамку по ней
    самой — не подсказка, а повтор.
    """
    annotated = []
    for key in dataset.live():
        record = dataset.annotations.get(key)
        if key != exclude_key and record is not None and record.status == "annotated":
            annotated.append((record.updated or "", key, record))
    annotated.sort(key=lambda item: item[0], reverse=True)

    taken: dict[str, int] = {}
    result = []
    for _, key, record in annotated:
        for box in record.boxes:
            name = box.class_name
            if name == GENERIC_CLASS or taken.get(name, 0) >= EXAMPLES_PER_NAME:
                continue
            taken[name] = taken.get(name, 0) + 1
            result.append((name, key, box))
    return result


def crop(image: Image.Image, bbox: tuple[float, float, float, float], scale: float) -> Image.Image:
    """Вырез рабочей копии по рамке в координатах оригинала."""
    x, y, w, h = (v * scale for v in bbox)
    left, top = max(0, int(x)), max(0, int(y))
    right, bottom = min(image.width, int(x + w) + 1), min(image.height, int(y + h) + 1)
    return image.crop((left, top, max(right, left + 1), max(bottom, top + 1)))


class NameMemory:
    """Векторы подписанных рамок, общие на процесс.

    Ключ — кадр, положение и угол рамки: сдвинутая рамка — новый вырез и новая
    запись, прежняя просто перестаёт попадать в эталоны. Название в ключ не
    входит: переименование вектор не меняет.
    """

    def __init__(self) -> None:
        self._vectors: dict[tuple, torch.Tensor] = {}
        self._lock = threading.Lock()

    def _vectors_for(self, dataset: Dataset, items: list[Exemplar], embed: Embed) -> torch.Tensor:
        keys = [(key, box.bbox, box.angle) for _, key, box in items]
        with self._lock:
            missing = [(index, item) for index, item in enumerate(items) if keys[index] not in self._vectors]
        by_frame: dict[str, list[tuple[int, Box]]] = {}
        for index, (_, key, box) in missing:
            by_frame.setdefault(key, []).append((index, box))
        for key, boxes in by_frame.items():
            image, scale = dataset.work_image(key)
            record = dataset.annotations.get(key)
            assert record is not None
            crops = [crop(image, box.envelope(record.width, record.height), scale) for _, box in boxes]
            vectors = embed(crops)
            with self._lock:
                for (index, _), vector in zip(boxes, vectors, strict=True):
                    self._vectors[keys[index]] = vector
        with self._lock:
            return torch.stack([self._vectors[key] for key in keys])

    def name_regions(
        self,
        dataset: Dataset,
        key: str,
        image: Image.Image,
        scale: float,
        bboxes: list[list[int]],
        embed: Embed,
    ) -> list[tuple[str, float] | None]:
        """Для каждой рамки (координаты оригинала) — название и близость или None."""
        if not bboxes:
            return []
        items = exemplars(dataset, exclude_key=key)
        if not items:
            return [None] * len(bboxes)
        names = sorted({name for name, _, _ in items})
        columns = torch.tensor([names.index(name) for name, _, _ in items])
        known = self._vectors_for(dataset, items, embed)
        regions = embed([crop(image, tuple(b), scale) for b in bboxes])  # type: ignore[arg-type]

        similarities = regions @ known.T.to(regions.device)  # (областей, эталонов)
        per_name = torch.full((len(bboxes), len(names)), float("-inf"))
        for column in range(len(names)):
            per_name[:, column] = (
                similarities[:, (columns == column).to(similarities.device)].max(dim=1).values.cpu()
            )
        return [_decide(row, names) for row in per_name]


def _decide(row: torch.Tensor, names: list[str]) -> tuple[str, float] | None:
    ordered = row.sort(descending=True)
    best = float(ordered.values[0])
    second = float(ordered.values[1]) if len(names) > 1 else float("-inf")
    if best < NAME_MIN_SIMILARITY or best - second < NAME_MIN_MARGIN:
        return None
    return names[int(ordered.indices[0])], best


_memory = NameMemory()


def get_name_memory() -> NameMemory:
    return _memory


__all__ = ["NAME_MIN_MARGIN", "NAME_MIN_SIMILARITY", "NameMemory", "exemplars", "get_name_memory"]
