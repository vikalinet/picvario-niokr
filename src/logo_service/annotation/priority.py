"""Что размечать следующим — очередь кадров по пользе для модели.

Первое звено активного отбора (дорожная карта, А4): из неразмеченных кадров
вперёд идут те, разметка которых больше всего добавит модели, — а не те, что
загружены раньше. Польза складывается из причин, и каждая причина видна
разметчику: очередь, которую нельзя объяснить, не вызывает доверия и её
нельзя проверить.

Причины — по данным автосортировки, без запуска моделей:

- **неясно, есть ли логотип** — лучшая логотипность у порога сортировки.
  Такой кадр модель решает почти наугад; ответ человека здесь ценнее всего;
- **логотипы редкого в наборе размера** — похожие на логотип области той
  высоты, которой в разметке мало относительно контрольной выборки
  (то же правило, что в отчёте для аналитика);
- **много похожих на логотип областей** — кадр с несколькими знаками даёт
  больше рамок за один заход.

Веса — правило, а не измерение: что отбор быстрее случайного, ещё предстоит
показать (кривая «размечено → качество», дорожная карта, Б3).
"""

from __future__ import annotations

from logo_service.annotation.autosort import LOGONESS_THRESHOLD
from logo_service.annotation.dataset import HEIGHT_BINS, Dataset

# Логотипность ближе этого к порогу — «неясно, есть ли логотип».
UNCERTAIN_BAND = 0.01
# Столько похожих на логотип областей — уже «много».
MANY_AREAS = 3
WEIGHTS = {"uncertain": 3, "rare_size": 2, "many": 1}


def _rare_bins(dataset: Dataset) -> set[str]:
    """Ступени высоты, которых в разметке меньше половины их доли в контрольной выборке."""
    sizes = dataset.stats()["размеры"]
    if not any(sizes["доли"]):
        return set()  # разметки ещё нет — сравнивать не с чем
    return {
        label
        for label, ours, reference in zip(
            sizes["ступени"], sizes["доли"], sizes["эталон"]["доли"], strict=True
        )
        if ours < reference / 2
    }


def _bin(height_share: float) -> str:
    for low, high, label in HEIGHT_BINS:
        if low <= height_share < high:
            return label
    return HEIGHT_BINS[-1][2]


def _assess(record: dict, height: int, rare: set[str]) -> tuple[int, list[str]]:
    score, reasons = 0, []
    best = record.get("оценка")
    if best is not None and abs(best - LOGONESS_THRESHOLD) < UNCERTAIN_BAND:
        score += WEIGHTS["uncertain"]
        reasons.append("неясно, есть ли логотип — модель на границе решения")
    logo_like = [area for area in record.get("области", []) if area["logoness"] >= LOGONESS_THRESHOLD]
    order = [label for _, _, label in HEIGHT_BINS]
    found = {_bin(area["bbox"][3] / height) for area in logo_like} & rare if height else set()
    rare_found = sorted(found, key=order.index)
    if rare_found:
        score += WEIGHTS["rare_size"]
        reasons.append(f"похоже на логотипы высотой {', '.join(rare_found)} кадра — таких в наборе мало")
    if len(logo_like) >= MANY_AREAS:
        score += WEIGHTS["many"]
        reasons.append(f"{len(logo_like)} областей, похожих на логотип, — много рамок за один заход")
    return score, reasons


def next_to_annotate(dataset: Dataset, limit: int = 10) -> dict:
    """Неразмеченные кадры по убыванию пользы; при равной — в порядке загрузки."""
    sorted_images = dataset.autosort()
    rare = _rare_bins(dataset)
    queue = []
    for order, (key, source) in enumerate(sorted(dataset.live().items(), key=lambda kv: kv[1]["загружено"])):
        record = dataset.annotations.get(key)
        if record is not None and record.status != "pending":
            continue  # уже разобран
        sorting = sorted_images.get(key)
        if not sorting or sorting.get("логотип") is None:
            continue  # не рассортирован или сортировка не удалась — польза неизвестна
        score, reasons = _assess(sorting, source["высота"], rare)
        if score:
            queue.append(
                {"key": key, "имя": source["имя"], "польза": score, "причины": reasons, "_order": order}
            )
    queue.sort(key=lambda item: (-item["польза"], item["_order"]))
    for item in queue:
        del item["_order"]
    bins = [label for _, _, label in HEIGHT_BINS]
    return {"всего": len(queue), "редкие_размеры": sorted(rare, key=bins.index), "кадры": queue[:limit]}


__all__ = ["MANY_AREAS", "UNCERTAIN_BAND", "next_to_annotate"]
