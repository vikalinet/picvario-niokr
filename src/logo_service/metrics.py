"""Метрики сквозного распознавания — в тех вариантах, в которых их публикуют.

Рамки — x, y, ширина, высота; предсказание — словарь с file, bbox, class_name,
score; эталон — {file: [{label, bbox}]}. Сопоставление везде одно: по убыванию
оценки, каждый эталонный объект закрывается не более одного раза, класс должен
совпасть.

Зачем несколько вариантов одной величины. Работы, с которыми мы сравниваемся,
считают по-разному, и числа разных способов напрямую не сравнимы:

- **mAP@0,5, VOC** — площадь под кривой «точность — полнота» с огибающей
  точности (точность при данной полноте — лучшая при этой или большей
  полноте). Так считают QMUL-OpenLogo, LogoDet-3K и большинство работ о
  логотипах. Без огибающей (`mAP@0.5` в старых сводках проекта) значение
  получается немного ниже — оно сохранено ради сравнения с прежними замерами.
- **COCO** — среднее по порогам перекрытия 0,5…0,95 с шагом 0,05, точность
  берётся в 101 точке полноты. Так сравниваются современные детекторы.
- **По изображениям** — для каждого изображения и бренда берётся одна, самая
  уверенная находка; верна, если бренд на изображении есть, рамка не важна.
  Так считали ранние работы об открытой постановке (Bastan и др.).
"""

from __future__ import annotations

from collections import defaultdict

Box = tuple[float, float, float, float]

COCO_THRESHOLDS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))
COCO_SIZES = {"small": (0.0, 32.0**2), "medium": (32.0**2, 96.0**2), "large": (96.0**2, float("inf"))}


def iou(first: Box, second: Box) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if right <= left or bottom <= top:
        return 0.0
    overlap = (right - left) * (bottom - top)
    union = aw * ah + bw * bh - overlap
    return overlap / union if union > 0 else 0.0


def match(
    predictions: list[dict], truth: dict[str, list[dict]], threshold: float
) -> tuple[list[tuple[dict, bool, int]], set[tuple[str, int]]]:
    """Жадное сопоставление по убыванию оценки.

    Возвращает (предсказание, верно ли, номер закрытого объекта или -1) и
    множество закрытых объектов (файл, номер).
    """
    matched: set[tuple[str, int]] = set()
    result = []
    for prediction in sorted(predictions, key=lambda p: p["score"], reverse=True):
        best_index, best_overlap = -1, 0.0
        for index, obj in enumerate(truth.get(prediction["file"], [])):
            if obj["label"] != prediction["class_name"] or (prediction["file"], index) in matched:
                continue
            overlap = iou(tuple(prediction["bbox"]), tuple(obj["bbox"]))
            if overlap > best_overlap:
                best_index, best_overlap = index, overlap
        hit = best_overlap >= threshold
        if hit:
            matched.add((prediction["file"], best_index))
        result.append((prediction, hit, best_index if hit else -1))
    return result, matched


def average_precision(hits: list[bool], positives: int, style: str = "voc") -> float:
    """AP по списку верно/неверно, уже упорядоченному по убыванию оценки.

    style: «plain» — без огибающей (прежний расчёт проекта), «voc» — с
    огибающей по всем точкам, «coco» — с огибающей в 101 точке полноты.
    """
    if positives == 0:
        return 0.0
    tp = fp = 0
    recalls, precisions = [], []
    for hit in hits:
        tp, fp = (tp + 1, fp) if hit else (tp, fp + 1)
        recalls.append(tp / positives)
        precisions.append(tp / (tp + fp))
    if style == "plain":
        ap, previous = 0.0, 0.0
        for recall, precision in zip(recalls, precisions, strict=True):
            ap += (recall - previous) * precision
            previous = recall
        return ap
    envelope = precisions[:]
    for i in range(len(envelope) - 2, -1, -1):
        envelope[i] = max(envelope[i], envelope[i + 1])
    if style == "voc":
        ap, previous = 0.0, 0.0
        for recall, precision in zip(recalls, envelope, strict=True):
            ap += (recall - previous) * precision
            previous = recall
        return ap
    total = 0.0
    for step in range(101):
        target = step / 100
        reached = [p for r, p in zip(recalls, envelope, strict=True) if r >= target]
        total += reached[0] if reached else 0.0
    return total / 101


def mean_ap(predictions: list[dict], truth: dict[str, list[dict]], threshold: float, style: str) -> float:
    positives: dict[str, int] = defaultdict(int)
    for objects in truth.values():
        for obj in objects:
            positives[obj["label"]] += 1
    matched, _ = match(predictions, truth, threshold)
    hits: dict[str, list[bool]] = defaultdict(list)
    for prediction, hit, _index in matched:
        hits[prediction["class_name"]].append(hit)
    values = [average_precision(hits.get(label, []), count, style) for label, count in positives.items()]
    return sum(values) / len(values) if values else 0.0


def ap_by_size(
    predictions: list[dict], truth: dict[str, list[dict]], threshold: float = 0.5
) -> dict[str, float]:
    """AP@0,5 (VOC) отдельно по мелким, средним и крупным объектам, как в COCO.

    Объекты вне диапазона не учитываются; находка, закрывшая такой объект,
    тоже не учитывается; незакрывшая — учитывается, если сама по площади в
    диапазоне. Упрощение против COCO: признак «спорный объект» не используется.
    """
    result = {}
    matched, _ = match(predictions, truth, threshold)
    for name, (low, high) in COCO_SIZES.items():

        def inside(box: Box, low: float = low, high: float = high) -> bool:
            return low <= box[2] * box[3] < high

        positives: dict[str, int] = defaultdict(int)
        for objects in truth.values():
            for obj in objects:
                if inside(tuple(obj["bbox"])):
                    positives[obj["label"]] += 1
        hits: dict[str, list[bool]] = defaultdict(list)
        for prediction, hit, index in matched:
            if hit:
                if inside(tuple(truth[prediction["file"]][index]["bbox"])):
                    hits[prediction["class_name"]].append(True)
            elif inside(tuple(prediction["bbox"])):
                hits[prediction["class_name"]].append(False)
        values = [average_precision(hits.get(label, []), count, "voc") for label, count in positives.items()]
        result[name] = sum(values) / len(values) if values else 0.0
    return result


def image_level_map(predictions: list[dict], truth: dict[str, list[dict]]) -> float:
    """mAP по изображениям: по одной самой уверенной находке на пару (изображение, бренд)."""
    best: dict[tuple[str, str], float] = {}
    for prediction in predictions:
        key = (prediction["file"], prediction["class_name"])
        best[key] = max(best.get(key, float("-inf")), prediction["score"])
    present = {(file, obj["label"]) for file, objects in truth.items() for obj in objects}
    positives: dict[str, int] = defaultdict(int)
    for _file, label in present:
        positives[label] += 1
    hits: dict[str, list[tuple[float, bool]]] = defaultdict(list)
    for (file, label), score in best.items():
        hits[label].append((score, (file, label) in present))
    values = []
    for label, count in positives.items():
        ordered = [hit for _, hit in sorted(hits.get(label, []), key=lambda item: item[0], reverse=True)]
        values.append(average_precision(ordered, count, "voc"))
    return sum(values) / len(values) if values else 0.0


def extended(predictions: list[dict], truth: dict[str, list[dict]]) -> dict:
    """Все метрики сразу — для сводки эксперимента."""
    objects = sum(len(v) for v in truth.values())
    matched, _ = match(predictions, truth, 0.5)
    true_positives = sum(1 for _, hit, _ in matched if hit)
    precision = true_positives / len(predictions) if predictions else 0.0
    recall = true_positives / objects if objects else 0.0
    sizes = ap_by_size(predictions, truth)
    return {
        "mAP@0.5 (VOC)": round(mean_ap(predictions, truth, 0.5, "voc"), 4),
        "AP@0.75 (VOC)": round(mean_ap(predictions, truth, 0.75, "voc"), 4),
        "mAP@[.5:.95] (COCO)": round(
            sum(mean_ap(predictions, truth, t, "coco") for t in COCO_THRESHOLDS) / len(COCO_THRESHOLDS), 4
        ),
        "AP@0.5_small": round(sizes["small"], 4),
        "AP@0.5_medium": round(sizes["medium"], 4),
        "AP@0.5_large": round(sizes["large"], 4),
        "mAP_per_image": round(image_level_map(predictions, truth), 4),
        "F1": round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0,
        "FPPI": round((len(predictions) - true_positives) / len(truth), 4)
        if truth
        else 0.0,
    }


__all__ = ["ap_by_size", "average_precision", "extended", "image_level_map", "iou", "match", "mean_ap"]
