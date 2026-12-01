"""Вспомогательные функции прогона: разметка, эталоны, галерея, правило оценки.

Вынесены из run_experiment_real.py, чтобы главный скрипт остался читаемым.
CLI-параметры и модульные константы (IOU_THRESHOLD, IMAGES_DIR и др.) при этом
сохраняются в run_experiment_real.py: scripts/research/check_constants.py
видит их только там, через разбор AST без импорта.

Путь к изображениям и порог IoU передаются аргументами — функция не читает
чужие модульные константы и остаётся проверяемой по месту вызова.
"""

from __future__ import annotations

import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

from logo_service.detector.owlvit_proposals import iou
from logo_service.synth.generator import augment_exemplar


def to_absolute(bbox_rel: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    """Разметка хранится в долях кадра: [x, y, w, h] → пиксели."""
    x, y, w, h = bbox_rel
    return int(x * width), int(y * height), int(w * width), int(h * height)


def expand_crop(image: Image.Image, bbox: tuple[int, int, int, int], margin: float) -> Image.Image:
    """Вырезает область с запасом контекста вокруг рамки.

    Ступень 2 получает не саму рамку, а участок вокруг неё. Основание: при замене
    детектора первой ступени на более точный сквозной результат не вырос, а
    точность сопоставления просела во всех интервалах размера — то есть кроп,
    обрезанный вплотную по логотипу, кодировщику неудобен. Запас контекста
    проверяется как возможная причина.

    Сама рамка предсказания не меняется: расширение касается только изображения,
    подаваемого на кодирование, иначе исказились бы координаты и показатель IoU.
    """
    x, y, w, h = bbox
    if margin <= 0:
        return image.crop((x, y, x + w, y + h))

    pad_x, pad_y = int(w * margin), int(h * margin)
    left = max(0, x - pad_x)
    top = max(0, y - pad_y)
    right = min(image.width, x + w + pad_x)
    bottom = min(image.height, y + h + pad_y)
    return image.crop((left, top, right, bottom))


def exemplar_crops(exemplar_set: Path, key: str) -> dict[str, list[Image.Image]]:
    """Эталоны из JSON-набора: {бренд: [{file, bbox}]}, рамка — в пикселях."""
    data = json.loads(exemplar_set.read_text(encoding="utf-8"))
    images_dir = Path(data["image_catalog"])
    by_class: dict[str, list[Image.Image]] = defaultdict(list)
    for brand, items in data["sets"][key].items():
        for item in items:
            image = Image.open(images_dir / item["file"]).convert("RGB")
            x, y, w, h = item["bbox"]
            by_class[brand].append(image.crop((x, y, x + w, y + h)))
    return by_class


def brand_text_prompts(name: str, mode: str, descriptions: dict) -> list[str]:
    """Формулировки текста бренда: название, описание логотипа или оба.

    В галерее классы — варианты написания (`adidas1`, `aldi_text`), а описания
    в справочнике заданы по базовому бренду (`adidas`, `aldi`). Поэтому имя
    сначала сводится к базовому, иначе на первом же варианте будет KeyError.
    """
    brand = re.sub(r"\d+$", "", name.split("_")[0])
    prompts = []
    if mode in ("name", "both"):
        prompts += [brand, f"{brand} logo", f"the {brand} logo on a product"]
    if mode in ("desc", "both"):
        entry = descriptions.get(brand)
        if entry:
            description = entry["description"]
            prompts += [f"a logo: {description}", description]
        elif mode == "desc":
            prompts += [brand, f"{brand} logo"]
    return prompts


def brand_text_vector(gallery, name: str, mode: str, descriptions: dict) -> torch.Tensor:
    """Усреднённый нормированный вектор текстовых формулировок бренда."""
    vectors = gallery.embed_text(brand_text_prompts(name, mode, descriptions))
    return torch.nn.functional.normalize(vectors.mean(dim=0), dim=-1)


def build_gallery(
    gallery,
    manifest: dict,
    per_class: int,
    background_patches: int,
    seed: int,
    images_dir: Path,
    synthetic_per_class: int = 0,
    resolution_loss: float = 0.0,
    degraded_per_class: int = 0,
    preset_crops: dict[str, list[Image.Image]] | None = None,
    background_pool: list[dict] | None = None,
) -> dict:
    """Эталоны — кропы логотипов из обучающих кадров по эталонной разметке
    (или готовый набор preset_crops — тогда берутся все его эталоны)."""
    rng = random.Random(seed)
    by_class: dict[str, list[Image.Image]] = defaultdict(list)
    if preset_crops is not None:
        by_class.update(preset_crops)
        per_class = max(len(crops) for crops in preset_crops.values())

    for item in manifest["exemplars"] if preset_crops is None else []:
        path = images_dir / item["file"]
        if not path.exists():
            continue
        image = Image.open(path).convert("RGB")
        x, y, w, h = to_absolute(item["bbox_rel"], item["width"], item["height"])
        if w < 8 or h < 8:
            continue
        by_class[item["label"]].append(image.crop((x, y, x + w, y + h)))

    started = time.perf_counter()
    stats: dict = {}
    for class_name, crops in sorted(by_class.items()):
        selected = crops[:per_class]
        if not selected:
            continue
        synthetic = [
            augment_exemplar(selected[index % len(selected)], rng, resolution_loss)
            for index in range(synthetic_per_class)
        ]
        degraded = [
            augment_exemplar(selected[index % len(selected)], rng, resolution_loss=1.0)
            for index in range(degraded_per_class)
        ]
        entry = gallery.register(class_name, selected, synthetic, degraded)
        stats[class_name] = {
            "exemplars": entry.exemplar_count,
            "synthetic": entry.synthetic_count,
            "degraded": entry.degraded_count,
        }

    if background_patches:
        patches = []
        source = background_pool if background_pool is not None else manifest["test"]
        pool = [t for t in source if (images_dir / t["file"]).exists()]
        attempts = 0
        while len(patches) < background_patches and attempts < background_patches * 20:
            attempts += 1
            item = rng.choice(pool)
            image = Image.open(images_dir / item["file"]).convert("RGB")
            boxes = [to_absolute(d["bbox_rel"], item["width"], item["height"]) for d in item["detections"]]
            side = rng.randint(40, max(60, min(image.size) // 3))
            if image.width - side < 1 or image.height - side < 1:
                continue
            x = rng.randint(0, image.width - side)
            y = rng.randint(0, image.height - side)
            candidate = (x, y, side, side)
            if all(iou(candidate, b) < 0.05 for b in boxes):
                patches.append(image.crop((x, y, x + side, y + side)))
        if patches:
            gallery.register_background(patches)
            stats["_background_prototypes"] = len(patches)

    stats["_onboarding_seconds_total"] = round(time.perf_counter() - started, 2)
    stats["_classes"] = len(by_class)
    stats["_class_names"] = sorted(by_class)
    return stats


def apply_rule(
    predictions: list[dict],
    text_threshold: float | None,
    min_final_score: float,
) -> list[dict]:
    """Правило оценки: итог = близость к эталону + уверенность детектора.

    Порог по тексту отбрасывает находки, далёкие от названия бренда; порог по
    итоговой оценке — слишком слабые находки. Правило зафиксировано заранее
    (см. config/constants.json) и не подбирается на test.
    """
    kept = []
    for prediction in predictions:
        text_score = prediction.get("text_score")
        if text_threshold is not None and text_score is not None and text_score < text_threshold:
            continue
        final = float(prediction["score"]) + float(prediction.get("objectness", 0.0))
        if final < min_final_score:
            continue
        updated = dict(prediction)
        updated["score"] = round(final, 4)
        updated["final_score"] = round(final, 4)
        kept.append(updated)
    return kept


def evaluate(predictions: list[dict], ground_truth: dict[str, list[dict]], iou_threshold: float) -> dict:
    """Жадное сопоставление по убыванию оценки; каждый эталонный объект закрывается один раз."""
    positives_by_class: dict[str, int] = defaultdict(int)
    for objects in ground_truth.values():
        for obj in objects:
            positives_by_class[obj["label"]] += 1

    matched: set[tuple[str, int]] = set()
    records: dict[str, list[tuple[float, bool]]] = defaultdict(list)
    true_positives = 0

    for prediction in sorted(predictions, key=lambda p: p["score"], reverse=True):
        objects = ground_truth.get(prediction["file"], [])
        best_index, best_overlap = -1, 0.0
        for index, obj in enumerate(objects):
            if obj["label"] != prediction["class_name"]:
                continue
            if (prediction["file"], index) in matched:
                continue
            overlap = iou(tuple(prediction["bbox"]), tuple(obj["bbox"]))
            if overlap > best_overlap:
                best_index, best_overlap = index, overlap

        is_tp = best_overlap >= iou_threshold
        if is_tp:
            matched.add((prediction["file"], best_index))
            true_positives += 1
        records[prediction["class_name"]].append((prediction["score"], is_tp))

    average_precisions = []
    for class_name, positives in positives_by_class.items():
        entries = sorted(records.get(class_name, []), key=lambda r: r[0], reverse=True)
        tp = fp = 0
        ap = 0.0
        previous_recall = 0.0
        for _, is_tp in entries:
            tp, fp = (tp + 1, fp) if is_tp else (tp, fp + 1)
            recall = tp / positives
            precision = tp / (tp + fp)
            ap += (recall - previous_recall) * precision
            previous_recall = recall
        average_precisions.append(ap)

    total_objects = sum(positives_by_class.values())
    precision = true_positives / len(predictions) if predictions else 0.0
    return {
        "mAP@0.5": round(sum(average_precisions) / len(average_precisions), 4) if average_precisions else 0.0,
        "precision": round(precision, 4),
        "recall": round(true_positives / total_objects, 4) if total_objects else 0.0,
        "FPR (1 - precision)": round(1 - precision, 4),
        "objects_total": total_objects,
        "predictions_total": len(predictions),
        "true_positives": true_positives,
    }
