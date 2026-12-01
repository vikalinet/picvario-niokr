"""Кривая FPR в двух толкованиях по сохранённым предсказаниям.

    python scripts/research/fpr_curve.py \
        --positives results/predictions_ops_a0.9_pos_raw.json \
        --negatives results/predictions_ops_a0.9_neg_raw.json \
        --truth results/truth_ops_a0.9_pos_raw.json \
        --negative-images data/raw/negatives_fpr/picsum \
        --out results/fpr_curve.json

На входе — находки ДО порога (min_final_score 0,0). Иначе кривая начинается
с уже отсечённой точки и показывает только хвост.

Считается один проход: предсказания сортируются по убыванию оценки и жадно
сопоставляются с эталонами (каждый эталон закрывается один раз, как в
scripts/experiment_helpers.evaluate). Поэтому метрики для порога t — это
метрики префикса находок с оценкой >= t, без повторного пересчёта.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from logo_service.metrics import iou  # noqa: E402

TARGET = 0.02
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def build_nodes(
    positives: list[dict],
    truth: dict[str, list[dict]],
    negatives: list[dict],
    negative_images: int,
    iou_threshold: float,
) -> list[dict]:
    """Полная кривая: по узлу на находку, оценки по убыванию."""
    positives_by_class: dict[str, int] = defaultdict(int)
    for objects in truth.values():
        for obj in objects:
            positives_by_class[obj["label"]] += 1
    total_objects = sum(positives_by_class.values())

    negative_queue = sorted(negatives, key=lambda p: float(p["score"]), reverse=True)
    seen: set[str] = set()
    flagged = 0
    pointer = 0

    matched: set[tuple[str, int]] = set()
    tp = fp = 0
    nodes = []
    for prediction in sorted(positives, key=lambda p: float(p["score"]), reverse=True):
        threshold = float(prediction["score"])
        while pointer < len(negative_queue) and float(negative_queue[pointer]["score"]) >= threshold:
            name = negative_queue[pointer]["file"]
            if name not in seen:
                seen.add(name)
                flagged += 1
            pointer += 1

        objects = truth.get(prediction["file"], [])
        best_index, best_overlap = -1, 0.0
        for index, obj in enumerate(objects):
            if obj["label"] != prediction["class_name"]:
                continue
            if (prediction["file"], index) in matched:
                continue
            overlap = iou(tuple(prediction["bbox"]), tuple(obj["bbox"]))
            if overlap > best_overlap:
                best_index, best_overlap = index, overlap

        if best_index >= 0 and best_overlap >= iou_threshold:
            matched.add((prediction["file"], best_index))
            tp += 1
        else:
            fp += 1

        nodes.append(
            {
                "threshold": threshold,
                "recall": tp / total_objects if total_objects else 0.0,
                "precision": tp / (tp + fp) if tp + fp else 0.0,
                "FPR_1_minus_precision": 1 - tp / (tp + fp) if tp + fp else 0.0,
                "FPR_photo": flagged / negative_images if negative_images else 0.0,
                "images_with_predictions": flagged,
            }
        )
    return nodes


def sample(nodes: list[dict], limit: int = 200) -> list[dict]:
    if len(nodes) <= limit:
        return list(nodes)
    step = (len(nodes) - 1) / (limit - 1)
    return [nodes[round(index * step)] for index in range(limit)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positives", type=Path, required=True)
    parser.add_argument("--negatives", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument("--negative-images", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()

    positives = json.loads(args.positives.read_text(encoding="utf-8"))
    negatives = json.loads(args.negatives.read_text(encoding="utf-8"))
    truth = json.loads(args.truth.read_text(encoding="utf-8"))
    negative_files = {
        path.name for path in args.negative_images.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    }

    nodes = build_nodes(positives, truth, negatives, len(negative_files), args.iou)

    def first_reaching(key: str):
        reaching = [n for n in nodes if n[key] <= TARGET and n["recall"] > 0]
        return max(reaching, key=lambda n: n["threshold"]) if reaching else None

    def as_point(node: dict) -> dict:
        return {key: (round(value, 4) if isinstance(value, float) else value) for key, value in node.items()}

    summary = {
        "negative_images": len(negative_files),
        "iou": args.iou,
        "positive_objects": sum(len(objects) for objects in truth.values()),
        "points": [as_point(node) for node in sample(nodes)],
        "first_photo_fpr_le_2pct": as_point(first_reaching("FPR_photo")) if first_reaching("FPR_photo") else None,
        "first_precision_fpr_le_2pct": as_point(first_reaching("FPR_1_minus_precision"))
        if first_reaching("FPR_1_minus_precision")
        else None,
        "note": "Порог — итоговая оценка после правила; отрицательные кадры — picsum. "
        "FPR_photo — доля чистых фото с находкой, FPR_1_minus_precision — 1 − precision на кадрах с логотипами.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# FPR-кривая",
        "",
        f"Отрицательных кадров: {len(negative_files)}; эталонных объектов: {summary['positive_objects']}; IoU {args.iou}.",
        "",
        "| Порог | Recall | Precision | FPR 1−P | FPR фото |",
        "|---:|---:|---:|---:|---:|",
    ]
    for point in summary["points"]:
        lines.append(
            f"| {point['threshold']:.4f} | {point['recall']:.4f} | {point['precision']:.4f} | "
            f"{point['FPR_1_minus_precision']:.4f} | {point['FPR_photo']:.4f} |"
        )
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Кривая: {args.out}, узлов: {len(nodes)}")
    for key in ("first_photo_fpr_le_2pct", "first_precision_fpr_le_2pct"):
        item = summary[key]
        if item:
            print(
                f"  {key}: порог {item['threshold']:.4f}, recall {item['recall']:.4f}, "
                f"precision {item['precision']:.4f}"
            )
        else:
            print(f"  {key}: не достигнуто")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
