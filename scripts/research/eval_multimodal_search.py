"""L15: свободный мультимодальный поиск по архиву кадров.

Что измеряется. Дан текстовый запрос (описание внешнего вида, без названия
бренда). Нужно найти кадры, где этот бренд есть. Индекс — области-кандидаты
первой ступени (из кэша предложений), представления — выбранный кодировщик.
Ранжируются области; попадание засчитывается, если область перекрывает рамку
нужного бренда при IoU ≥ 0,5.

Базы сравнения:
* `visual` — те же запросы, но вместо текста пять визуальных эталонов бренда;
* `combined` — среднее стандартизованных оценок текста и эталонов;
* `random` — ожидаемое попадание при случайном ранжировании (для масштаба).

Запросы лежат в `data/search_queries.json` и написаны независимо от
`data/brand_descriptions.json`; пересечение формулировок считается и попадает
в сводку, чтобы утечку было видно, а не приходилось верить на слово.

    python scripts/research/eval_multimodal_search.py \\
        --proposals work/L04_text_signal/seed7/proposals_detector_new_k10_nall.json \\
        --encoder models/siglip_ft_itii \\
        --out experiments/logos/L15_multimodal_search
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from logo_service.embedder.clip_gallery import ClipGallery  # noqa: E402

QMUL = Path("data/raw/qmul_openlogo")
STOPWORDS = {
    "a", "an", "the", "on", "in", "of", "with", "and", "or", "above", "inside",
    "into", "at", "to", "for", "by", "as", "is", "are", "small", "large",
}


def brand_base(label: str) -> str:
    return re.sub(r"\d+$", "", label.split("_")[0])


def to_absolute(bbox_rel: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    x, y, w, h = bbox_rel
    return int(x * width), int(y * height), int(w * width), int(h * height)


def iou(first, second) -> float:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    intersection = (x1 - x0) * (y1 - y0)
    union = aw * ah + bw * bh - intersection
    return intersection / union if union else 0.0


def tokens(text: str) -> set[str]:
    return {word for word in re.findall(r"[a-z]+", text.lower()) if word not in STOPWORDS and len(word) > 2}


def overlap(query: str, description: str) -> float:
    left, right = tokens(query), tokens(description)
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def embed_crops(gallery: ClipGallery, crops: list[Image.Image], batch: int = 64) -> torch.Tensor:
    chunks = []
    for start in range(0, len(crops), batch):
        chunks.append(gallery.embed(crops[start : start + batch]))
    return torch.cat(chunks) if chunks else torch.zeros((0, 1))


def load_index(
    manifest: dict, proposals: dict, gallery: ClipGallery, limit: int, top_k: int
) -> tuple[torch.Tensor, list[dict], dict, dict, int]:
    """Представления всех предложений и истинные рамки по кадрам."""
    images_dir = QMUL / "JPEGImages"
    items = manifest["test"][:limit] if limit else manifest["test"]
    embeddings: list[torch.Tensor] = []
    regions: list[dict] = []
    truth: dict[str, list[tuple[int, int, int, int]]] = {}
    truth_brand: dict[str, list[str]] = {}
    missing = 0
    for item in items:
        file = item["file"]
        if file not in proposals:
            missing += 1
            continue
        boxes = [tuple(int(value) for value in box) for box, _score in proposals[file]]
        boxes = boxes[:top_k]
        if not boxes:
            continue
        image = Image.open(images_dir / file).convert("RGB")
        crops = [image.crop((x, y, x + w, y + h)) for x, y, w, h in boxes]
        embeddings.append(embed_crops(gallery, crops))
        for box in boxes:
            regions.append({"file": file, "bbox": box})
        truth[file] = [to_absolute(det["bbox_rel"], item["width"], item["height"]) for det in item["detections"]]
        truth_brand[file] = [brand_base(det["label"]) for det in item["detections"]]
    return torch.cat(embeddings), regions, truth, truth_brand, missing


def exemplar_bank(manifest: dict, gallery: ClipGallery) -> dict[str, torch.Tensor]:
    images_dir = QMUL / "JPEGImages"
    by_brand: dict[str, list[Image.Image]] = defaultdict(list)
    for item in manifest["exemplars"]:
        image = Image.open(images_dir / item["file"]).convert("RGB")
        x, y, w, h = to_absolute(item["bbox_rel"], item["width"], item["height"])
        by_brand[brand_base(item["label"])].append(image.crop((x, y, x + w, y + h)))
    return {brand: embed_crops(gallery, crops) for brand, crops in by_brand.items()}


def evaluate_query(
    scores: torch.Tensor,
    regions: list[dict],
    truth: dict,
    truth_brand: dict,
    brand: str,
    top_frame: int = 10,
) -> dict:
    order = torch.argsort(scores, descending=True).tolist()
    hits = []
    for index in order:
        region = regions[index]
        file = region["file"]
        hit = any(
            label == brand and iou(region["bbox"], box) >= 0.5
            for box, label in zip(truth.get(file, []), truth_brand.get(file, []), strict=False)
        )
        hits.append(hit)

    def first_hit(limit: int) -> int | None:
        for rank, hit in enumerate(hits[:limit], start=1):
            if hit:
                return rank
        return None

    frames = []
    for index in order:
        file = regions[index]["file"]
        if file not in frames:
            frames.append(file)
    frame_hit = any(
        label == brand
        for file in frames[:top_frame]
        for label in truth_brand.get(file, [])
    )
    rank = first_hit(10)
    return {
        "region_recall@10": 1.0 if first_hit(10) else 0.0,
        "region_recall@50": 1.0 if first_hit(50) else 0.0,
        "frame_recall@10": 1.0 if frame_hit else 0.0,
        "mrr@10": 1.0 / rank if rank else 0.0,
        "first_hit_rank": rank,
    }


def aggregate(rows: list[dict]) -> dict:
    keys = ("region_recall@10", "region_recall@50", "frame_recall@10", "mrr@10")
    return {key: round(sum(row[key] for row in rows) / len(rows), 4) for key in keys} if rows else {}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=QMUL / "subset_manifest.json")
    parser.add_argument("--proposals", type=Path, required=True)
    parser.add_argument("--queries", type=Path, default=ROOT / "data" / "search_queries.json")
    parser.add_argument("--encoder", default="models/siglip_ft_itii")
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int, default=0, help="ограничить число кадров (smoke)")
    parser.add_argument("--top-k", type=int, default=10, help="предложений на кадр из кэша")
    parser.add_argument("--top-frame", type=int, default=10)
    parser.add_argument("--out", type=Path, default=ROOT / "experiments" / "logos" / "L15_multimodal_search")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    proposals_all = json.loads(args.proposals.read_text(encoding="utf-8"))
    query_doc = json.loads(args.queries.read_text(encoding="utf-8"))
    descriptions = json.loads((ROOT / "data" / "brand_descriptions.json").read_text(encoding="utf-8"))["brands"]

    gallery = ClipGallery(args.encoder, device=args.device)
    print(f"Кодировщик: {args.encoder}; кадров: {len(manifest['test'])}")
    embeddings, regions, truth, truth_brand, missing = load_index(
        manifest, proposals_all, gallery, args.limit, args.top_k
    )
    print(f"Областей: {len(regions)}, без предложений: {missing}")

    bank = exemplar_bank(manifest, gallery)
    print(f"Брендов с эталонами: {len(bank)}")

    rows = []
    overlaps = []
    skipped = []
    for query in query_doc["queries"]:
        brand = query["brand"]
        if brand not in bank:
            skipped.append({"id": query["id"], "reason": f"нет эталонов для {brand}"})
            continue
        text = gallery.embed_text([query["text"]])[0]
        text_scores = embeddings @ text
        visual_scores = (embeddings @ bank[brand].T).max(dim=1).values
        combined = 0.5 * _standardize(text_scores) + 0.5 * _standardize(visual_scores)
        record = {
            "id": query["id"],
            "brand": brand,
            "type": query["type"],
            "text": query["text"],
        }
        for name, scores in (("text", text_scores), ("visual", visual_scores), ("combined", combined)):
            record[name] = evaluate_query(scores, regions, truth, truth_brand, brand, args.top_frame)
        if query["type"] == "visual" and brand in descriptions:
            overlaps.append(overlap(query["text"], descriptions[brand]["description"]))
        rows.append(record)

    groups = {
        "visual": [row for row in rows if row["type"] == "visual"],
        "name": [row for row in rows if row["type"] == "name"],
    }
    frames_with_brand = {
        brand: sum(1 for labels in truth_brand.values() if brand in labels) for brand in {row["brand"] for row in rows}
    }
    total_frames = len(truth)
    random_recall = {
        brand: round(min(1.0, args.top_frame * count / total_frames), 4) if total_frames else 0.0
        for brand, count in frames_with_brand.items()
    }
    summary = {
        "experiment": "L15_multimodal_search",
        "domain": "logos",
        "encoder": str(args.encoder),
        "frames": total_frames,
        "regions": len(regions),
        "queries": len(rows),
        "top_frame": args.top_frame,
        "by_group": {
            name: {
                "queries": len(group),
                "text": aggregate([row["text"] for row in group]),
                "visual": aggregate([row["visual"] for row in group]),
                "combined": aggregate([row["combined"] for row in group]),
                "random_frame_recall@10": round(
                    sum(random_recall[row["brand"]] for row in group) / len(group), 4
                ) if group else 0.0,
            }
            for name, group in groups.items()
        },
        "query_overlap": {
            "mean": round(sum(overlaps) / len(overlaps), 3) if overlaps else 0.0,
            "max": round(max(overlaps), 3) if overlaps else 0.0,
        },
        "skipped_queries": skipped,
        "rows": rows,
        "note": (
            "Попадание — область перекрывает рамку нужного бренда при IoU≥0,5. "
            "Потолок ограничен полнотой предложений первой ступени."
        ),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.out / "search.md").write_text(render(summary), encoding="utf-8")
    print(render(summary))
    return 0


def _standardize(values: torch.Tensor) -> torch.Tensor:
    return (values - values.mean()) / (values.std() + 1e-6)


def render(summary: dict) -> str:
    lines = [
        "# L15: свободный мультимодальный поиск",
        "",
        f"Кадров {summary['frames']}, областей {summary['regions']}, запросов {summary['queries']}.",
        f"Кодировщик: `{summary['encoder']}`. Попадание — IoU ≥ 0,5 с рамкой нужного бренда.",
        "",
        "| Группа | Метод | Recall@10 областей | Recall@50 областей | Recall@10 кадров | MRR@10 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for name, group in summary["by_group"].items():
        title = "описание" if name == "visual" else "название"
        for method in ("text", "visual", "combined"):
            metrics = group[method]
            lines.append(
                f"| {title} | {method} | {metrics['region_recall@10']:.3f} | {metrics['region_recall@50']:.3f} | "
                f"{metrics['frame_recall@10']:.3f} | {metrics['mrr@10']:.3f} |".replace(".", ",")
            )
        lines.append(
            f"| {title} | random (кадры) | — | — | {group['random_frame_recall@10']:.3f} | — |".replace(".", ",")
        )
    lines.extend(
        [
            "",
            f"Пересечение формулировок запросов с описаниями брендов: среднее {summary['query_overlap']['mean']}, "
            f"максимум {summary['query_overlap']['max']} (Jaccard по значимым словам).",
            "",
            "Потолок ограничен полнотой предложений первой ступени: если бренд не попал в предложения, поиск его не найдёт.",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
