"""L11 — деградация распознавания при росте галереи unseen-классов.

Галерея растёт от 47 брендов QMUL до 12 141 канонического логотипа OSLD,
запросы не меняются: те же 600 кадров QMUL. Так масштаб отделяется от сдвига
домена (товарные фото OSLD против сцен QMUL).

    python scripts/research/eval_gallery_scale.py \
        --manifest work/L01_known_vs_new/seed8/subset_manifest.json \
        --qmul-images data/raw/qmul_openlogo/JPEGImages \
        --osld-root data/raw/osld \
        --detector work/L01_known_vs_new/seed8/detector_new.pt \
        --encoder work/L01_known_vs_new/seed8/siglip_broad \
        --sizes 47 500 2000 12140 \
        --out experiments/logos/L11_gallery_scale/results/seed8/gallery_scale.json

Один проход детектора и кодировщика по кадрам, дальше меняется только галерея.
Текстовые признаки не подключаются: у классов OSLD нет описаний, и смешивать их
с текстом QMUL значило бы менять сразу два фактора.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "research"))

from experiment_helpers import expand_crop  # noqa: E402
from logo_service.detector.finetuned_proposals import FinetunedProposer  # noqa: E402
from logo_service.embedder.clip_gallery import ClipGallery  # noqa: E402
from logo_service.metrics import mean_ap  # noqa: E402

from brand_level import brand_base  # noqa: E402
from gallery_scale_utils import bootstrap_difference, parse_logo_brand, select_distractor_brands  # noqa: E402

EMBED_CHUNK = 512


def normalize(vectors: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(vectors, dim=-1)


def embed_images(encoder: ClipGallery, images: list[Image.Image]) -> torch.Tensor:
    chunks = [normalize(encoder.embed(images[start : start + EMBED_CHUNK])).cpu()
              for start in range(0, len(images), EMBED_CHUNK)]
    return torch.cat(chunks) if chunks else torch.empty(0)


def load_osld_logo(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--qmul-images", type=Path, required=True)
    parser.add_argument("--osld-root", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--encoder", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[47, 500, 2000, 12140])
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-area-fraction", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--bootstrap", type=int, default=1000, help="0 — без интервала")
    parser.add_argument("--limit-frames", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    test_items = manifest["test"][: args.limit_frames or None]

    detector = FinetunedProposer(str(args.detector))
    encoder = ClipGallery(model_id=str(args.encoder))

    qmul_crops: dict[str, list[Image.Image]] = defaultdict(list)
    for item in manifest["exemplars"]:
        name = brand_base(item["label"])
        width, height = item["width"], item["height"]
        with Image.open(args.qmul_images / item["file"]) as image:
            image = image.convert("RGB")
            bbox = (
                int(item["bbox_rel"][0] * width),
                int(item["bbox_rel"][1] * height),
                int(item["bbox_rel"][2] * width),
                int(item["bbox_rel"][3] * height),
            )
            qmul_crops[name].append(expand_crop(image, bbox, 0.0))
    qmul_brands = sorted(qmul_crops)
    qmul_images = [crop for brand in qmul_brands for crop in qmul_crops[brand]]
    qmul_labels = [brand for brand in qmul_brands for _ in qmul_crops[brand]]
    qmul_vectors = embed_images(encoder, qmul_images)
    print(f"Галерея QMUL: {len(qmul_brands)} брендов, {len(qmul_images)} эталонов")

    osld_images: dict[str, list[Path]] = defaultdict(list)
    for path in (args.osld_root / "logo-images").glob("*.jpg"):
        osld_images[parse_logo_brand(path.name)].append(path)
    for paths in osld_images.values():
        paths.sort()
    osld_brands = sorted(osld_images)
    print(f"OSLD: {len(osld_brands)} брендов")

    need = max(args.sizes) - len(qmul_brands)
    chosen = select_distractor_brands(osld_brands, set(qmul_brands), max(0, need), args.seed)
    osld_vectors = torch.empty(0)
    if chosen:
        started = time.time()
        vectors = []
        for start in range(0, len(chosen), EMBED_CHUNK):
            crops = [load_osld_logo(osld_images[brand][0]) for brand in chosen[start : start + EMBED_CHUNK]]
            vectors.append(embed_images(encoder, crops))
        osld_vectors = torch.cat(vectors)
        print(f"OSLD закодирован: {len(chosen)} логотипов за {time.time() - started:.1f} с")

    frame_predictions: dict[str, list[dict]] = {}
    started = time.time()
    for number, item in enumerate(test_items, start=1):
        with Image.open(args.qmul_images / item["file"]) as image:
            image = image.convert("RGB")
            proposals = detector.propose(
                image, top_k=args.top_k, max_area_fraction=args.max_area_fraction
            )
            if not proposals:
                frame_predictions[item["file"]] = []
                continue
            crops = [expand_crop(image, tuple(proposal.bbox), 0.0) for proposal in proposals]
            vectors = embed_images(encoder, crops)
            frame_predictions[item["file"]] = [
                {"bbox": list(proposal.bbox), "vector": vectors[index]}
                for index, proposal in enumerate(proposals)
            ]
        if number % 100 == 0:
            print(f"  кадров: {number}/{len(test_items)}")
    detection_seconds = time.time() - started

    truth = {
        item["file"]: [
            {
                "label": brand_base(detection["label"]),
                "bbox": [
                    int(detection["bbox_rel"][0] * item["width"]),
                    int(detection["bbox_rel"][1] * item["height"]),
                    int(detection["bbox_rel"][2] * item["width"]),
                    int(detection["bbox_rel"][3] * item["height"]),
                ],
            }
            for detection in item["detections"]
        ]
        for item in test_items
    }

    by_size: dict[str, dict] = {}
    all_predictions: dict[str, list[dict]] = {}
    for size in args.sizes:
        extra = max(0, size - len(qmul_brands))
        labels = qmul_labels + chosen[:extra]
        matrix = torch.cat([qmul_vectors, osld_vectors[:extra]]) if extra else qmul_vectors

        predictions: list[dict] = []
        started = time.time()
        for file, items in frame_predictions.items():
            if not items:
                continue
            frame_matrix = torch.stack([item["vector"] for item in items])
            similarities = frame_matrix @ matrix.T
            best = similarities.argmax(dim=1)
            for index, item in enumerate(items):
                class_index = int(best[index].item())
                predictions.append(
                    {
                        "file": file,
                        "bbox": item["bbox"],
                        "class_name": labels[class_index],
                        "score": round(float(similarities[index, class_index].item()), 6),
                    }
                )
        match_seconds = time.time() - started
        all_predictions[str(size)] = predictions
        by_size[str(size)] = {
            "brands": len(set(labels)),
            "mAP@0.5": round(mean_ap(predictions, truth, 0.5, "voc"), 4),
            "predictions": len(predictions),
            "findings_per_frame": round(len(predictions) / max(1, len(frame_predictions)), 3),
            "sec_per_image_detection_and_embedding": round(detection_seconds / max(1, len(frame_predictions)), 4),
            "sec_matching": round(match_seconds, 2),
        }
        print(f"  галерея {size}: mAP {by_size[str(size)]['mAP@0.5']}")

    summary = {
        "experiment": "L11_gallery_scale",
        "domain": "logos",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed,
        "frames": len(frame_predictions),
        "scenario": "new",
        "by_size": by_size,
        "note": "Запросы — одни и те же кадры QMUL; меняется только число брендов в галерее. "
        "Текстовые признаки не подключены; mAP@0,5 по брендам QMUL, классы OSLD — отвлекающие.",
    }

    if args.bootstrap > 0 and len(args.sizes) >= 2:
        first, last = str(args.sizes[0]), str(args.sizes[-1])
        if first in all_predictions and last in all_predictions:
            interval = bootstrap_difference(
                all_predictions[first], all_predictions[last], truth, samples=args.bootstrap, seed=args.seed
            )
            summary["bootstrap_first_vs_last"] = {
                "first_size": args.sizes[0],
                "last_size": args.sizes[-1],
                **interval,
            }
            print(
                f"  разница {args.sizes[0]} → {args.sizes[-1]}: {interval['mean']:+.4f} "
                f"[{interval['p2_5']:+.4f}; {interval['p97_5']:+.4f}]"
            )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# L11: масштаб галереи unseen-классов",
        "",
        "| Брендов в галерее | mAP@0,5 | Находок на кадр | с/кадр (детектор) |",
        "|---:|---:|---:|---:|",
    ]
    for size, row in by_size.items():
        lines.append(
            f"| {size} | {row['mAP@0.5']} | {row['findings_per_frame']} | "
            f"{row['sec_per_image_detection_and_embedding']} |"
        )
    if "bootstrap_first_vs_last" in summary:
        interval = summary["bootstrap_first_vs_last"]
        lines += [
            "",
            f"Разница {interval['first_size']} → {interval['last_size']}: "
            f"{interval['mean']:+.4f} mAP, 95 % интервал "
            f"[{interval['p2_5']:+.4f}; {interval['p97_5']:+.4f}].",
        ]
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Записано: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
