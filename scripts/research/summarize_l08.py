"""Сводка L08: FPR в двух толкованиях, max_area и скорость."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from brand_level import metrics_for_run  # noqa: E402
from common import now_iso, read_json, write_json  # noqa: E402

PATTERN = re.compile(r"summary_ops_a([0-9.]+)_(pos|neg)\.json$")


def curve_block(path: Path) -> dict:
    """Точки кривой FPR, важные для приёмки: границы обоих толкований."""
    curve = read_json(path)
    points = curve.get("points") or []
    photo_ok = [point for point in points if point["FPR_photo"] <= 0.02]
    precision_ok = [point for point in points if point["FPR_1_minus_precision"] <= 0.02]

    def nearest(target: float):
        return min(points, key=lambda point: abs(point["threshold"] - target)) if points else None

    return {
        "negative_images": curve.get("negative_images"),
        "positive_objects": curve.get("positive_objects"),
        "max_recall_at_photo_le_2pct": max(photo_ok, key=lambda point: point["recall"]) if photo_ok else None,
        "max_recall_at_1_minus_precision_le_2pct": max(precision_ok, key=lambda point: point["recall"])
        if precision_ok
        else None,
        "t130": nearest(1.30),
        "t150": nearest(1.50),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", type=Path, required=True)
    args = parser.parse_args()

    by_area: dict[str, dict] = {}
    runs = args.exp / "results"
    for path in sorted(runs.glob("summary_ops_a*.json")):
        match = PATTERN.search(path.name)
        if not match:
            continue
        area, kind = match.group(1), match.group(2)
        data = read_json(path)
        block = by_area.setdefault(area, {})
        if kind == "pos":
            block["positive"] = {
                "run_id": path.stem.removeprefix("summary_"),
                "mAP@0.5": data.get("mAP@0.5 (VOC)"),
                "mAP_brands": metrics_for_run(runs, path.stem.removeprefix("summary_")).get("mAP@0.5 (VOC)"),
                "precision": data.get("precision"),
                "recall": data.get("recall"),
                "FPR_1_minus_precision": round(1 - float(data.get("precision") or 0), 4),
                "sec_per_image": data.get("sec_per_image"),
                "images": data.get("images"),
            }
        else:
            block["negative"] = {
                "run_id": path.stem.removeprefix("summary_"),
                "FPR_photo": data.get("FPR_photo"),
                "images": data.get("test_images"),
                "images_with_predictions": data.get("images_with_predictions"),
            }

    summary = {
        "experiment": args.exp.name,
        "domain": "logos",
        "created_at": now_iso(),
        "primary_metric": "FPR_photo",
        "by_area": by_area,
        "note": "FPR_1_minus_precision — на QMUL; FPR_photo — доля чистых фото с находкой.",
    }

    for key, name in (("fpr_curve", "fpr_curve.json"), ("fpr_curve_seed8", "fpr8_curve.json")):
        path = runs / name
        if path.exists():
            summary[key] = curve_block(path)
    write_json(args.exp / "summary.json", summary)

    lines = [
        "# L08: FPR, max_area, скорость",
        "",
        "| max_area | mAP (бренды) | Precision | FPR = 1 − P | FPR фото | с/кадр |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for area, block in sorted(by_area.items()):
        pos = block.get("positive", {})
        neg = block.get("negative", {})
        lines.append(
            f"| {area} | {pos.get('mAP_brands', '—')} | {pos.get('precision', '—')} | "
            f"{pos.get('FPR_1_minus_precision', '—')} | {neg.get('FPR_photo', '—')} | "
            f"{pos.get('sec_per_image', '—')} |"
        )
    lines.append("")
    (args.exp / "l08.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Сводка: {args.exp / 'summary.json'}")
    for area, block in sorted(by_area.items()):
        print(f"  max_area={area}: FPR_photo={block.get('negative', {}).get('FPR_photo')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
