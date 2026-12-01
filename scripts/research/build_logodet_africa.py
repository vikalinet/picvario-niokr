"""Поднабор LogoDet-3K только из африканских брендов.

В сыром LogoDet-3K африканские бренды есть, но в проектную выборку 48 брендов
они не входили, поэтому ни один прогон их не покрывал. Скрипт собирает
отдельный поднабор: 14 брендов, VOC-разметка, сплит по md5(путь), эталоны —
кропы из обучающей части.

    python scripts/research/build_logodet_africa.py
    python scripts/research/build_logodet_africa.py --out data/raw/logodet_africa
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "raw" / "logodet_3k" / "LogoDet-3K"

BRANDS = {
    "Food/Appletiser": "appletiser",
    "Food/Carling Black Label": "carling_black_label",
    "Food/Futurelife SmartFood": "futurelife_smartfood",
    "Food/nairobi java house": "nairobi_java_house",
    "Food/nandos": "nandos",
    "Food/panarotti's": "panarottis",
    "Food/pronutro": "pronutro",
    "Food/sasini": "sasini",
    "Necessities/Makro": "makro",
    "Necessities/Massmart": "massmart",
    "Others/Afriquia": "afriquia",
    "Others/Cresta": "cresta",
    "Others/mugg & bean": "mugg_bean",
    "Others/woolworths (south africa)": "woolworths_south_africa",
}
EXEMPLARS_PER_BRAND = 5


def parse_annotation(path: Path) -> tuple[int, int, list[dict]] | None:
    root = ET.parse(path).getroot()
    size = root.find("size")
    width = int(size.findtext("width"))
    height = int(size.findtext("height"))
    detections = []
    for obj in root.findall("object"):
        box = obj.find("bndbox")
        xmin, ymin = float(box.findtext("xmin")), float(box.findtext("ymin"))
        xmax, ymax = float(box.findtext("xmax")), float(box.findtext("ymax"))
        detections.append(
            {
                "bbox_rel": [
                    round(xmin / width, 5),
                    round(ymin / height, 5),
                    round((xmax - xmin) / width, 5),
                    round((ymax - ymin) / height, 5),
                ]
            }
        )
    if not detections:
        return None
    return width, height, detections


def is_test(relative: str) -> bool:
    return hashlib.md5(relative.encode("utf-8")).hexdigest()[0] in "13579bdf"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "raw" / "logodet_africa")
    args = parser.parse_args()

    images_dir = args.out / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    test, train_pool, exemplars = [], [], []
    counts: dict[str, dict] = {}
    for folder, label in BRANDS.items():
        directory = args.source / folder
        if not directory.exists():
            print(f"нет папки {directory} — пропуск")
            continue
        stats = {"images": 0, "test": 0, "train": 0, "objects": 0}
        brand_test, brand_train = [], []
        for xml_path in sorted(directory.glob("*.xml")):
            image_path = xml_path.with_suffix(".jpg")
            if not image_path.exists():
                continue
            parsed = parse_annotation(xml_path)
            if parsed is None:
                continue
            width, height, detections = parsed
            for detection in detections:
                detection["label"] = label
            relative = f"{folder}/{image_path.name}"
            name = f"{label}__{image_path.stem}.jpg"
            shutil.copy2(image_path, images_dir / name)
            item = {"file": name, "width": width, "height": height, "detections": detections}
            (brand_test if is_test(relative) else brand_train).append(item)
            stats["images"] += 1
            stats["objects"] += len(detections)
        if not brand_test and brand_train:
            brand_test.append(brand_train.pop())
        taken = 0
        for item in brand_train:
            if taken >= EXEMPLARS_PER_BRAND:
                break
            for detection in item["detections"][:1]:
                exemplars.append(
                    {
                        "file": item["file"],
                        "label": label,
                        "width": item["width"],
                        "height": item["height"],
                        "bbox_rel": detection["bbox_rel"],
                    }
                )
                taken += 1
                break
        test.extend(brand_test)
        train_pool.extend(brand_train)
        stats["test"] = len(brand_test)
        stats["train"] = len(brand_train)
        counts[label] = stats
        print(f"{label}: {stats}")

    manifest = {
        "dataset": "LogoDet-3K, только африканские бренды",
        "source": str(args.source),
        "brands": sorted(counts),
        "split": "md5(relative_path)[0] -> test",
        "test": test,
        "dev": [],
        "exemplars": exemplars,
        "counts": counts,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(
        f"\nИтого: брендов {len(counts)}, кадров {len(test) + len(train_pool)}, "
        f"test {len(test)}, эталонов {len(exemplars)}"
    )
    print(f"Манифест: {args.out / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
