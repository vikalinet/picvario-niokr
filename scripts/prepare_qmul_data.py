"""Подготовка данных QMUL-OpenLogo: samples.json и subset_manifest.json.

Официальная загрузка QMUL-OpenLogo (qmul-openlogo.github.io) отдаёт аннотации
в формате PASCAL VOC. Скрипт превращает их в два файла, которые ожидают
остальные скрипты репозитория:

- ``samples.json`` — по записи на кадр: размеры, размеченные объекты, метка
  train/test;
- ``subset_manifest.json`` — кадры оценки и эталоны, нарезанные из train.

Протокол ``QMUL-P`` (см. docs/PROTOCOL.md) задаётся явно:

- набор брендов зачёта — 48 брендов из ``data/brand_descriptions.json``
  (47 базовых имён: ``heineken`` и ``heineken_text`` — один бренд);
  сопоставление по базовому имени, варианты написания (``adidas_text``,
  ``adidas1``) считаются тем же брендом;
- кадры оценки — те, где все размеченные логотипы принадлежат набору зачёта;
  из них ``eval_size`` кадров, выбранных сидом;
- эталоны — из кадров train, не попавших в оценку, по возможности с кадров
  с одним логотипом;
- train — все остальные кадры набора.

Без ``--brand-set`` поведение прежнее: случайная выборка из всех кадров.

    python scripts/prepare_qmul_data.py --qmul-root data/raw/qmul_openlogo \\
        --split-mode finetune --brand-set data/brand_descriptions.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BRAND_SET = ROOT / "data" / "brand_descriptions.json"


def brand_base(label: str) -> str:
    """Базовое имя бренда: «adidas_text» и «adidas1» — это «adidas»."""
    return re.sub(r"\d+$", "", label.split("_")[0])


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_annotation(xml_path: Path) -> dict:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    width = int(size.findtext("width"))
    height = int(size.findtext("height"))
    detections = []
    for obj in root.findall("object"):
        label = obj.findtext("name").strip()
        box = obj.find("bndbox")
        xmin, ymin = float(box.findtext("xmin")), float(box.findtext("ymin"))
        xmax, ymax = float(box.findtext("xmax")), float(box.findtext("ymax"))
        detections.append(
            {
                "label": label,
                "bounding_box": [
                    max(0.0, xmin / width),
                    max(0.0, ymin / height),
                    min(1.0, (xmax - xmin) / width),
                    min(1.0, (ymax - ymin) / height),
                ],
            }
        )
    return {"width": width, "height": height, "detections": detections}


def load_brand_set(path: Path) -> set[str]:
    """Набор брендов зачёта: базовые имена."""
    document = json.loads(path.read_text(encoding="utf-8"))
    brands = document.get("brands", document)
    if isinstance(brands, dict):
        brands = list(brands)
    return {brand_base(str(name)) for name in brands}


def build_samples(root: Path, split_mode: str, eval_size: int, seed: int, brand_set: set[str] | None):
    """Два режима разбиения:

    - "protocol": train = официальный train (1 280), test = supervised +
      unsupervised test. Соответствует опубликованному протоколу открытого
      распознавания.
    - "finetune": train = всё, кроме eval_size кадров оценки. Если задан набор
      брендов, в оценку идут только кадры с этими брендами, и выборка
      составляется из них — иначе кадров с брендами зачёта могло бы не хватить.
    """
    imagesets = root / "ImageSets" / "supplyment_imageset"
    all_ids = read_ids(imagesets / "all_27083.txt")

    samples = []
    for sample_id in all_ids:
        xml_path = root / "Annotations" / f"{sample_id}.xml"
        jpg_path = root / "JPEGImages" / f"{sample_id}.jpg"
        if not xml_path.exists() or not jpg_path.exists():
            continue
        parsed = parse_annotation(xml_path)
        if not parsed["detections"]:
            continue
        samples.append(
            {
                "filepath": f"{sample_id}.jpg",
                "split": "train",
                "width": parsed["width"],
                "height": parsed["height"],
                "logo_classes": sorted({d["label"] for d in parsed["detections"]}),
                "num_logos": len(parsed["detections"]),
                "ground_truth": {"detections": parsed["detections"]},
            }
        )

    if split_mode == "protocol":
        test_ids = set(read_ids(imagesets / "supervised_cls_test_10191.txt")) | set(
            read_ids(imagesets / "unsupervised_cls_test_15616.txt")
        )
        for sample in samples:
            if Path(sample["filepath"]).stem in test_ids:
                sample["split"] = "test"
        return {"samples": samples}

    rng = random.Random(seed)
    if brand_set:
        candidates = [
            sample
            for sample in samples
            if {brand_base(label) for label in sample["logo_classes"]} <= brand_set
        ]
    else:
        candidates = list(samples)
    rng.shuffle(candidates)
    for sample in candidates[:eval_size]:
        sample["split"] = "test"
    return {"samples": samples}


def build_subset_manifest(
    samples_doc: dict, test_limit: int, exemplars_per_class: int, seed: int, dev_size: int = 0
):
    """Кадры оценки, эталоны и dev-выборка.

    Эталоны берутся из train и по возможности с кадров, где логотип один:
    эталон с чистого кадра ближе к тому, что оператор приносит при регистрации.
    Эталоны привязаны к базовому имени бренда, поэтому варианты написания
    (``adidas`` и ``adidas_text``) не разводятся по разным классам.

    Dev — ``dev_size`` кадров из train, не пересекающихся с кадрами, из которых
    нарезаны эталоны (docs/PROTOCOL.md §2.1): на нём подбираются пороги, веса
    текста и ``max_area_fraction``, тогда как test остаётся закрытым до
    ``frozen``. Dev выбирается отдельным генератором и после эталонов, поэтому
    состав оценки и эталонов от появления dev не меняется: хэши выборки
    (data/manifests/qmul_p.json) и снимки кода остаются прежними.
    """
    samples = samples_doc["samples"]
    test = [s for s in samples if s["split"] == "test"]
    train = [s for s in samples if s["split"] == "train"]

    rng = random.Random(seed)
    if test_limit and len(test) > test_limit:
        rng.shuffle(test)
        test = test[:test_limit]

    classes = sorted({brand_base(c) for s in test for c in s["logo_classes"]})
    candidates: dict[str, list[dict]] = {}
    for sample in train:
        for detection in sample["ground_truth"]["detections"]:
            base = brand_base(detection["label"])
            if base not in classes:
                continue
            candidates.setdefault(base, []).append(
                {
                    "file": Path(sample["filepath"]).name,
                    "label": detection["label"],
                    "width": sample["width"],
                    "height": sample["height"],
                    "bbox_rel": detection["bounding_box"],
                    "single": sample["num_logos"] == 1,
                }
            )

    exemplars = []
    for base in classes:
        pool = candidates.get(base, [])
        single = [item for item in pool if item["single"]]
        other = [item for item in pool if not item["single"]]
        rng.shuffle(single)
        rng.shuffle(other)
        chosen = (single + other)[:exemplars_per_class]
        for item in chosen:
            exemplars.append({key: value for key, value in item.items() if key != "single"})

    test = [
        {
            "file": Path(s["filepath"]).name,
            "width": s["width"],
            "height": s["height"],
            "detections": [
                {"label": d["label"], "bbox_rel": d["bounding_box"]}
                for d in s["ground_truth"]["detections"]
            ],
        }
        for s in test
    ]

    dev = []
    if dev_size:
        exemplar_files = {item["file"] for item in exemplars}
        test_files = {item["file"] for item in test}
        class_bases = set(classes)
        dev_pool = [
            s
            for s in train
            if Path(s["filepath"]).name not in exemplar_files
            and Path(s["filepath"]).name not in test_files
            and {brand_base(label) for label in s["logo_classes"]} <= class_bases
        ]
        random.Random(seed).shuffle(dev_pool)
        dev = [
            {
                "file": Path(s["filepath"]).name,
                "width": s["width"],
                "height": s["height"],
                "detections": [
                    {"label": d["label"], "bbox_rel": d["bounding_box"]}
                    for d in s["ground_truth"]["detections"]
                ],
            }
            for s in dev_pool[:dev_size]
        ]

    return {
        "test": test,
        "exemplars": exemplars,
        "dev": dev,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qmul-root", type=Path, required=True, help="data/raw/qmul_openlogo")
    parser.add_argument("--out", type=Path, default=None, help="по умолчанию --qmul-root")
    parser.add_argument(
        "--split-mode", choices=["protocol", "finetune"], default="finetune",
        help="protocol = официальный split (сверка с публикациями); "
        "finetune = обучение на большей части, оценка на отложенных кадрах",
    )
    parser.add_argument("--eval-size", type=int, default=600, help="finetune: размер выборки оценки")
    parser.add_argument("--test-limit", type=int, default=0, help="0 — без прореживания")
    parser.add_argument("--exemplars", type=int, default=3)
    parser.add_argument(
        "--dev-size",
        type=int,
        default=0,
        help="кадров dev из train для подбора порогов (docs/PROTOCOL.md §2.1); 0 — не строить",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--brand-set",
        type=Path,
        default=None,
        help="файл со списком брендов зачёта (data/brand_descriptions.json); "
        "в оценку идут только кадры с этими брендами",
    )
    args = parser.parse_args()

    out = args.out or args.qmul_root
    out.mkdir(parents=True, exist_ok=True)

    brand_set = load_brand_set(args.brand_set) if args.brand_set else None
    if brand_set:
        print(f"Набор брендов зачёта: {len(brand_set)}")

    print(f"Разбор аннотаций VOC (режим: {args.split_mode})...")
    samples_doc = build_samples(args.qmul_root, args.split_mode, args.eval_size, args.seed, brand_set)
    train_n = sum(1 for s in samples_doc["samples"] if s["split"] == "train")
    test_n = sum(1 for s in samples_doc["samples"] if s["split"] == "test")
    print(f"  записей: {len(samples_doc['samples'])} (train {train_n}, test {test_n})")
    (out / "samples.json").write_text(json.dumps(samples_doc, ensure_ascii=False), encoding="utf-8")

    print("Построение манифеста выборки...")
    manifest = build_subset_manifest(samples_doc, args.test_limit, args.exemplars, args.seed, args.dev_size)
    print(
        f"  кадров оценки: {len(manifest['test'])}, кадров с эталонами: {len(manifest['exemplars'])}, "
        f"dev: {len(manifest['dev'])}"
    )
    (out / "subset_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"Готово: {out}/samples.json, {out}/subset_manifest.json")


if __name__ == "__main__":
    main()
