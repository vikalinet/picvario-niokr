"""Сверка конвейера с целью ТЗ на наборах, которых он не видел при обучении.

Цель ТЗ: распознавание логотипов и символов на полевых данных — mAP@0,5 ≥ 0,78,
FPR ≤ 2 %, настройка класса по 1–5 эталонам. Числа 10–12.10 получены на
QMUL-OpenLogo, то есть на наборе, на котором дообучены и детектор, и кодировщик
(`docs/metodika_izmereniya.md`, п. 5.3, 9). Здесь тот же конвейер в той же
постановке прогоняется на чужих наборах: так видно, что переносится, а что
держится только на знакомых данных.

Наборы:

- **FlickrLogos-47** — 1402 тестовых кадра, 47 классов, рамки в `.gt_data.txt`
  (`x1 y1 x2 y2 class_id dummy mask difficult truncated`). Объекты с флагом
  difficult исключаются — так предписывает README набора. FlickrLogos-32 для
  детекционных метрик не годится: там класс на кадр, без рамок.
  Свои кадры без логотипов (`train/no-logo`, 3000 шт.) дают FPR на «чистых»
  снимках того же набора.
- **LogoDet-3K** — 48 брендов из 3000, бренд = имя папки, рамки — VOC XML.
  Кадры делятся на обучение/тест по хэшу пути (не по порядку файлов), поэтому
  разбиение не зависит от сида и не меняется между прогонами.
- **QMUL-OpenLogo** — контроль постановки: те же 600 кадров, что в замерах
  08–12.10 (кадры добычи негативов исключаются). Если на нём не воспроизводятся
  прежние числа, значит расходится не набор, а расчёт.

Эталоны берутся только из обучающей части набора; тест в регистрацию не попадает.

Метрики — те же, что в `scripts/run_experiment_real.py` (`logo_service.metrics`),
плюс:

- правило оценки, зафиксированное 08.10 (близость + 1 × уверенность детектора,
  текст ≥ 0,06), — в нём и получена цель 0,78; считается и «как есть», и по правилу;
- FPR в двух толкованиях (`docs/metodika_izmereniya.md`, п. 4.8): доля ложных
  среди находок (1 − precision) и доля кадров без логотипов, на которых что-то
  нашлось;
- разбивка брендов на знакомые и новые по списку брендов QMUL-OpenLogo — детектор
  обучался на нём, поэтому «новые» и есть честная проверка переноса.

    python scripts/exp/external_datasets_eval.py --dataset flickr47 --exemplars 3 \\
        --tag flickr47_ens_k3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "research"))
sys.path.insert(0, str(ROOT / "src"))

from apply_fixed_rule import apply_rule  # noqa: E402
from run_experiment_real import brand_text_vector, evaluate, expand_crop, to_absolute  # noqa: E402

DEFAULT_MAX_AREA_FRACTION = 0.9
from logo_service.embedder.clip_gallery import BACKGROUND_CLASS, ClipGallery  # noqa: E402
from logo_service.metrics import extended  # noqa: E402
from logo_service.presets import load_presets  # noqa: E402
from logo_service.synth.generator import augment_exemplar  # noqa: E402

RAW = ROOT / "data" / "raw"
RESULTS = Path(os.environ.get("LOGO_RESULTS_DIR") or ROOT / "data" / "results")
MIN_EXEMPLAR_SIDE = 8
TARGET_MAP = 0.78
TARGET_FPR = 0.02




def read_flickr_classes(base: Path) -> dict[int, str]:
    """className2ClassID.txt: «adidas_symbol<TAB>1». Разделитель — таб, но
    пробел тоже принимаем: файл маленький, а падать из-за него незачем."""
    mapping = {}
    for line in (base / "className2ClassID.txt").read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[-1].isdigit():
            mapping[int(parts[-1])] = " ".join(parts[:-1])
    return mapping


def load_flickr47(root: Path) -> tuple[list[dict], list[dict], list[Path]]:
    """(объекты обучения, кадры теста, кадры без логотипов).

    Кадр обучения: {file, image_path, label, bbox}; кадр теста: {file, image_path,
    objects}. Рамки — x, y, ширина, высота в пикселях.
    """
    base = root / "flickrlogos_32" / "FlickrLogos_47"
    names = read_flickr_classes(base)

    def read_split(split: str) -> list[dict]:
        items = []
        for rel in (base / split / "filelist.txt").read_text(encoding="utf-8").split():
            rel = rel.removeprefix("./")
            image_path = base / split / rel
            gt_path = image_path.with_suffix(".gt_data.txt")
            objects = []
            if gt_path.exists():
                for line in gt_path.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    x1, y1, x2, y2 = (int(v) for v in parts[:4])
                    label = names.get(int(parts[4]))
                    difficult = len(parts) > 7 and parts[7] == "1"
                    if difficult or label is None or x2 <= x1 or y2 <= y1:
                        continue
                    objects.append({"label": label, "bbox": [x1, y1, x2 - x1, y2 - y1]})
            items.append({"file": f"{split}/{rel}", "image_path": image_path, "objects": objects})
        return items

    train = [
        {"file": item["file"], "image_path": item["image_path"], **obj}
        for item in read_split("train")
        for obj in item["objects"]
    ]
    negatives = sorted((base / "train" / "no-logo").glob("*.png"))
    return train, read_split("test"), negatives


def _image_for(xml_path: Path) -> Path | None:
    for suffix in (".jpg", ".JPG", ".png", ".jpeg"):
        candidate = xml_path.with_suffix(suffix)
        if candidate.exists():
            return candidate
    return None


def _coord(box: ET.Element, tag: str) -> float:
    """Координата VOC. Пустое или битое значение даёт 0 — рамка отсеется ниже."""
    value = box.findtext(tag)
    try:
        return float(value) if value is not None else 0.0
    except ValueError:
        return 0.0


def parse_voc(xml_path: Path, brand: str) -> tuple[Path | None, list[dict]]:
    """Объекты одного бренда из VOC XML. В LogoDet-3K в файле изредка встречаются
    объекты другого бренда (23 из 400 просмотренных): их не берём — иначе бренд
    папки смешивался бы с чужим."""
    root = ET.parse(xml_path).getroot()
    objects = []
    for obj in root.findall("object"):
        label = (obj.findtext("name") or "").strip()
        if label != brand:
            continue
        box = obj.find("bndbox")
        if box is None:
            continue
        x1, y1, x2, y2 = (_coord(box, tag) for tag in ("xmin", "ymin", "xmax", "ymax"))
        if x2 > x1 and y2 > y1:
            objects.append({"label": label, "bbox": [x1, y1, x2 - x1, y2 - y1]})
    return _image_for(xml_path), objects


def is_test_frame(rel_path: str) -> bool:
    """Разбиение по хэшу пути внутри набора: не зависит ни от порядка обхода, ни от
    того, где лежат данные (Windows/Linux)."""
    return hashlib.md5(rel_path.encode()).digest()[0] % 2 == 1


def load_logodet(root: Path, brands: int, seed: int) -> tuple[list[dict], list[dict], list[str]]:
    base = root / "logodet_3k" / "LogoDet-3K"
    by_brand: dict[str, list[Path]] = defaultdict(list)
    for xml_path in base.rglob("*.xml"):
        by_brand[xml_path.parent.name].append(xml_path)
    if not by_brand:
        raise SystemExit(f"LogoDet-3K не найден: нет ни одного .xml в {base}")
    rng = random.Random(seed)
    chosen = sorted(rng.sample(sorted(by_brand), min(brands, len(by_brand))))
    train: list[dict] = []
    test: list[dict] = []
    for brand in chosen:
        for xml_path in sorted(by_brand[brand]):
            image, objects = parse_voc(xml_path, brand)
            if image is None:
                continue
            rel = xml_path.relative_to(base).as_posix()
            if is_test_frame(rel):
                if objects:
                    test.append({"file": rel, "image_path": image, "objects": objects})
            else:
                train.extend({"file": rel, "image_path": image, **obj} for obj in objects)
    return train, test, chosen


def load_qmul(root: Path) -> tuple[list[dict], list[dict], list[Path]]:
    """Контроль постановки: опись контрольной выборки и кадры добычи негативов
    исключаются так же, как в scripts/run_experiment_real.py."""
    base = root / "qmul_openlogo"
    manifest_path = base / "subset_manifest.json"
    if not manifest_path.exists():
        manifest_path = ROOT / "qmul_manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"Нет описи контрольной выборки QMUL: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    images = base / "images"
    if not images.exists():
        images = base / "JPEGImages"

    ledger = ROOT / "data" / "negatives" / "siglip" / "опись.json"
    mined = set()
    if ledger.exists():
        mined = set(json.loads(ledger.read_text(encoding="utf-8"))["кадры_добычи"])

    train = [
        {
            "file": item["file"],
            "image_path": images / item["file"],
            "label": item["label"],
            "bbox": list(to_absolute(item["bbox_rel"], item["width"], item["height"])),
        }
        for item in manifest["exemplars"]
        if (images / item["file"]).exists()
    ]
    test = [
        {
            "file": item["file"],
            "image_path": images / item["file"],
            "objects": [
                {"label": d["label"], "bbox": list(to_absolute(d["bbox_rel"], item["width"], item["height"]))}
                for d in item["detections"]
            ],
        }
        for item in manifest["test"]
        if item["file"] not in mined and (images / item["file"]).exists()
    ]
    negatives = load_negative_dir(ROOT / "data" / "negatives_fpr" / "picsum")
    return train, test, negatives




def normalize_brand(label: str) -> str:
    """Имя бренда без варианта логотипа: «adidas_symbol» → «adidas»,
    «coca-cola» → «cocacola». Нужно, чтобы сопоставить наборы между собой."""
    base = label.lower()
    for suffix in ("_symbol", "_text"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
    base = re.sub(r"[^a-z0-9а-яё]", "", base)
    return re.sub(r"\d+$", "", base)


def qmul_brand_names(root: Path) -> set[str]:
    """Бренды QMUL-OpenLogo — то, что видел детектор при обучении (все 352 класса
    есть в train, README набора). Разбор 27 тыс. XML занимает около минуты,
    поэтому результат кэшируется в папке результатов."""
    cache = RESULTS / "qmul_brands.json"
    if cache.exists():
        return set(json.loads(cache.read_text(encoding="utf-8"))["бренды"])
    annotations = root / "qmul_openlogo" / "Annotations"
    if not annotations.exists():
        raise SystemExit(f"Нет разметки QMUL: {annotations}")
    names = set()
    for xml_path in annotations.glob("*.xml"):
        try:
            tree = ET.parse(xml_path)
        except ET.ParseError:
            continue
        for name in tree.iter("name"):
            if name.text:
                names.add(name.text.strip())
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"бренды": sorted(names)}, ensure_ascii=False), encoding="utf-8")
    return names


def split_by_familiarity(labels: set[str], qmul: set[str]) -> tuple[set[str], set[str]]:
    known: set[str] = set()
    new: set[str] = set()
    qmul_normalized = {normalize_brand(name) for name in qmul}
    for label in labels:
        (known if normalize_brand(label) in qmul_normalized else new).add(label)
    return known, new


def pick_exemplars(objects: list[dict], per_class: int, rng: random.Random) -> dict[str, list[dict]]:
    """По per_class объектов на бренд, по возможности с разных кадров: три
    эталона из одного снимка повторяют его условия съёмки."""
    by_label: dict[str, list[dict]] = defaultdict(list)
    for obj in objects:
        by_label[obj["label"]].append(obj)
    chosen: dict[str, list[dict]] = {}
    for label, items in sorted(by_label.items()):
        shuffled = items[:]
        rng.shuffle(shuffled)
        picked: list[dict] = []
        files: set[str] = set()
        for obj in shuffled:
            if len(picked) == per_class:
                break
            if obj["file"] not in files:
                picked.append(obj)
                files.add(obj["file"])
        for obj in shuffled:
            if len(picked) == per_class:
                break
            if obj not in picked:
                picked.append(obj)
        chosen[label] = picked
    return chosen


def resolve_paired_exemplars(
    train: list[dict],
    brands: set[str],
    per_class: int,
    rng: random.Random,
    support_manifest: list[dict] | None,
) -> dict[str, list[dict]]:
    """Resolve exact support records, reconstructing only legacy manifests.

    Legacy summaries predate serialized crops. In that case the same seeded
    selection is reproduced and must still cover exactly the registered brands.
    """
    if support_manifest is None:
        sampled = pick_exemplars(train, per_class, rng)
        resolved = {label: sampled[label] for label in brands if label in sampled}
    else:
        train_lookup = {
            (obj["label"], obj["file"], tuple(float(value) for value in obj["bbox"])): obj for obj in train
        }
        resolved: dict[str, list[dict]] = defaultdict(list)
        seen: set[tuple[str, str, tuple[float, ...]]] = set()
        for entry in support_manifest:
            key = (entry["label"], entry["file"], tuple(float(value) for value in entry["bbox"]))
            if key in seen:
                raise ValueError(
                    f"Duplicate support crop in paired manifest: {entry['label']} / {entry['file']}"
                )
            seen.add(key)
            obj = train_lookup.get(key)
            if obj is None:
                raise ValueError(
                    f"Paired support crop is not in this train split: {entry['label']} / {entry['file']}"
                )
            resolved[entry["label"]].append(obj)

    if set(resolved) != brands:
        raise ValueError("Paired support crops do not match the registered-brand manifest")
    if any(len(records) != per_class for records in resolved.values()):
        raise ValueError("Paired support crop count does not match --exemplars")
    return resolved


def validate_paired_files(actual: list[str], expected: list[str], kind: str) -> None:
    """Require exact, duplicate-free manifests before paired inference."""
    if len(actual) != len(set(actual)) or len(expected) != len(set(expected)) or set(actual) != set(expected):
        raise ValueError(f"Paired {kind} manifest does not exactly match the one-stage run")


def register(
    gallery: ClipGallery,
    exemplars: dict[str, list[dict]],
    synthetic_per_class: int = 0,
    seed: int = 7,
) -> dict[str, int]:
    """Регистрирует бренды; при synthetic_per_class > 0 добавляет синтетические варианты.

    Синтетика — те же четыре группы искажений ТЗ, что в основном конвейере
    (`augment_exemplar`); здесь она проверяется на чужом наборе, а не на QMUL.
    """
    rng = random.Random(seed)
    registered = {}
    for label, objs in sorted(exemplars.items()):
        crops = []
        for obj in objs:
            x, y, w, h = obj["bbox"]
            if w < MIN_EXEMPLAR_SIDE or h < MIN_EXEMPLAR_SIDE:
                continue
            with Image.open(obj["image_path"]) as raw:
                crops.append(raw.convert("RGB").crop((x, y, x + w, y + h)))
        if crops:
            variants = list(crops)
            for crop in crops:
                for _ in range(max(0, synthetic_per_class)):
                    variants.append(augment_exemplar(crop, rng))
            gallery.register(label, variants)
            registered[label] = len(variants)
    return registered




def build_proposer(args):
    from logo_service.detector.owlv2_proposals import Owlv2Proposer
    from logo_service.detector.owlvit_proposals import OwlVitProposer

    if args.detector == "ensemble":
        from logo_service.detector.ensemble_proposals import Calibration, EnsembleProposer
        from logo_service.detector.finetuned_proposals import FinetunedProposer

        calibrations = []
        for path in args.calibration:
            data = json.loads(path.read_text(encoding="utf-8"))
            calibrations.append(Calibration(**{key: data[key] for key in ("a", "b", "prior")}))
        if len(calibrations) != 2:
            raise SystemExit("--calibration: два файла — для OWL-ViT и для дообученного")
        if not args.weights.exists():
            raise SystemExit(f"Нет весов дообученного детектора: {args.weights}")
        return EnsembleProposer([OwlVitProposer(), FinetunedProposer(args.weights)], calibrations, args.fusion)
    if args.detector == "finetuned":
        from logo_service.detector.finetuned_proposals import FinetunedProposer

        if not args.weights.exists():
            raise SystemExit(f"Нет весов дообученного детектора: {args.weights}")
        return FinetunedProposer(args.weights)
    if args.detector == "owlv2":
        return Owlv2Proposer()
    return OwlVitProposer()


def predict(
    items: list[dict],
    proposer,
    gallery: ClipGallery,
    args,
    text_vectors: dict,
    cache: dict | None,
    cache_out: dict | None,
) -> tuple[list[dict], dict[str, list[dict]], list[float]]:
    """Находки по кадрам. truth — разметка тех же кадров (у кадров без логотипов пустая)."""
    from logo_service.detector.owlvit_proposals import Proposal

    predictions: list[dict] = []
    truth: dict[str, list[dict]] = {}
    seconds: list[float] = []
    for index, item in enumerate(items, start=1):
        image = Image.open(item["image_path"]).convert("RGB")
        truth[item["file"]] = item["objects"]
        started = time.perf_counter()
        if cache is not None and item["file"] in cache:
            proposals = [Proposal(tuple(box), objectness) for box, objectness in cache[item["file"]]]
        else:
            proposals = proposer.propose(
                image, top_k=args.top_k, max_area_fraction=args.max_area_fraction
            )
            if cache_out is not None:
                cache_out[item["file"]] = [[list(p.bbox), p.objectness] for p in proposals]
        if proposals:
            crops = [expand_crop(image, p.bbox, args.crop_margin) for p in proposals]
            matches = gallery.match(crops)
            first_new = len(predictions)
            for proposal, match in zip(proposals, matches, strict=True):
                if match.class_name == BACKGROUND_CLASS:
                    continue
                if match.margin < args.margin_threshold:
                    continue
                if args.logoness_threshold is not None and match.logoness < args.logoness_threshold:
                    continue
                predictions.append(
                    {
                        "file": item["file"],
                        "bbox": list(proposal.bbox),
                        "class_name": match.class_name,
                        "logoness": match.logoness,
                        "score": round(match.similarity, 4),
                        "margin": match.margin,
                        "objectness": round(float(proposal.objectness), 6),
                    }
                )
            if text_vectors and len(predictions) > first_new:
                fresh = predictions[first_new:]
                vectors = gallery.embed(
                    [expand_crop(image, tuple(p["bbox"]), args.crop_margin) for p in fresh]
                )
                for prediction, vector in zip(fresh, vectors, strict=True):
                    text = text_vectors[prediction["class_name"]].to(vector.device)
                    prediction["text_score"] = round(float(vector @ text), 4)
        seconds.append(time.perf_counter() - started)
        if index % 100 == 0 or index == len(items):
            print(f"  {index}/{len(items)}", flush=True)
    return predictions, truth, seconds


def restrict(
    predictions: list[dict], truth: dict[str, list[dict]], labels: set[str]
) -> tuple[list[dict], dict[str, list[dict]]]:
    """Только бренды из labels — для разбивки на знакомые и новые."""
    chosen = [p for p in predictions if p["class_name"] in labels]
    filtered = {file: [o for o in objects if o["label"] in labels] for file, objects in truth.items()}
    return chosen, filtered


def measure(predictions: list[dict], truth: dict[str, list[dict]], labels: set[str] | None = None) -> dict:
    if labels is not None:
        predictions, truth = restrict(predictions, truth, labels)
    metrics = extended(predictions, truth)
    basic = evaluate(predictions, truth, 0.5)
    metrics.update(
        {
            "объектов": sum(len(objects) for objects in truth.values()),
            "находок": len(predictions),
            "precision": basic["precision"],
            "recall": basic["recall"],
            "FPR = 1 − P": round(1 - basic["precision"], 4) if predictions else 0.0,
        }
    )
    return metrics


def flag_share(predictions: list[dict], files: list[str]) -> float | None:
    """Доля кадров без логотипов, на которых нашлась хотя бы одна рамка.
    None — таких кадров не было: доля не определена."""
    if not files:
        return None
    flagged = {p["file"] for p in predictions}
    return round(len(flagged) / len(files), 4)


def latency_summary(seconds: list[float]) -> dict[str, float | int]:
    """Nearest-rank p95 plus mean/median, in seconds per processed image."""
    if not seconds:
        return {"frames": 0, "mean_seconds": 0.0, "median_seconds": 0.0, "p95_seconds": 0.0}
    ordered = sorted(seconds)
    p95 = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]
    return {
        "frames": len(ordered),
        "mean_seconds": round(sum(ordered) / len(ordered), 4),
        "median_seconds": round(statistics.median(ordered), 4),
        "p95_seconds": round(p95, 4),
    }


def verdict(metrics: dict, share: float, image_level: float | None) -> dict:
    """Сверка с ТЗ. FPR в ТЗ не определён — оба толкования показываются отдельно
    (`docs/metodika_izmereniya.md`, п. 4.8); приёмкой по ТЗ считается mAP.

    image_level = None — кадров без логотипов не было, и толкование не измерено:
    «выполнено» здесь означало бы проверку, которой не было.
    """
    return {
        "mAP@0.5 (VOC) ≥ 0,78": metrics["mAP@0.5 (VOC)"] >= TARGET_MAP,
        "FPR ≤ 2 % (доля ложных среди находок)": share <= TARGET_FPR,
        "FPR ≤ 2 % (доля фото без логотипов с находкой)": None
        if image_level is None
        else image_level <= TARGET_FPR,
    }




def load_negative_dir(path: Path) -> list[Path]:
    """Кадры без логотипов из каталога. Если рядом лежит PROVENANCE.json, фото с
    найденным при просмотре логотипом исключаются: иначе верная находка на таком
    кадре посчиталась бы ложной и FPR был бы завышен (data/negatives_fpr/picsum)."""
    excluded: set[str] = set()
    provenance = path / "PROVENANCE.json"
    if provenance.exists():
        items = json.loads(provenance.read_text(encoding="utf-8"))["items"]
        excluded = {item["file"] for item in items if item.get("исключён")}
    return sorted(
        candidate
        for candidate in path.iterdir()
        if candidate.suffix.lower() in (".jpg", ".jpeg", ".png") and candidate.name not in excluded
    )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description="Сверка конвейера с целью ТЗ на внешних наборах (подробности — в docstring модуля)"
    )
    parser.add_argument("--dataset", choices=("flickr47", "logodet", "qmul"), required=True)
    parser.add_argument("--data-root", type=Path, default=RAW)
    parser.add_argument(
        "--paired-summary",
        type=Path,
        default=None,
        help="one-stage summary; enforce the exact test frames, negatives, and registered-brand set",
    )
    parser.add_argument("--exemplars", type=int, default=3)
    parser.add_argument(
        "--synthetic-per-class",
        type=int,
        default=0,
        help="синтетических вариантов на каждый эталон (0 — без синтетики)",
    )
    parser.add_argument("--synthetic-seed", type=int, default=7)
    parser.add_argument("--brands", type=int, default=48, help="LogoDet: сколько брендов взять из 3000")
    parser.add_argument("--test-limit", type=int, default=0)
    parser.add_argument("--negative-limit", type=int, default=500)
    parser.add_argument(
        "--negative-images", type=Path, default=None, help="свой каталог кадров без логотипов"
    )
    parser.add_argument("--no-negatives", action="store_true", help="не считать FPR на кадрах без логотипов")
    parser.add_argument("--detector", choices=("owlvit", "owlv2", "finetuned", "ensemble"), default="owlvit")
    parser.add_argument("--weights", type=Path, default=ROOT / "models" / "stage1.pt")
    parser.add_argument("--fusion", default="wbf", choices=("nms", "soft_nms", "wbf", "proben"))
    parser.add_argument("--calibration", type=Path, nargs="*", default=[])
    parser.add_argument("--encoder", default=None)
    parser.add_argument("--negatives", type=Path, default=None, help="каталог трудных негативов")
    parser.add_argument("--negatives-count", type=int, default=-1)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--logoness-threshold", type=float, default=None)
    parser.add_argument("--margin-threshold", type=float, default=0.0)
    parser.add_argument("--crop-margin", type=float, default=0.0)
    parser.add_argument("--text-feature", action="store_true", help="считать близость к названию бренда")
    parser.add_argument(
        "--rule", action="store_true", help="метрики по правилу 08.10 (близость + уверенность)"
    )
    parser.add_argument("--text-threshold", type=float, default=0.06)
    parser.add_argument("--min-final-score", type=float, default=0.0)
    parser.add_argument("--proposal-cache", type=Path, default=None)
    parser.add_argument(
        "--size-adaptive-fusion",
        action="store_true",
        help="WBF с весом по высоте рамки вместо одинакового — больше OWL-ViT на крупных, "
        "больше дообученного на мелких (ensemble_proposals.py, не измерено, только --detector ensemble)",
    )
    parser.add_argument(
        "--size-weight-swing",
        type=float,
        default=0.3,
        help="Сила сдвига для --size-adaptive-fusion (ensemble_proposals.py::size_weight_pair); "
        "0,3 — значение первой пробы 02.11, не подобранное измерением",
    )
    parser.add_argument(
        "--max-area-fraction",
        type=float,
        default=DEFAULT_MAX_AREA_FRACTION,
        help="Верхний предел площади предложения относительно кадра — выше отсекается как "
        "«рамка во весь кадр» (owlvit_proposals.py); 0,6 — инженерная отсечка, не измеренная "
        "(см. эксперимент 2026-11-03_max_area_fraction)",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()

    if args.rule:
        args.text_feature = True
    rng = random.Random(args.seed)

    if args.dataset == "flickr47":
        train, test, negative_paths = load_flickr47(args.data_root)
    elif args.dataset == "logodet":
        train, test, chosen = load_logodet(args.data_root, args.brands, args.seed)
        print(f"Брендов LogoDet-3K: {len(chosen)}")
        negative_paths = []
    else:
        train, test, negative_paths = load_qmul(args.data_root)
    if args.test_limit and len(test) > args.test_limit:
        test = rng.sample(test, args.test_limit)
        test.sort(key=lambda item: item["file"])
    if args.negative_images is not None:
        negative_paths = load_negative_dir(args.negative_images)
    if args.negative_limit:
        negative_paths = rng.sample(negative_paths, min(args.negative_limit, len(negative_paths)))
    negatives = (
        []
        if args.no_negatives
        else [{"file": f"neg/{path.name}", "image_path": path, "objects": []} for path in negative_paths]
    )

    paired_summary = None
    paired_brands: set[str] | None = None
    paired_support_reconstructed = False
    if args.paired_summary is not None:
        paired_summary = json.loads(args.paired_summary.read_text(encoding="utf-8"))
        required = ("dataset", "test_files", "negative_files", "registered_brand_names")
        absent = [key for key in required if key not in paired_summary]
        if absent:
            raise SystemExit(f"Paired summary is missing fields: {', '.join(absent)}")
        if paired_summary["dataset"] != args.dataset:
            raise SystemExit("Paired summary dataset does not match --dataset")
        by_test_file = {item["file"]: item for item in test}
        expected_test_files = paired_summary["test_files"]
        try:
            validate_paired_files([item["file"] for item in test], expected_test_files, "test-frame")
        except ValueError as error:
            raise SystemExit(
                f"{error}; use the same dataset, seed, test-limit, and data snapshot."
            ) from error
        test = [by_test_file[file] for file in expected_test_files]

        by_negative_file = {item["file"]: item for item in negatives}
        expected_negative_files = paired_summary["negative_files"]
        try:
            validate_paired_files(
                [item["file"] for item in negatives], expected_negative_files, "negative-frame"
            )
        except ValueError as error:
            raise SystemExit(f"{error}; use the same negative source, seed, and negative-limit.") from error
        negatives = [by_negative_file[file] for file in expected_negative_files]
        paired_brands = set(paired_summary["registered_brand_names"])
        if not paired_brands:
            raise SystemExit("Paired one-stage summary registered no brands")
        test = [
            {**item, "objects": [obj for obj in item["objects"] if obj["label"] in paired_brands]}
            for item in test
        ]

    if paired_brands is not None:
        try:
            exemplars = resolve_paired_exemplars(
                train,
                paired_brands,
                args.exemplars,
                rng,
                paired_summary.get("support_exemplars"),
            )
        except ValueError as error:
            raise SystemExit(str(error)) from error
        paired_support_reconstructed = "support_exemplars" not in paired_summary
    else:
        exemplars = pick_exemplars(train, args.exemplars, rng)
    if not exemplars:
        raise SystemExit("Эталонов не нашлось — проверьте --data-root")
    objects_total = sum(len(item["objects"]) for item in test)
    labels = {obj["label"] for item in test for obj in item["objects"]}
    known, new = split_by_familiarity(labels, qmul_brand_names(args.data_root))
    print(
        f"{args.dataset}: обучение {len(train)} объектов, "
        f"тест {len(test)} кадров / {objects_total} объектов, "
        f"брендов с эталонами {len(exemplars)}, кадров без логотипов {len(negatives)}"
    )

    print(f"Загрузка моделей (первая ступень: {args.detector})...")
    proposer = build_proposer(args)
    encoder = args.encoder or load_presets().get("encoder", "clip")
    gallery = ClipGallery(encoder)
    print(f"Кодировщик: {encoder}, устройство: {proposer.device}")
    registered = register(gallery, exemplars, args.synthetic_per_class, args.synthetic_seed)
    print(f"Галерея: {len(registered)} брендов, {sum(registered.values())} эталонов")
    if paired_brands is not None and set(registered) != paired_brands:
        missing = sorted(paired_brands - set(registered))
        raise SystemExit(f"Registered gallery differs from paired run; missing: {missing[:5]}")

    if args.negatives is not None:
        patches = [Image.open(path).convert("RGB") for path in sorted(args.negatives.glob("*.jpg"))]
        wanted = len(patches) if args.negatives_count < 0 else args.negatives_count
        if wanted > 0:
            gallery.load_background_bank(patches)
            print(f"Трудных негативов подключено: {gallery.use_background(wanted)}")

    text_vectors: dict = {}
    if args.text_feature:
        for label in gallery.entries:
            if label != BACKGROUND_CLASS:
                text_vectors[label] = brand_text_vector(gallery, label, "name", {})
        print(f"Текст бренда (название): {len(text_vectors)} брендов")

    cache: dict | None = None
    cache_out: dict | None = None
    if args.proposal_cache is not None:
        if args.proposal_cache.exists():
            cache = json.loads(args.proposal_cache.read_text(encoding="utf-8"))
            print(f"Предложения первой ступени — из кэша {args.proposal_cache.name}")
        else:
            cache_out = {}

    started = time.perf_counter()
    predictions, truth, positive_seconds = predict(
        test, proposer, gallery, args, text_vectors, cache, cache_out
    )
    if negatives:
        negative_predictions, _, negative_seconds = predict(
            negatives, proposer, gallery, args, text_vectors, cache, cache_out
        )
    else:
        negative_predictions = []
        negative_seconds = []
    elapsed = time.perf_counter() - started

    if cache_out is not None:
        args.proposal_cache.parent.mkdir(parents=True, exist_ok=True)
        args.proposal_cache.write_text(json.dumps(cache_out), encoding="utf-8")

    if args.rule:
        ruled = [
            p
            for p in apply_rule(predictions, args.text_threshold)
            if p["score"] >= args.min_final_score
        ]
        ruled_negative = [
            p
            for p in apply_rule(negative_predictions, args.text_threshold)
            if p["score"] >= args.min_final_score
        ]
    else:
        ruled, ruled_negative = predictions, negative_predictions
    final = measure(ruled, truth)
    negative_files: list[str] = [str(item["file"]) for item in negatives]
    summary = {
        "dataset": args.dataset,
        "paired_to": str(args.paired_summary) if args.paired_summary is not None else None,
        "paired_support_reconstructed": paired_support_reconstructed,
        "test_images": len(test),
        "test_objects": objects_total,
        "brands_registered": len(registered),
        "brands_in_test": len(labels),
        "exemplars_per_brand": args.exemplars,
        "synthetic_per_class": args.synthetic_per_class,
        "registered_brand_names": sorted(registered),
        "support_exemplars": [
            {"label": label, "file": obj["file"], "bbox": list(obj["bbox"])}
            for label, objects in exemplars.items()
            for obj in objects
        ],
        "test_brand_names": sorted(labels),
        "test_files": [item["file"] for item in test],
        "seconds_total": round(elapsed, 1),
        "seconds_per_image": round(elapsed / max(len(test) + len(negatives), 1), 3),
        "latency": latency_summary(positive_seconds + negative_seconds),
        "config": {
            "detector": args.detector,
            "encoder": encoder,
            "top_k": args.top_k,
            "logoness_threshold": args.logoness_threshold,
            "margin_threshold": args.margin_threshold,
            "crop_margin": args.crop_margin,
            "rule": args.rule,
            "negatives": str(args.negatives) if args.negatives else None,
            "weights": str(args.weights) if args.detector in ("finetuned", "ensemble") else None,
            "size_adaptive_fusion": args.size_adaptive_fusion if args.detector == "ensemble" else None,
            "size_weight_swing": args.size_weight_swing
            if args.detector == "ensemble" and args.size_adaptive_fusion
            else None,
            "max_area_fraction": args.max_area_fraction,
            "seed": args.seed,
            "test_limit": args.test_limit,
        },
        "metrics": measure(predictions, truth),
        "metrics_rule": final if args.rule else None,
        "negative_images": len(negatives),
        "negative_files": negative_files,
        "fpr": {
            "доля ложных среди находок": final["FPR = 1 − P"],
            "доля фото без логотипов с находкой": flag_share(ruled_negative, negative_files),
        },
        "brands": {
            "знакомые": {"брендов": len(known), "metrics": measure(ruled, truth, known)},
            "новые": {"брендов": len(new), "metrics": measure(ruled, truth, new)},
        },
        "verdict": verdict(
            final,
            final["FPR = 1 − P"],
            flag_share(ruled_negative, negative_files),
        ),
    }

    tag = args.tag or f"{args.dataset}_k{args.exemplars}_{args.detector}"
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"summary_{tag}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (RESULTS / f"predictions_{tag}.json").write_text(
        json.dumps(ruled, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    if negatives:
        (RESULTS / f"predictions_negatives_{tag}.json").write_text(
            json.dumps(ruled_negative, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8"
        )

    print("\n=== Сводка ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
