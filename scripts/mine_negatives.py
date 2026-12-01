"""Добыча трудных негативов — собственных ошибок конвейера.

Негативный прототип — это вырез кадра, на котором логотипа нет, добавленный в
галерею отдельным «фоновым» классом. Область, оказавшаяся к нему ближе, чем к
любому бренду, отбрасывается.

Случайные куски фона для этого почти бесполезны: асфальт ни на что не похож и
ничего не ловит. Работают только **трудные** негативы — те, на которых конвейер
уже ошибался: надписи на ценниках, узоры упаковки, куски вывесок. Поэтому они
не выбираются наугад, а добываются прогоном по размеченным кадрам.

**Разделение кадров обязательно.** Негативы добываются на одной половине
контрольной выборки, а показатели измеряются на другой. Иначе система получит
ответы на те самые кадры, на которых её потом проверят, и прирост окажется
подгонкой под тест. Использованные для добычи кадры записываются в опись, чтобы
последующий замер мог их исключить.

**Число негативов задано заранее.** Сто двадцать — не результат перебора по
проверочной выборке, а установленное свойство задачи: оптимум подтвердился на
двух разных первых ступенях, причём шестьсот в обоих случаях оказалось хуже.
Подбирать число по тем же кадрам, на которых потом мерить, значит вернуть ту
самую поблажку, ради устранения которой разделение и вводилось.

    python scripts/mine_negatives.py
    python scripts/mine_negatives.py --count 120 --seed 47 --limit 100
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from logo_service.detector.owlvit_proposals import iou  # noqa: E402
from logo_service.embedder.clip_gallery import BACKGROUND_CLASS, ClipGallery  # noqa: E402
from logo_service.pipeline import build_proposer  # noqa: E402
from logo_service.presets import load_presets  # noqa: E402

RAW_DIR = ROOT / "data" / "raw" / "qmul_openlogo"
IMAGES_DIR = RAW_DIR / "JPEGImages"
MANIFEST = RAW_DIR / "subset_manifest.json"
OUTPUT_DIR = ROOT / "data" / "negatives"

IOU_THRESHOLD = 0.5
MIN_SIDE = 24
DEFAULT_COUNT = 120
DEFAULT_SEED = 47

ENCODER_MAX_LOGONESS = {"clip": 0.0}

EXEMPLAR_QUANTILE = 0.05


def to_absolute(bbox_rel: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    x, y, w, h = bbox_rel
    return int(x * width), int(y * height), int(w * width), int(h * height)


def calibrate_threshold(gallery: ClipGallery, exemplars: list[Image.Image]) -> float:
    """Порог логотипности по самим эталонам — заведомо настоящим логотипам.

    Абсолютное значение порога осмысленно лишь в масштабе конкретного
    кодировщика. Эталоны дают этот масштаб напрямую: всё, что похоже на логотип
    не меньше, чем они, в фоновый класс идти не должно.
    """
    scores = sorted((gallery.embed(exemplars) @ gallery.logo_direction().T).squeeze(1).tolist())
    index = max(0, int(len(scores) * EXEMPLAR_QUANTILE) - 1)
    return scores[index]


def build_gallery(gallery: ClipGallery, manifest: dict, per_class: int) -> tuple[int, list[Image.Image]]:
    """Эталоны нарезаются из обучающих кадров по разметке — как в замерах."""
    by_class: dict[str, list[Image.Image]] = defaultdict(list)
    for item in manifest["exemplars"]:
        path = IMAGES_DIR / item["file"]
        if not path.exists():
            continue
        with Image.open(path) as raw:
            image = raw.convert("RGB")
        x, y, w, h = to_absolute(item["bbox_rel"], item["width"], item["height"])
        if w < 8 or h < 8:
            continue
        by_class[item["label"]].append(image.crop((x, y, x + w, y + h)))

    registered: list[Image.Image] = []
    for class_name, crops in sorted(by_class.items()):
        selected = crops[:per_class]
        if selected:
            gallery.register(class_name, selected)
            registered.extend(selected)
    return len(gallery.entries), registered


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT, help="сколько негативов сохранить")
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="разделение кадров на добывающую и проверочную половины",
    )
    parser.add_argument("--exemplars", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--encoder", default=None, help="кодировщик второй ступени; по умолчанию из config/presets.json"
    )
    parser.add_argument(
        "--max-logoness",
        type=float,
        default=None,
        help="не брать вырезы, похожие на настоящий логотип; "
        "по умолчанию — измеренное значение либо калибровка по эталонам",
    )
    parser.add_argument(
        "--limit", type=int, default=0, help="ограничить число кадров добычи (для быстрой проверки)"
    )
    parser.add_argument(
        "--detector",
        default=None,
        help="первая ступень; по умолчанию из config/presets.json. У дообученного свои ошибки — "
        "негативы под него добываются им же (веса — LOGO_STAGE1_WEIGHTS)",
    )
    parser.add_argument(
        "--output", type=Path, default=None, help="куда сложить; по умолчанию data/negatives/<кодировщик>"
    )
    args = parser.parse_args()

    if not MANIFEST.exists():
        raise SystemExit(f"Нет описи выборки {MANIFEST}. Сначала scripts/prepare_qmul_data.py")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))

    files = sorted({item["file"] for item in manifest["test"]})
    random.Random(args.seed).shuffle(files)
    mining_files = set(files[: len(files) // 2])

    pool = [t for t in manifest["test"] if t["file"] in mining_files and (IMAGES_DIR / t["file"]).exists()]
    if args.limit:
        pool = pool[: args.limit]
    if not pool:
        raise SystemExit("Нет кадров для добычи — проверьте, что изображения на месте")

    print(f"Кадров для добычи: {len(pool)} из {len(files)} (разделение {args.seed})")

    encoder = args.encoder or load_presets().get("encoder", "clip")
    output = args.output or (OUTPUT_DIR / encoder)
    gallery = ClipGallery(encoder)
    classes, exemplar_crops = build_gallery(gallery, manifest, args.exemplars)
    config = load_presets()
    proposer = build_proposer(args.detector or config.get("detector", "owlvit"))
    max_area_fraction = float(config.get("max_area_fraction", 0.6))
    print(f"Галерея: {classes} брендов, кодировщик: {encoder}, детектор: {type(proposer).__name__}")

    if args.max_logoness is not None:
        max_logoness = args.max_logoness
        print(f"Порог логотипности: {max_logoness:+.4f} (задан вручную)")
    elif encoder in ENCODER_MAX_LOGONESS:
        max_logoness = ENCODER_MAX_LOGONESS[encoder]
        print(f"Порог логотипности: {max_logoness:+.4f} (измерен для «{encoder}»)")
    else:
        max_logoness = calibrate_threshold(gallery, exemplar_crops)
        print(
            f"Порог логотипности: {max_logoness:+.4f} — калибровка по {len(exemplar_crops)} "
            f"эталонам, квантиль {EXEMPLAR_QUANTILE:.0%}. Измеренного значения для "
            f"«{encoder}» нет, а порог от другого кодировщика применять нельзя: "
            f"шкала логотипности у каждого своя."
        )

    found: list[dict] = []
    skipped_as_logo = 0
    started = time.perf_counter()

    for index, item in enumerate(pool, start=1):
        with Image.open(IMAGES_DIR / item["file"]) as raw:
            image = raw.convert("RGB")
        truth = [
            (d["label"], to_absolute(d["bbox_rel"], item["width"], item["height"]))
            for d in item["detections"]
        ]

        proposals = proposer.propose(
            image, top_k=args.top_k, max_area_fraction=max_area_fraction
        )
        if not proposals:
            continue
        crops = [
            image.crop((p.bbox[0], p.bbox[1], p.bbox[0] + p.bbox[2], p.bbox[1] + p.bbox[3]))
            for p in proposals
        ]

        for proposal, match, crop in zip(proposals, gallery.match(crops), crops, strict=False):
            if match.class_name == BACKGROUND_CLASS:
                continue
            x, y, w, h = proposal.bbox
            if w < MIN_SIDE or h < MIN_SIDE:
                continue
            correct = any(
                label == match.class_name and iou(proposal.bbox, box) >= IOU_THRESHOLD for label, box in truth
            )
            if correct:
                continue
            if match.logoness >= max_logoness:
                skipped_as_logo += 1
                continue
            found.append(
                {
                    "frame": item["file"],
                    "bbox": [x, y, w, h],
                    "matched_as": match.class_name,
                    "similarity": round(float(match.similarity), 4),
                    "margin": round(float(match.margin), 4),
                    "logoness": round(float(match.logoness), 4),
                    "_crop": crop,
                }
            )

        if index % 50 == 0:
            speed = (time.perf_counter() - started) / index
            print(f"  {index}/{len(pool)}, ошибок {len(found)}, {speed:.2f} с/кадр", flush=True)

    if not found:
        raise SystemExit("Ложных срабатываний не нашлось — добывать нечего")

    found.sort(key=lambda r: r["similarity"], reverse=True)
    selected = found[: args.count]

    output.mkdir(parents=True, exist_ok=True)
    for old in output.glob("*.jpg"):
        old.unlink()

    records = []
    for order, record in enumerate(selected):
        name = f"{order:03d}_{record['matched_as']}.jpg"
        record["_crop"].save(output / name, quality=92)
        records.append({"file": name, **{k: v for k, v in record.items() if k != "_crop"}})

    (output / "опись.json").write_text(
        json.dumps(
            {
                "purpose": "Трудные негативы — ложные срабатывания конвейера, "
                "добавляемые в галерею как фоновые прототипы.",
                "how_mined": "Прогон конвейера по добывающей половине контрольной выборки; "
                "сохранены самые уверенные ошибки.",
                "split": args.seed,
                "mining_frames_count": len(pool),
                "mining_frames": sorted(item["file"] for item in pool),
                "source_frames": sorted({r["frame"] for r in records}),
                "note": "Замерять качество на кадрах добычи нельзя: негативы выведены из них. "
                "Проверочная половина того же разделения от них свободна.",
                "encoder": encoder,
                "_about_encoder": "Негативы привязаны к кодировщику, на котором добыты: "
                "отбор идёт по логотипности, а её шкала у каждой модели своя. "
                "Применять этот набор с другим кодировщиком нельзя.",
                "logoness_threshold": round(max_logoness, 4),
                "dropped_as_logos": skipped_as_logo,
                "why_dropped": "Разметка QMUL-OpenLogo неполна: верно найденный, но не "
                "отмеченный логотип попадает в «ошибки». В фоновом классе "
                "такой вырез учит систему отвергать настоящие логотипы. "
                "Проверка первой добычи без этого отсева показала 17 % "
                "вырезов на уровне логотипов, включая целые NIVEA и Intel "
                "зарегистрированных брендов.",
                "found_usable": len(found),
                "saved": len(records),
                "exemplars_per_class": args.exemplars,
                "negatives": records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nОтброшено как настоящие логотипы: {skipped_as_logo}")
    print(f"Пригодных негативов: {len(found)}, сохранено: {len(records)}")
    print(f"Каталог: {output}")
    print(f"Чаще всего конвейер ошибался в пользу: {', '.join(name for name, _ in _top_brands(records))}")


def _top_brands(records: list[dict], limit: int = 5) -> list[tuple[str, int]]:
    counts: dict[str, int] = defaultdict(int)
    for record in records:
        counts[record["matched_as"]] += 1
    return sorted(counts.items(), key=lambda kv: kv[1], reverse=True)[:limit]


if __name__ == "__main__":
    main()
