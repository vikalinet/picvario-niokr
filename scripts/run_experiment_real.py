"""Прогон конвейера на реальных фотографиях QMUL-OpenLogo с расчётом метрик.

Отличия от run_experiment.py, работающего по синтетической выборке:
  * на кадре может быть несколько логотипов разных классов — сопоставление
    предсказаний с разметкой ведётся жадно по всем объектам кадра, а не по
    единственному;
  * эталоны нарезаются из обучающих кадров по разметке, а не берутся готовыми
    чистыми картинками. Это иной, более трудный режим: эталон снят в тех же
    условиях, что и тестовые кадры, но и менее «идеален».

    python scripts/run_experiment_real.py --exemplars 1 --tag real_1ex
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from logo_service.detector.owlv2_proposals import Owlv2Proposer  # noqa: E402
from logo_service.detector.owlvit_proposals import OwlVitProposer, Proposal, iou  # noqa: E402
from logo_service.embedder.clip_gallery import BACKGROUND_CLASS, ClipGallery, Match  # noqa: E402
from logo_service.metrics import extended  # noqa: E402
from logo_service.pipeline import expand_box, suppress_predictions, vote  # noqa: E402
from logo_service.presets import load_presets  # noqa: E402

from experiment_helpers import (  # noqa: E402
    apply_rule,
    brand_text_vector,
    build_gallery,
    evaluate,
    exemplar_crops,
    expand_crop,
    to_absolute,
)

RAW_DIR = ROOT / "data" / "raw" / "qmul_openlogo"
IMAGES_DIR = RAW_DIR / "JPEGImages"
RESULTS_DIR = Path(os.environ.get("LOGO_RESULTS_DIR") or ROOT / "data" / "results")
IOU_THRESHOLD = 0.5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exemplars",
        type=int,
        default=1,
        help="реальных эталонов на класс; 0 — zero-shot, только текстовые прототипы",
    )
    parser.add_argument(
        "--exemplar-set",
        type=Path,
        default=None,
        help="JSON с наборами эталонов (формат — см. exemplar_crops()); вместо эталонов из описи выборки",
    )
    parser.add_argument("--exemplar-key", default=None, help="какой набор из --exemplar-set взять")
    parser.add_argument("--manifest", type=Path, default=RAW_DIR / "subset_manifest.json", help="JSON манифест выборки")
    parser.add_argument("--images-dir", type=Path, default=IMAGES_DIR, help="каталог кадров из манифеста")
    parser.add_argument("--logo-dir", type=Path, default=None, help="каталог чистых эталонов: файлы <brand>.<ext>")
    parser.add_argument(
        "--brand-texts",
        type=Path,
        default=None,
        help="описания логотипов брендов (data/brand_descriptions.json) — для --text-mode desc/both",
    )
    parser.add_argument(
        "--text-mode",
        choices=("name", "desc", "both"),
        default="name",
        help="текст бренда: название (как раньше), описание логотипа или оба",
    )
    parser.add_argument(
        "--text-weight",
        type=float,
        default=0.0,
        help="вес текста бренда в сопоставлении (0 — текст только как признак text_score)",
    )
    parser.add_argument(
        "--proposal-cache",
        type=Path,
        default=None,
        help="кэш предложений первой ступени: есть — берётся из него, нет — считается и сохраняется. "
        "Для серии прогонов, где меняется только вторая ступень",
    )
    parser.add_argument("--background-prototypes", type=int, default=40)
    parser.add_argument(
        "--synthetic-per-class", type=int, default=0, help="синтетических вариантов эталона на класс"
    )
    parser.add_argument(
        "--resolution-loss",
        type=float,
        default=0.0,
        help="доля синтетических вариантов с потерей разрешения (0..1); "
        "применяются ко всем областям без разбора",
    )
    parser.add_argument(
        "--degraded-per-class",
        type=int,
        default=0,
        help="вариантов с потерей разрешения, подключаемых ИЗБИРАТЕЛЬНО — "
        "только к областям ниже порога высоты",
    )
    parser.add_argument(
        "--margin-threshold", type=float, default=0.0, help="минимальный отрыв от второго по близости бренда"
    )
    parser.add_argument(
        "--suppress-contained",
        action="store_true",
        help="убрать рамки того же бренда, вложенные в более уверенную (как сервис)",
    )
    parser.add_argument(
        "--detector",
        choices=("owlvit", "owlv2", "finetuned", "ensemble", "grounding_dino", "yolo_world", "frcnn_coco"),
        default="owlvit",
        help="модель первой ступени: owlvit — сетка патчей 24x24, "
        "owlv2 — 60x60, finetuned — дообученный на QMUL (scripts/finetune_detector.py), "
        "grounding_dino и yolo_world — сторонние модели для сравнения, "
        "frcnn_coco — Faster R-CNN только с весами COCO (контроль без дообучения)",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="путь к весам дообученного детектора (по умолчанию models/stage1.pt)",
    )
    parser.add_argument(
        "--logoness-threshold",
        type=float,
        default=None,
        help="минимальная «логотипность» области по текстовому признаку; не задан — признак не применяется",
    )
    parser.add_argument(
        "--crop-margin",
        type=float,
        default=0.0,
        help="запас контекста вокруг рамки при кодировании области "
        "ступенью 2, долей от её размера (0.2 — плюс 20 %%)",
    )
    parser.add_argument(
        "--tta-scales",
        default="",
        help="масштабы выреза для голосования ступени 2 через запятую "
        "(1.0,1.2,1.4). Пусто — приём не применяется. Задаётся "
        "полным множителем размера, а не запасом: 1.2 — плюс 20 %% "
        "к ширине и высоте, то есть по 10 %% с каждой стороны",
    )
    parser.add_argument(
        "--tta-agreement",
        type=float,
        default=0.75,
        help="какая доля масштабов должна назвать один класс, чтобы область не была отклонена",
    )
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--max-area-fraction",
        type=float,
        default=None,
        help="верхний предел площади предложения; не задан — из config/presets.json",
    )
    parser.add_argument(
        "--fusion",
        default="wbf",
        choices=("nms", "soft_nms", "wbf", "proben"),
        help="способ слияния для --detector ensemble",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        nargs="*",
        default=[],
        help="для --detector ensemble: два JSON с калибровками (a, b, prior) — OWL-ViT и дообученного",
    )
    parser.add_argument(
        "--text-feature",
        action="store_true",
        help="сохранять у находки близость выреза к названию её бренда (текстовый признак SigLIP) — "
        "для разбора результатов; на выдачу не влияет",
    )
    parser.add_argument(
        "--rule",
        action="store_true",
        help="правило оценки: итог = близость к эталону + уверенность детектора",
    )
    parser.add_argument(
        "--text-threshold",
        type=float,
        default=None,
        help="порог по близости к названию бренда (для правила оценки)",
    )
    parser.add_argument(
        "--min-final-score",
        type=float,
        default=0.0,
        help="порог по итоговой оценке (для правила оценки)",
    )
    parser.add_argument("--limit", type=int, default=0, help="ограничить число кадров")
    parser.add_argument(
        "--eval-set",
        choices=("test", "dev"),
        default="test",
        help="набор оценки: test (зачёт, закрыт до frozen) или dev (подбор порогов, §2.1)",
    )
    parser.add_argument(
        "--test-images",
        type=Path,
        default=None,
        help="вместо контрольной выборки — все изображения каталога, без разметки (фото без "
        "логотипов: доля изображений с ложной находкой). Эталоны — по-прежнему из контрольной выборки",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--tag", default="real")
    parser.add_argument(
        "--max-rotation",
        type=float,
        default=None,
        help="наибольший угол поворота варианта эталона; 0 — не поворачивать",
    )
    parser.add_argument(
        "--pad-square", action="store_true", help="дополнять вырез до квадрата вместо растягивания"
    )
    parser.add_argument(
        "--encoder", default=None, help="кодировщик второй ступени; по умолчанию из config/presets.json"
    )
    parser.add_argument(
        "--negatives",
        type=Path,
        default=None,
        help="каталог добытых трудных негативов (data/negatives/<кодировщик>)",
    )
    parser.add_argument(
        "--negatives-count",
        type=int,
        default=-1,
        help="сколько негативов подключить; 0 — ни одного, -1 — все",
    )
    args = parser.parse_args()

    if args.max_rotation is not None:
        from logo_service.synth import generator as _generator

        _generator.MAX_ROTATION_DEGREES = args.max_rotation
        print(f"Поворот вариантов эталона: до {args.max_rotation} градусов")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    images_dir = args.images_dir
    eval_items = manifest.get(args.eval_set)
    if args.eval_set == "dev" and not eval_items:
        raise SystemExit(
            "В описи нет dev-набора. Перестройте: scripts/prepare_qmul_data.py --dev-size 200"
        )
    test_items = [t for t in eval_items if (images_dir / t["file"]).exists()]
    test_dir = images_dir
    if args.test_images is not None:
        test_dir = args.test_images
        test_items = []
        for path in sorted(test_dir.iterdir()):
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            with Image.open(path) as probe:
                width, height = probe.size
            test_items.append({"file": path.name, "width": width, "height": height, "detections": []})
        print(f"Изображения без разметки: {len(test_items)} из {test_dir}")

    mined_files: set[str] = set()
    if args.negatives and args.test_images is None:
        ledger = args.negatives / "опись.json"
        if not ledger.exists():
            raise SystemExit(f"Нет описи {ledger}. Сначала scripts/mine_negatives.py")
        ledger_data = json.loads(ledger.read_text(encoding="utf-8"))
        mined = ledger_data.get("mining_frames")
        if mined is None:
            mined = ledger_data.get("кадры_добычи")
        if mined is None:
            raise SystemExit(
                f"В описи {ledger} нет ни mining_frames, ни кадры_добычи"
            )
        mined_files = set(mined)
        before = len(test_items)
        test_items = [t for t in test_items if t["file"] not in mined_files]
        print(f"Исключено кадров добычи: {before - len(test_items)}")

    if args.limit:
        test_items = test_items[: args.limit]

    ground_truth = {
        item["file"]: [
            {"label": d["label"], "bbox": to_absolute(d["bbox_rel"], item["width"], item["height"])}
            for d in item["detections"]
        ]
        for item in test_items
    }

    tta_scales = tuple(float(v) for v in args.tta_scales.split(",") if v.strip())
    if tta_scales and args.crop_margin:
        raise SystemExit("--tta-scales и --crop-margin задают одно и то же; выберите одно")

    print(f"Кадров: {len(test_items)}, объектов: {sum(len(v) for v in ground_truth.values())}")
    if tta_scales:
        print(f"Голосование по масштабам: {tta_scales}, согласие ≥ {args.tta_agreement}")
    print(f"Загрузка моделей (первая ступень: {args.detector})...")
    if args.detector == "ensemble":
        from logo_service.detector.ensemble_proposals import Calibration, EnsembleProposer
        from logo_service.detector.finetuned_proposals import (
            DEFAULT_WEIGHTS,
            FinetunedProposer,
        )

        calibrations = [
            Calibration(
                **{
                    k: v
                    for k, v in json.loads(path.read_text(encoding="utf-8")).items()
                    if k in ("a", "b", "prior")
                }
            )
            for path in args.calibration
        ]
        if len(calibrations) != 2:
            raise SystemExit("--calibration: два файла — для OWL-ViT и для дообученного")
        proposer = EnsembleProposer(
            [OwlVitProposer(), FinetunedProposer(args.weights or DEFAULT_WEIGHTS)], calibrations, args.fusion
        )
        print(f"  объединение: OWL-ViT + дообученный, слияние {args.fusion}")
    elif args.detector == "finetuned":
        from logo_service.detector.finetuned_proposals import (
            DEFAULT_WEIGHTS,
            FinetunedProposer,
        )

        proposer = FinetunedProposer(args.weights or DEFAULT_WEIGHTS)
        print(f"  архитектура: {proposer.architecture}, эпох обучено: {proposer.epoch}")
    elif args.detector == "owlv2":
        proposer = Owlv2Proposer()
    elif args.detector == "frcnn_coco":
        from logo_service.detector.frcnn_coco_proposals import CocoFrcnnProposer

        proposer = CocoFrcnnProposer()
    elif args.detector == "grounding_dino":
        from logo_service.detector.external_proposals import GroundingDinoProposer

        proposer = GroundingDinoProposer()
    elif args.detector == "yolo_world":
        from logo_service.detector.external_proposals import YoloWorldProposer

        proposer = YoloWorldProposer()
    else:
        proposer = OwlVitProposer()
    config = load_presets()
    encoder = args.encoder or config.get("encoder", "clip")
    max_area_fraction = (
        float(args.max_area_fraction)
        if args.max_area_fraction is not None
        else float(config.get("max_area_fraction", 0.6))
    )
    if isinstance(encoder, str) and encoder.startswith(("openclip:", "mobileclip:")):
        from logo_service.embedder.openclip_gallery import OpenClipGallery

        gallery = OpenClipGallery(encoder, pad_to_square=args.pad_square)
    else:
        gallery = ClipGallery(encoder, pad_to_square=args.pad_square)
    if args.logo_dir is not None:
        sys.path.insert(0, str(ROOT / "scripts" / "research"))
        from build_za_synth import load_logos

        logos, skipped = load_logos(args.logo_dir)
        logo_crops = {brand: [image.convert("RGB")] for brand, image in logos.items()}
        if not logo_crops:
            raise SystemExit(f"Не удалось загрузить логотипы из {args.logo_dir}")
        manifest["exemplars"] = []
        print(f"Эталоны-логотипы: {len(logo_crops)}, пропущено {len(skipped)}")
    else:
        logo_crops = None
    print(f"Кодировщик: {encoder}, дополнение до квадрата: {args.pad_square}")
    print(f"Устройство: {proposer.device}")

    zero_shot = args.exemplars == 0
    gallery_stats = build_gallery(
        gallery,
        manifest,
        args.exemplars,
        0 if zero_shot else args.background_prototypes,
        args.seed,
        images_dir,
        args.synthetic_per_class,
        args.resolution_loss,
        args.degraded_per_class,
        logo_crops if logo_crops is not None else (
            exemplar_crops(args.exemplar_set, args.exemplar_key) if args.exemplar_set else None
        ),
        manifest.get("dev") or (test_items if args.eval_set == "dev" else None),
    )
    print(
        f"Галерея: {gallery_stats['_classes']} классов, "
        f"{args.exemplars} эталон(а/ов) на класс, "
        f"{gallery_stats['_onboarding_seconds_total']} с"
    )

    mined_count = 0
    if args.negatives and not zero_shot:
        patches = [Image.open(p).convert("RGB") for p in sorted(args.negatives.glob("*.jpg"))]
        wanted = len(patches) if args.negatives_count < 0 else args.negatives_count
        if wanted > 0:
            gallery.load_background_bank(patches)
            mined_count = gallery.use_background(wanted)
        gallery_stats["_hard_negatives"] = mined_count
        print(f"Трудных негативов подключено: {mined_count}")

    text_vectors: dict[str, torch.Tensor] = {}
    if args.text_feature or args.text_weight or args.rule or zero_shot:
        descriptions = {}
        if args.text_mode != "name":
            if args.brand_texts is None:
                raise SystemExit("--text-mode desc/both требует --brand-texts")
            descriptions = json.loads(args.brand_texts.read_text(encoding="utf-8"))["brands"]
        names = gallery_stats.get("_class_names") or list(gallery.entries)
        for name in names:
            if name == BACKGROUND_CLASS:
                continue
            text_vectors[name] = brand_text_vector(gallery, name, args.text_mode, descriptions)
        print(f"Текст бренда ({args.text_mode}): {len(text_vectors)} брендов, вес {args.text_weight}")
        if args.text_weight or zero_shot:
            gallery.set_text_prototypes(text_vectors, args.text_weight or 1.0)

    cached_proposals: dict | None = None
    cache_out: dict | None = None
    if args.proposal_cache is not None:
        if args.proposal_cache.exists():
            cached_proposals = json.loads(args.proposal_cache.read_text(encoding="utf-8"))
            print(f"Предложения первой ступени — из кэша {args.proposal_cache.name}")
        else:
            cache_out = {}

    predictions = []
    named_on_truth = 0
    objects_covered = 0
    objects_seen = 0
    classification_correct = 0
    per_image_seconds = []
    diagnostics: list[dict] = []

    for index, item in enumerate(test_items, start=1):
        image = Image.open(test_dir / item["file"]).convert("RGB")
        started = time.perf_counter()
        if cached_proposals is not None and item["file"] in cached_proposals:
            proposals = [Proposal(tuple(b), o) for b, o in cached_proposals[item["file"]]]
        else:
            proposals = proposer.propose(
                image, top_k=args.top_k, max_area_fraction=max_area_fraction
            )
            if cache_out is not None:
                cache_out[item["file"]] = [[list(p.bbox), p.objectness] for p in proposals]
        proposal_classes: list[str] = []
        if proposals:
            if tta_scales:
                crops = [expand_box(image, p.bbox, scale) for scale in tta_scales for p in proposals]
                scored = vote(gallery.match(crops), len(proposals), len(tta_scales))
                matches = [
                    match if agreement >= args.tta_agreement else Match(BACKGROUND_CLASS, 0.0)
                    for match, agreement in scored
                ]
            else:
                crops = [expand_crop(image, p.bbox, args.crop_margin) for p in proposals]
                matches = gallery.match(crops)
            proposal_classes = [m.class_name for m in matches]
            first_new = len(predictions)
            for proposal, match in zip(proposals, matches, strict=False):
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
        objects = ground_truth[item["file"]]
        objects_seen += len(objects)
        if objects:
            truth_matches = gallery.match(
                [expand_crop(image, tuple(obj["bbox"]), args.crop_margin) for obj in objects]
            )
            truth_named = [
                found.class_name == obj["label"] for obj, found in zip(objects, truth_matches, strict=True)
            ]
            named_on_truth += sum(truth_named)
        else:
            truth_named = []
        for object_index, obj in enumerate(objects):
            covering = [
                (iou(p.bbox, tuple(obj["bbox"])), index)
                for index, p in enumerate(proposals)
                if iou(p.bbox, tuple(obj["bbox"])) >= IOU_THRESHOLD
            ]
            w, h = obj["bbox"][2], obj["bbox"][3]
            record = {
                "file": item["file"],
                "label": obj["label"],
                "width_px": w,
                "height_px": h,
                "area_fraction": round(w * h / (image.width * image.height), 5),
                "aspect_ratio": round(w / h, 3) if h else 0.0,
                "proposal_hit": bool(covering),
                "classified_correctly": False,
                "named_on_truth": bool(truth_named[object_index]),
            }
            diagnostics.append(record)

            if not covering:
                continue
            objects_covered += 1
            best_index = max(covering)[1]
            if proposal_classes[best_index] == obj["label"]:
                classification_correct += 1
                record["classified_correctly"] = True
        per_image_seconds.append(time.perf_counter() - started)

        if index % 100 == 0 or index == len(test_items):
            print(f"  {index}/{len(test_items)}", flush=True)

    if args.rule:
        before = len(predictions)
        predictions = apply_rule(predictions, args.text_threshold, args.min_final_score)
        print(f"Правило оценки: отброшено {before - len(predictions)} находок")

    if args.suppress_contained:
        before = len(predictions)
        predictions = suppress_predictions(predictions)
        print(f"Вложенных рамок убрано: {before - len(predictions)}")

    summary = {
        "tag": args.tag,
        "dataset": "za_synth (синтетика ЮАР: логотипы на уличных фонах)"
        if "za_synth" in str(args.images_dir)
        else "LogoDet-3K, 14 африканских брендов"
        if "logodet_africa" in str(args.images_dir)
        else "QMUL-OpenLogo (официальная загрузка VOC), реальные фотографии",
        "eval_set": args.eval_set,
        "exemplars_per_class": args.exemplars,
        "margin_threshold": args.margin_threshold,
        "exemplar_source": "кроп из обучающего кадра по разметке",
        "images": len(test_items),
        "classes": gallery_stats["_classes"],
        "device": proposer.device,
        "detector": args.detector,
        "crop_margin": args.crop_margin,
        "rule": args.rule,
        "text_threshold": args.text_threshold,
        "min_final_score": args.min_final_score,
        "suppress_contained": args.suppress_contained,
        "tta_scales": list(tta_scales),
        "tta_agreement": args.tta_agreement if tta_scales else None,
        "logoness_threshold": args.logoness_threshold,
        "top_k": args.top_k,
        "max_area_fraction": max_area_fraction,
        "proposal_recall@0.5": round(objects_covered / objects_seen, 4) if objects_seen else 0.0,
        "classification_accuracy_on_hits": round(classification_correct / objects_covered, 4)
        if objects_covered
        else 0.0,
        "synthetic_per_class": args.synthetic_per_class,
        "resolution_loss": args.resolution_loss,
        "degraded_per_class": args.degraded_per_class,
        "exemplar_set": args.exemplar_key,
        "text_mode": args.text_mode,
        "text_weight": args.text_weight,
        "degraded_max_height": gallery.degraded_max_height,
        "sec_per_image": round(sum(per_image_seconds) / len(per_image_seconds), 2)
        if per_image_seconds
        else 0.0,
        **evaluate(predictions, ground_truth, IOU_THRESHOLD),
        **extended(predictions, ground_truth),
        "recognition_on_true_boxes": round(named_on_truth / objects_seen, 4) if objects_seen else 0.0,
        "gallery_stats": gallery_stats,
    }

    if args.test_images is not None:
        predicted_files = {prediction["file"] for prediction in predictions}
        summary["test_images"] = len(test_items)
        summary["images_with_predictions"] = len(predicted_files)
        summary["FPR_photo"] = (
            round(len(predicted_files) / len(test_items), 4) if test_items else 0.0
        )

    if cache_out is not None:
        args.proposal_cache.parent.mkdir(parents=True, exist_ok=True)
        args.proposal_cache.write_text(json.dumps(cache_out), encoding="utf-8")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"summary_{args.tag}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (RESULTS_DIR / f"predictions_{args.tag}.json").write_text(
        json.dumps(predictions, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    (RESULTS_DIR / f"diagnostics_{args.tag}.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (RESULTS_DIR / f"truth_{args.tag}.json").write_text(
        json.dumps(ground_truth, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== Результаты на реальных данных ===")
    for key in (
        "images",
        "classes",
        "objects_total",
        "proposal_recall@0.5",
        "classification_accuracy_on_hits",
        "mAP@0.5",
        "precision",
        "recall",
        "FPR (1 - precision)",
        "sec_per_image",
    ):
        print(f"  {key}: {summary[key]}")


if __name__ == "__main__":
    main()
