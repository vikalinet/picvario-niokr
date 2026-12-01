"""Матрица моделей на одном манифесте: кодировщики или первая ступень.

Сравниваются модели при прочих равных: один манифест, одни эталоны (5 на
бренд), один сид, один и тот же набор шагов. Пороги оценки не применяются
(`--rule` выключено): величина порога подбирается под конкретный кодировщик
(`config/presets.json`), и переносить её на другой кодировщик нельзя —
иначе сравнение моделей превратилось бы в сравнение порогов.

Сценарии:

* `encoders` — детектор зафиксирован (`detector_new`), меняется кодировщик:
  CLIP ViT-B/32 и SigLIP base (zero-shot), дообученный SigLIP без брендов
  зачёта, при наличии — SigLIP с брендами зачёта как верхняя граница.
  Первая ступень считается один раз и кэшируется.
* `detectors` — кодировщик зафиксирован (дообученный SigLIP), меняется
  первая ступень: OWL-ViT, OWLv2, Faster R-CNN без брендов зачёта; при
  наличии — Faster R-CNN со всеми брендами как верхняя граница.
* `external_encoders` / `external_detectors` — то же самое, но строки
  сторонних моделей: SigLIP2 и DINOv2 против нашего SigLIP, Grounding DINO и
  YOLO-World против нашего Faster R-CNN.

Запуск:

    python scripts/research/run_model_matrix.py \\
        --exp experiments/logos/L03_encoder_transfer --scenario encoders
    python scripts/research/run_model_matrix.py \\
        --exp experiments/logos/L05_detector_vs_encoder --scenario detectors --dry-run

Результат: `experiments/<домен>/<имя>/summary.json` (раздел `by_model`) и
`matrix.md` рядом с ним. Прогоны складываются в `results/<tag>/` и `runs/`.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ROOT, now_iso, read_json, sha256_file, write_json  # noqa: E402
from brand_level import metrics_for_run  # noqa: E402

QMUL = Path(os.environ.get("QMUL_ROOT", ROOT / "data" / "raw" / "qmul_openlogo"))
MANIFEST = QMUL / "subset_manifest.json"
SAMPLES = QMUL / "samples.json"
PYTHON = sys.executable
EXEMPLARS = 5
TOP_K = 10
METRICS = (
    "mAP@0.5 (VOC)",
    "precision",
    "recall",
    "FPR (1 - precision)",
    "proposal_recall@0.5",
    "classification_accuracy_on_hits",
    "recognition_on_true_boxes",
    "sec_per_image",
)


def rel(path: Path) -> str:
    """Путь относительно корня репозитория, иначе абсолютный."""
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def l01_work(seed: int) -> Path:
    return ROOT / "work" / "L01_known_vs_new" / f"seed{seed}"


def broad_encoder(seed: int) -> Path:
    """Кодировщик, дообученный без брендов зачёта."""
    candidates = [
        l01_work(seed) / "siglip_broad",
        ROOT / "models" / "siglip_ft_itii",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise SystemExit(
        "Нет дообученного SigLIP без брендов зачёта. "
        "Нужен work/L01_known_vs_new/seed<SEED>/siglip_broad или models/siglip_ft_itii."
    )


def detector_new(seed: int) -> Path:
    path = l01_work(seed) / "detector_new.pt"
    if not path.exists():
        raise SystemExit(
            f"Нет {rel(path)}. Сначала шаг 3 L01: "
            "scripts/finetune_detector.py --exclude-test-brands ..."
        )
    return path


def detector_known(seed: int) -> Path | None:
    """Верхняя граница: детектор, видевший бренды зачёта."""
    candidates = [
        l01_work(seed) / "detector_known.pt",
        ROOT / "models" / "stage1.pt",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def rows_encoders(seed: int) -> list[dict]:
    detector = detector_new(seed)
    fine_tuned = broad_encoder(seed)
    rows = [
        {
            "tag": "enc_clip",
            "label": "CLIP ViT-B/32, zero-shot",
            "role": "candidate",
            "detector": "finetuned",
            "weights": detector,
            "encoder": "clip",
        },
        {
            "tag": "enc_siglip",
            "label": "SigLIP base, zero-shot",
            "role": "candidate",
            "detector": "finetuned",
            "weights": detector,
            "encoder": "siglip",
        },
        {
            "tag": "enc_siglip_ft",
            "label": "SigLIP, дообучен без брендов зачёта",
            "role": "main",
            "detector": "finetuned",
            "weights": detector,
            "encoder": fine_tuned,
        },
    ]
    known = ROOT / "models" / "siglip_known_itii"
    if known.exists():
        rows.append(
            {
                "tag": "enc_siglip_known",
                "label": "SigLIP, дообучен с брендами зачёта",
                "role": "reference",
                "detector": "finetuned",
                "weights": detector,
                "encoder": known,
            }
        )
    return rows


def rows_detectors(seed: int) -> list[dict]:
    encoder = broad_encoder(seed)
    rows = [
        {
            "tag": "det_owlvit",
            "label": "OWL-ViT, открытый словарь",
            "role": "candidate",
            "detector": "owlvit",
            "weights": None,
            "encoder": encoder,
        },
        {
            "tag": "det_owlv2",
            "label": "OWLv2, открытый словарь",
            "role": "candidate",
            "detector": "owlv2",
            "weights": None,
            "encoder": encoder,
        },
        {
            "tag": "det_frcnn_new",
            "label": "Faster R-CNN, без брендов зачёта",
            "role": "main",
            "detector": "finetuned",
            "weights": detector_new(seed),
            "encoder": encoder,
        },
        {
            "tag": "det_frcnn_coco",
            "label": "Faster R-CNN, только COCO (без дообучения)",
            "role": "candidate",
            "detector": "frcnn_coco",
            "weights": None,
            "encoder": encoder,
        },
    ]
    known = detector_known(seed)
    if known is not None:
        rows.append(
            {
                "tag": "det_frcnn_known",
                "label": "Faster R-CNN, со всеми брендами",
                "role": "reference",
                "detector": "finetuned",
                "weights": known,
                "encoder": encoder,
            }
        )
    return rows


def rows_external_encoders(seed: int) -> list[dict]:
    """Сторонние кодировщики против нашего дообученного SigLIP."""
    detector = detector_new(seed)
    return [
        {
            "tag": "enc_siglip2",
            "label": "SigLIP2 base, zero-shot (сторонний)",
            "role": "candidate",
            "detector": "finetuned",
            "weights": detector,
            "encoder": "google/siglip2-base-patch16-224",
        },
        {
            "tag": "enc_dinov2",
            "label": "DINOv2 base, zero-shot (только изображения)",
            "role": "candidate",
            "detector": "finetuned",
            "weights": detector,
            "encoder": "facebook/dinov2-base",
        },
        {
            "tag": "enc_siglip_ft",
            "label": "SigLIP, дообучен без брендов зачёта (наш контур)",
            "role": "main",
            "detector": "finetuned",
            "weights": detector,
            "encoder": broad_encoder(seed),
        },
    ]


def rows_external_detectors(seed: int) -> list[dict]:
    """Сторонние детекторы против нашего Faster R-CNN."""
    encoder = broad_encoder(seed)
    return [
        {
            "tag": "det_grounding_dino",
            "label": "Grounding DINO tiny (сторонний)",
            "role": "candidate",
            "detector": "grounding_dino",
            "weights": None,
            "encoder": encoder,
        },
        {
            "tag": "det_yolo_world",
            "label": "YOLO-World v2 (сторонний)",
            "role": "candidate",
            "detector": "yolo_world",
            "weights": None,
            "encoder": encoder,
        },
        {
            "tag": "det_frcnn_new",
            "label": "Faster R-CNN без брендов зачёта (наш контур)",
            "role": "main",
            "detector": "finetuned",
            "weights": detector_new(seed),
            "encoder": encoder,
        },
    ]


def rows_text_signal(seed: int) -> list[dict]:
    """Вклад текстового сигнала при фиксированных детекторе и кодировщике."""
    detector = detector_new(seed)
    encoder = broad_encoder(seed)
    base = {"detector": "finetuned", "weights": detector, "encoder": encoder, "exemplars": 5}
    return [
        {**base, "tag": "txt_none", "label": "Только эталоны, без текста (T0)", "role": "main"},
        {
            **{key: value for key, value in base.items() if key != "exemplars"},
            "tag": "txt_none_3ex",
            "label": "Только 3 эталона, без текста (контроль к 2026-10-17)",
            "role": "reference",
            "exemplars": 3,
        },
        {
            **base,
            "tag": "txt_name",
            "label": "Эталоны + название бренда (T1)",
            "role": "candidate",
            "text_mode": "name",
            "text_weight": 0.1,
        },
        {
            **base,
            "tag": "txt_desc",
            "label": "Эталоны + описание логотипа (T2)",
            "role": "candidate",
            "text_mode": "desc",
            "text_weight": 0.1,
            "brand_texts": "data/brand_descriptions.json",
        },
        {
            **base,
            "tag": "txt_both",
            "label": "Эталоны + название и описание (T3)",
            "role": "candidate",
            "text_mode": "both",
            "text_weight": 0.1,
            "brand_texts": "data/brand_descriptions.json",
        },
        {
            "tag": "txt_zero_shot",
            "label": "Только текст, без эталонов (zero-shot)",
            "role": "reference",
            "detector": "finetuned",
            "weights": detector,
            "encoder": encoder,
            "exemplars": 0,
            "text_mode": "both",
            "text_weight": 1.0,
            "brand_texts": "data/brand_descriptions.json",
        },
    ]


ZA_ARGS = [
    "--manifest",
    "data/raw/za_synth/subset_manifest.json",
    "--images-dir",
    "data/raw/za_synth/images",
    "--logo-dir",
    "data/raw/za_logos",
]


def rows_za_detectors(seed: int) -> list[dict]:
    """Все детекторы на африканской синтетике za_synth: один кодировщик, один логотип на бренд."""
    encoder = broad_encoder(seed)
    base = {"detector": "finetuned", "encoder": encoder, "exemplars": 1, "extra_args": list(ZA_ARGS)}

    def row(tag, label, detector, weights, role="candidate"):
        return {**base, "tag": tag, "label": label, "detector": detector, "weights": weights, "role": role}

    rows = [
        row("za_owlvit", "OWL-ViT, открытый словарь", "owlvit", None),
        row("za_owlv2", "OWLv2, открытый словарь", "owlv2", None),
        row("za_frcnn_new", "Faster R-CNN без брендов зачёта (наш)", "finetuned", detector_new(seed), "main"),
        row("za_frcnn_coco", "Faster R-CNN только COCO (без дообучения)", "frcnn_coco", None),
        row("za_grounding_dino", "Grounding DINO tiny (сторонний)", "grounding_dino", None),
        row("za_yolo_world", "YOLO-World v2 (сторонний)", "yolo_world", None),
    ]
    known = detector_known(seed)
    if known is not None:
        rows.append(
            row(
                "za_frcnn_known",
                "Faster R-CNN, все бренды QMUL (этих брендов не видел)",
                "finetuned",
                known,
                "candidate",
            )
        )
    return rows


AFRICA_ARGS = [
    "--manifest",
    "data/raw/logodet_africa/manifest.json",
    "--images-dir",
    "data/raw/logodet_africa/images",
]


def rows_africa_logodet(seed: int) -> list[dict]:
    """Все детекторы на 14 африканских брендах LogoDet-3K."""
    encoder = broad_encoder(seed)
    base = {"detector": "finetuned", "encoder": encoder, "exemplars": 3, "extra_args": list(AFRICA_ARGS)}

    def row(tag, label, detector, weights, role="candidate"):
        return {**base, "tag": tag, "label": label, "detector": detector, "weights": weights, "role": role}

    rows = [
        row("af_owlvit", "OWL-ViT, открытый словарь", "owlvit", None),
        row("af_owlv2", "OWLv2, открытый словарь", "owlv2", None),
        row("af_frcnn_new", "Faster R-CNN без брендов зачёта (наш)", "finetuned", detector_new(seed), "main"),
        row("af_frcnn_coco", "Faster R-CNN только COCO (без дообучения)", "frcnn_coco", None),
        row("af_grounding_dino", "Grounding DINO tiny (сторонний)", "grounding_dino", None),
        row("af_yolo_world", "YOLO-World v2 (сторонний)", "yolo_world", None),
    ]
    known = detector_known(seed)
    if known is not None:
        rows.append(
            row(
                "af_frcnn_known",
                "Faster R-CNN, все бренды QMUL (этих брендов не видел)",
                "finetuned",
                known,
                "candidate",
            )
        )
    return rows


def rows_large_encoders(seed: int) -> list[dict]:
    """Крупные и быстрые кодировщики, которых не было в L03/L13."""
    detector = detector_new(seed)
    base = {"detector": "finetuned", "weights": detector}
    return [
        {**base, "tag": "enc2_clip_large", "label": "CLIP ViT-L/14, zero-shot", "role": "candidate", "encoder": "clip_large"},
        {
            **base,
            "tag": "enc2_siglip2_so400m",
            "label": "SigLIP2 so400m, zero-shot",
            "role": "candidate",
            "encoder": "google/siglip2-so400m-patch14-384",
        },
        {
            **base,
            "tag": "enc2_mobileclip",
            "label": "MobileCLIP-S1, zero-shot (быстрый)",
            "role": "candidate",
            "encoder": "mobileclip:MobileCLIP-S1:datacompdr",
        },
        {
            **base,
            "tag": "enc2_siglip_ft",
            "label": "SigLIP, дообучен без брендов (наш)",
            "role": "main",
            "encoder": broad_encoder(seed),
        },
    ]


def ensure_inputs() -> None:
    for path, hint in (
        (SAMPLES, "scripts/prepare_qmul_data.py"),
        (MANIFEST, "scripts/prepare_qmul_data.py"),
    ):
        if not path.exists():
            raise SystemExit(f"Нет {rel(path)}. Сначала {hint}.")


def build_commands(
    row: dict, exp: Path, seed: int, run_id: str, limit: int, cache: Path | None, top_k: int = TOP_K
) -> list[str]:
    results = exp / "results" / row["tag"]
    note = f"{exp.name}: {row['label']} (сид {seed})"
    wrapper = [
        PYTHON,
        "scripts/research/run.py",
        "--exp",
        rel(exp),
        "--run-id",
        run_id,
        "--results-dir",
        rel(results),
        "--note",
        note,
    ]
    if row.get("weights"):
        wrapper.extend(["--weight", rel(row["weights"])])
    inner = [
        PYTHON,
        "scripts/run_experiment_real.py",
        "--top-k",
        str(top_k),
        "--exemplars",
        str(row.get("exemplars", EXEMPLARS)),
        "--detector",
        row["detector"],
        "--encoder",
        rel(row["encoder"]) if isinstance(row["encoder"], Path) else row["encoder"],
        "--suppress-contained",
        "--tag",
        row["tag"],
    ]
    if row.get("weights"):
        inner.extend(["--weights", rel(row["weights"])])
    if limit:
        inner.extend(["--limit", str(limit)])
    inner.extend(row.get("extra_args", []))
    if row.get("text_mode"):
        inner.extend(["--text-mode", row["text_mode"]])
    if row.get("text_weight") is not None:
        inner.extend(["--text-weight", str(row["text_weight"])])
    if row.get("brand_texts"):
        inner.extend(["--brand-texts", row["brand_texts"]])
    if cache is not None:
        inner.extend(["--proposal-cache", rel(cache)])
    wrapper.extend(["--"] + inner)
    return wrapper


def row_run_id(exp: Path, tag: str) -> str | None:
    marker = exp / "results" / tag / "run_id.txt"
    if marker.exists():
        return marker.read_text(encoding="utf-8").strip()
    return None


def _dataset_manifest(scenario: str) -> Path:
    """Манифест того набора, на котором шёл замер."""
    if scenario == "za_detectors":
        return ROOT / "data" / "raw" / "za_synth" / "subset_manifest.json"
    if scenario == "africa_logodet":
        return ROOT / "data" / "raw" / "logodet_africa" / "manifest.json"
    return MANIFEST


def build_summary(rows: list[dict], exp: Path, scenario: str, seed: int, limit: int, top_k: int = TOP_K) -> dict:
    by_model: dict[str, dict] = {}
    images = None
    classes = None
    for row in rows:
        summary = exp / "results" / row["tag"] / f"summary_{row['tag']}.json"
        if not summary.exists():
            continue
        data = read_json(summary)
        images = images or data.get("images")
        classes = classes or data.get("classes")
        by_model[row["tag"]] = {
            "label": row["label"],
            "role": row["role"],
            "run_id": row_run_id(exp, row["tag"]),
            "metrics": {key: data.get(key) for key in METRICS if isinstance(data.get(key), (int, float))},
            "metrics_brands": metrics_for_run(exp / "results" / row["tag"], row["tag"]),
        }
    ordered = dict(
        sorted(by_model.items(), key=lambda item: (-(item[1]["metrics"].get("mAP@0.5 (VOC)") or 0), item[0]))
    )
    return {
        "experiment": exp.name,
        "domain": "logos",
        "scenario": scenario,
        "created_at": now_iso(),
        "seed": seed,
        "exemplars": EXEMPLARS,
        "top_k": top_k,
        "limit": limit,
        "images": images,
        "classes": classes,
        "scoring": "ранжирование по близости без порогов и правила оценки",
        "manifest": {
            "path": rel(_dataset_manifest(scenario)),
            "sha256": sha256_file(_dataset_manifest(scenario)),
        },
        "by_model": ordered,
        "note": (
            "Сравнение моделей при прочих равных: один манифест, одни эталоны, один сид. "
            "Пороги не применяются, потому что они подбираются под конкретный кодировщик."
        ),
    }


def render_markdown(summary: dict) -> str:
    main = next((key for key, value in summary["by_model"].items() if value["role"] == "main"), None)
    base = (
        summary["by_model"].get(main, {}).get("metrics_brands", {}).get("mAP@0.5 (VOC)") if main else None
    )
    lines = [
        f"# Матрица моделей: {summary['scenario']}",
        "",
        f"Сид {summary['seed']}, эталонов на бренд: {summary['exemplars']}, кадров: {summary.get('images', 'из манифеста')}.",
        f"Оценка: {summary['scoring']}.",
        "mAP@0,5 (бренды) — варианты написания сведены к базовому имени; mAP@0,5 (варианты) — строгая оценка пайплайна.",
        "",
        "| Модель | Роль | mAP@0,5 (бренды) | mAP@0,5 (варианты) | Δ к основной, п.п. | Precision | Recall | Полнота предложений | Точность на найденном | R@1 (GT) | с/кадр |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    role_titles = {"candidate": "вариант", "main": "основная", "reference": "верхняя граница"}
    for key, item in summary["by_model"].items():
        metrics = item["metrics"]
        brands = item.get("metrics_brands") or {}
        brand_value = brands.get("mAP@0.5 (VOC)")
        delta = ""
        if base is not None and brand_value is not None:
            delta = f"{(brand_value - base) * 100:+.1f}".replace(".", ",")

        def fmt(metric: str) -> str:
            number = metrics.get(metric)
            if number is None:
                return "—"
            if metric == "sec_per_image":
                return f"{number:.2f}"
            return f"{number:.4f}".replace(".", ",")

        lines.append(
            "| {label} | {role} | {brands} | {map} | {delta} | {precision} | {recall} | {proposal} | {classification} | {recognition} | {seconds} |".format(
                label=item["label"],
                role=role_titles.get(item["role"], item["role"]),
                brands="—" if brand_value is None else f"{brand_value:.4f}".replace(".", ","),
                map=fmt("mAP@0.5 (VOC)"),
                delta=delta,
                precision=fmt("precision"),
                recall=fmt("recall"),
                proposal=fmt("proposal_recall@0.5"),
                classification=fmt("classification_accuracy_on_hits"),
                recognition=fmt("recognition_on_true_boxes"),
                seconds=fmt("sec_per_image"),
            )
        )
    lines.extend(
        [
            "",
            "«Верхняя граница» — модель, видевшая бренды зачёта при обучении. Она показывает потолок, а не достижимый результат на новых брендах.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", required=True, help="папка эксперимента")
    parser.add_argument(
        "--scenario",
        required=True,
        choices=[
            "encoders",
            "detectors",
            "external_encoders",
            "external_detectors",
            "text_signal",
            "za_detectors",
            "africa_logodet",
            "large_encoders",
        ],
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--top-k", type=int, default=TOP_K, help="предложений первой ступени на кадр")
    parser.add_argument("--limit", type=int, default=0, help="ограничить число кадров (smoke)")
    parser.add_argument("--only", nargs="*", default=[], help="только указанные теги")
    parser.add_argument("--force", action="store_true", help="перезапустить даже при готовом summary")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    exp = (ROOT / args.exp).resolve()
    if not exp.exists():
        print(f"Нет папки эксперимента: {exp}", file=sys.stderr)
        return 2
    ensure_inputs()

    builders = {
        "encoders": rows_encoders,
        "detectors": rows_detectors,
        "external_encoders": rows_external_encoders,
        "external_detectors": rows_external_detectors,
        "text_signal": rows_text_signal,
        "za_detectors": rows_za_detectors,
        "africa_logodet": rows_africa_logodet,
        "large_encoders": rows_large_encoders,
    }
    rows = builders[args.scenario](args.seed)
    if args.only:
        wanted = {item.lower() for item in args.only}
        rows = [row for row in rows if row["tag"].lower() in wanted]
        if not rows:
            print("Нет строк по фильтру --only", file=sys.stderr)
            return 2

    cache = None
    if args.scenario in {"encoders", "external_encoders", "text_signal", "large_encoders"}:
        detector = rows[0]["weights"]
        cache = (
            ROOT
            / "work"
            / exp.name
            / f"seed{args.seed}"
            / f"proposals_{detector.stem}_k{args.top_k}_n{args.limit or 'all'}.json"
        )

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    todo = []
    for row in rows:
        summary = exp / "results" / row["tag"] / f"summary_{row['tag']}.json"
        if summary.exists() and not args.force:
            print(f"[готово] {row['tag']} — {row['label']}")
            continue
        todo.append(row)

    if not todo:
        print("Все строки уже посчитаны, пересобираю сводку")
    for row in todo:
        run_id = f"{stamp}_{row['tag']}"
        (exp / "results" / row["tag"]).mkdir(parents=True, exist_ok=True)
        (exp / "results" / row["tag"] / "run_id.txt").write_text(run_id + "\n", encoding="utf-8")
        wrapper = build_commands(row, exp, args.seed, run_id, args.limit, cache, args.top_k)
        print(f"\n=== {row['tag']}: {row['label']} ===")
        print("  " + " ".join(wrapper))
        if args.dry_run:
            continue
        code = subprocess.run(wrapper, cwd=str(ROOT)).returncode
        if code != 0:
            print(f"  прогон {row['tag']} завершился с кодом {code}", file=sys.stderr)
            if not args.continue_on_error:
                return code

    if args.dry_run:
        return 0

    summary = build_summary(rows, exp, args.scenario, args.seed, args.limit, args.top_k)
    write_json(exp / "summary.json", summary)
    (exp / "matrix.md").write_text(render_markdown(summary), encoding="utf-8")
    print(f"\nСводка: {rel(exp / 'summary.json')}")
    print(render_markdown(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
