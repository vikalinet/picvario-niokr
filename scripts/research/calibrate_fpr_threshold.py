"""Калибровка порога FPR на чистых фото и проверка на отложенной половине.

Закрывает вопрос приёмки: цель FPR ≤ 2 % достигается выбором порога на наборе
без логотипов, а не фиксированной константой 1,3.

    python scripts/research/calibrate_fpr_threshold.py \
        --positives results/predictions_fpr_pos.json \
        --negatives results/predictions_fpr_neg.json \
        --truth results/truth_fpr_pos.json \
        --target 0.02 --out results/fpr_calibration.json

Половина чистых фото (детерминированно, по md5 имени) идёт на калибровку,
вторая — на контроль. Порог выбирается как минимальный, при котором FPR на
калибровке не превышает цель: это максимум полноты при заданном ограничении.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from logo_service.metrics import match, mean_ap  # noqa: E402


def split_files(files: list[str], share: float = 0.5, seed: int = 7) -> tuple[list[str], list[str]]:
    ordered = sorted(files, key=lambda name: hashlib.md5(f"{seed}:{name}".encode("utf-8")).hexdigest())
    cut = int(round(len(ordered) * share))
    return ordered[:cut], ordered[cut:]


def fpr_on(predictions: list[dict], files: set[str]) -> tuple[int, float]:
    flagged = {prediction["file"] for prediction in predictions if prediction["file"] in files}
    return len(flagged), round(len(flagged) / len(files), 4) if files else 0.0


def choose_threshold(
    negatives: list[dict], calibration_files: set[str], target: float
) -> tuple[float, int]:
    """Минимальный порог, при котором на калибровке FPR не выше цели."""
    scores = sorted({float(item["score"]) for item in negatives}, reverse=True)
    best = (0.0, 0)
    for threshold in scores:
        chosen = [item for item in negatives if float(item["score"]) >= threshold]
        flagged, fpr = fpr_on(chosen, calibration_files)
        if fpr <= target:
            best = (threshold, flagged)
    if best == (0.0, 0):
        top = scores[0] if scores else 0.0
        chosen = [item for item in negatives if float(item["score"]) >= top]
        flagged, _fpr = fpr_on(chosen, calibration_files)
        best = (round(top, 4), flagged)
    return round(best[0], 4), best[1]


def positive_metrics(predictions: list[dict], truth: dict[str, list[dict]], threshold: float) -> dict:
    chosen = [item for item in predictions if float(item["score"]) >= threshold]
    matched, _ = match(chosen, truth, 0.5)
    true_positives = sum(1 for _, hit, _index in matched if hit)
    objects = sum(len(value) for value in truth.values())
    return {
        "mAP@0.5": round(mean_ap(chosen, truth, 0.5, "voc"), 4),
        "precision": round(true_positives / len(chosen), 4) if chosen else 0.0,
        "recall": round(true_positives / objects, 4) if objects else 0.0,
        "FPR_1_minus_precision": round(1 - true_positives / len(chosen), 4) if chosen else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positives", type=Path, required=True)
    parser.add_argument("--negatives", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    parser.add_argument(
        "--negative-truth",
        type=Path,
        default=None,
        help="разметка чистых фото: задаёт полный список кадров, а не только те, где были находки",
    )
    parser.add_argument("--target", type=float, default=0.02)
    parser.add_argument("--share", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--label", default="")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    positives = json.loads(args.positives.read_text(encoding="utf-8"))
    negatives = json.loads(args.negatives.read_text(encoding="utf-8"))
    truth = json.loads(args.truth.read_text(encoding="utf-8"))

    negative_files = (
        sorted(json.loads(args.negative_truth.read_text(encoding="utf-8")))
        if args.negative_truth is not None
        else sorted({item["file"] for item in negatives})
    )
    calibration, evaluation = split_files(negative_files, args.share, args.seed)
    threshold, flagged_calibration = choose_threshold(negatives, set(calibration), args.target)

    eval_predictions = [item for item in negatives if float(item["score"]) >= threshold]
    flagged_evaluation, fpr_evaluation = fpr_on(eval_predictions, set(evaluation))

    summary = {
        "label": args.label,
        "target": args.target,
        "negative_images": len(negative_files),
        "calibration_images": len(calibration),
        "evaluation_images": len(evaluation),
        "threshold": threshold,
        "calibration": {"flagged": flagged_calibration, "FPR": round(flagged_calibration / max(1, len(calibration)), 4)},
        "evaluation": {"flagged": flagged_evaluation, "FPR": fpr_evaluation},
        "positives": positive_metrics(positives, truth, threshold),
        "note": "Порог выбран на первой половине чистых фото под цель FPR и проверен на второй; "
        "полнота — на кадрах QMUL при том же пороге.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# Калибровка FPR: {args.label}".strip(),
        "",
        f"Цель FPR ≤ {args.target:.0%}; калибровка {len(calibration)} фото, контроль {len(evaluation)}.",
        "",
        "| Что | Значение |",
        "|---|---:|",
        f"| Порог | {threshold:.4f} |",
        f"| FPR на калибровке | {summary['calibration']['FPR']:.4f} ({flagged_calibration} фото) |",
        f"| FPR на контроле | {fpr_evaluation:.4f} ({flagged_evaluation} фото) |",
        f"| Полнота на QMUL | {summary['positives']['recall']:.4f} |",
        f"| Precision на QMUL | {summary['positives']['precision']:.4f} |",
    ]
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Записано: {args.out}")
    print(
        f"  порог {threshold:.4f}: FPR калибровка {summary['calibration']['FPR']}, "
        f"контроль {fpr_evaluation}, recall {summary['positives']['recall']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
