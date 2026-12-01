"""Подбор порога `min_final_score` на dev и проверка переноса на test.

Проверяет рекомендацию «порог выбирать на dev»: берём dev-предсказания,
перебираем порог по mAP@0,5 на уровне брендов, фиксируем лучший и смотрим, что
он даёт на закрытом test — включая сценарий новых брендов.

    python scripts/research/tune_threshold_dev.py \
        --dev-predictions .../dev_new/predictions_dev_new.json \
        --dev-truth .../dev_new/truth_dev_new.json \
        --test-predictions .../new_recall600/predictions_new_recall600.json \
        --test-truth .../new_recall600/truth_new_recall600.json \
        --baseline-threshold 1.3 --label new \
        --out .../seed8/dev_threshold_new.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "research"))

from brand_level import merge  # noqa: E402
from logo_service.metrics import match, mean_ap  # noqa: E402


def score_of(prediction: dict) -> float:
    return float(prediction.get("final_score", prediction["score"]))


def filter_at(predictions: list[dict], threshold: float) -> list[dict]:
    return [prediction for prediction in predictions if score_of(prediction) >= threshold]


def brand_map(predictions: list[dict], truth: dict[str, list[dict]]) -> float:
    merged_predictions, merged_truth = merge(predictions, truth)
    return round(mean_ap(merged_predictions, merged_truth, 0.5, "voc"), 4)


def frame_metrics(predictions: list[dict], truth: dict[str, list[dict]]) -> dict:
    matched, _ = match(predictions, truth, 0.5)
    true_positives = sum(1 for _, hit, _index in matched if hit)
    objects = sum(len(value) for value in truth.values())
    return {
        "frame_mAP@0.5": round(mean_ap(predictions, truth, 0.5, "voc"), 4),
        "precision": round(true_positives / len(predictions), 4) if predictions else 0.0,
        "recall": round(true_positives / objects, 4) if objects else 0.0,
        "FPR_1_minus_precision": round(1 - true_positives / len(predictions), 4) if predictions else 0.0,
        "predictions": len(predictions),
    }


def grid(scores: list[float], step: float) -> list[float]:
    if not scores:
        return [0.0]
    low = 0.0
    high = round(max(scores) + step, 2)
    count = int(round((high - low) / step))
    return [round(low + step * index, 2) for index in range(count + 1)]


def evaluate(predictions: list[dict], truth: dict[str, list[dict]], threshold: float) -> dict:
    chosen = filter_at(predictions, threshold)
    return {"threshold": threshold, "brand_mAP@0.5": brand_map(chosen, truth), **frame_metrics(chosen, truth)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-predictions", type=Path, required=True)
    parser.add_argument("--dev-truth", type=Path, required=True)
    parser.add_argument("--test-predictions", type=Path, required=True)
    parser.add_argument("--test-truth", type=Path, required=True)
    parser.add_argument("--baseline-threshold", type=float, default=1.3)
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--label", default="")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    dev_predictions = json.loads(args.dev_predictions.read_text(encoding="utf-8"))
    dev_truth = json.loads(args.dev_truth.read_text(encoding="utf-8"))
    test_predictions = json.loads(args.test_predictions.read_text(encoding="utf-8"))
    test_truth = json.loads(args.test_truth.read_text(encoding="utf-8"))

    curve = [evaluate(dev_predictions, dev_truth, threshold) for threshold in grid([score_of(p) for p in dev_predictions], args.step)]
    best = max(curve, key=lambda item: item["brand_mAP@0.5"])

    def f1(item: dict) -> float:
        precision, recall = item["precision"], item["recall"]
        return 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    best_f1 = max(curve, key=f1)
    test_at_best = evaluate(test_predictions, test_truth, best["threshold"])
    test_at_baseline = evaluate(test_predictions, test_truth, args.baseline_threshold)
    test_at_f1 = evaluate(test_predictions, test_truth, best_f1["threshold"])

    summary = {
        "label": args.label,
        "dev": {
            "predictions": str(args.dev_predictions),
            "frames": len(dev_truth),
            "best_map_threshold": best["threshold"],
            "best_map_brand_mAP@0.5": best["brand_mAP@0.5"],
            "best_f1_threshold": best_f1["threshold"],
            "best_f1": round(f1(best_f1), 4),
            "best_f1_brand_mAP@0.5": best_f1["brand_mAP@0.5"],
            "curve": curve,
        },
        "test": {
            "at_map_threshold": test_at_best,
            "at_f1_threshold": test_at_f1,
            "at_baseline": test_at_baseline,
            "delta_brand_mAP_at_map_threshold": round(
                test_at_best["brand_mAP@0.5"] - test_at_baseline["brand_mAP@0.5"], 4
            ),
            "delta_brand_mAP_at_f1_threshold": round(
                test_at_f1["brand_mAP@0.5"] - test_at_baseline["brand_mAP@0.5"], 4
            ),
        },
        "note": "Порог выбирается на dev двумя критериями (mAP по брендам и F1) и переносится на test без подстройки. "
        "mAP-критерий всегда выбирает минимальный порог: AP не зависит от порога отсечения.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# Порог на dev: {args.label}".strip(),
        "",
        f"По mAP брендов dev выбирает порог {best['threshold']:.2f} (это ожидаемо: AP не зависит от порога).",
        f"По F1 dev выбирает порог {best_f1['threshold']:.2f} (F1 {f1(best_f1):.4f}).",
        "",
        "| Набор, порог | mAP брендов | mAP кадров | Precision | Recall | 1 − P | Находок |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| dev, {best['threshold']:.2f} (mAP) | {best['brand_mAP@0.5']:.4f} | {best['frame_mAP@0.5']:.4f} | "
        f"{best['precision']:.4f} | {best['recall']:.4f} | {best['FPR_1_minus_precision']:.4f} | {best['predictions']} |",
        f"| test, {best['threshold']:.2f} (mAP) | {test_at_best['brand_mAP@0.5']:.4f} | {test_at_best['frame_mAP@0.5']:.4f} | "
        f"{test_at_best['precision']:.4f} | {test_at_best['recall']:.4f} | {test_at_best['FPR_1_minus_precision']:.4f} | "
        f"{test_at_best['predictions']} |",
        f"| test, {best_f1['threshold']:.2f} (F1) | {test_at_f1['brand_mAP@0.5']:.4f} | {test_at_f1['frame_mAP@0.5']:.4f} | "
        f"{test_at_f1['precision']:.4f} | {test_at_f1['recall']:.4f} | {test_at_f1['FPR_1_minus_precision']:.4f} | "
        f"{test_at_f1['predictions']} |",
        f"| test, {args.baseline_threshold:.1f} | {test_at_baseline['brand_mAP@0.5']:.4f} | "
        f"{test_at_baseline['frame_mAP@0.5']:.4f} | {test_at_baseline['precision']:.4f} | "
        f"{test_at_baseline['recall']:.4f} | {test_at_baseline['FPR_1_minus_precision']:.4f} | "
        f"{test_at_baseline['predictions']} |",
        "",
        f"Разница на test: {summary['test']['delta_brand_mAP_at_map_threshold']:+.4f} mAP по брендам "
        f"(порог по mAP); {summary['test']['delta_brand_mAP_at_f1_threshold']:+.4f} (порог по F1).",
    ]
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Записано: {args.out}")
    print(f"  dev по mAP {best['threshold']}: mAP брендов {best['brand_mAP@0.5']}")
    print(f"  dev по F1 {best_f1['threshold']}: F1 {f1(best_f1):.4f}, mAP брендов {best_f1['brand_mAP@0.5']}")
    print(
        f"  test: по mAP {test_at_best['brand_mAP@0.5']}, по F1 {test_at_f1['brand_mAP@0.5']}, "
        f"на {args.baseline_threshold} {test_at_baseline['brand_mAP@0.5']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
