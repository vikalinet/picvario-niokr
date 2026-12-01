"""Байесовский гейт поверх готовых предсказаний.

Порт идеи из `logo_detection/scripts/exp/bayes_gate_eval.py`: каждое
предложение переоценивается наивным Байесом по пяти признакам
(`objectness`, `similarity`, `margin`, `text`, `logoness`), откалиброванным
логистической регрессией. В отличие от оригинала, признаки не считаются
заново: они уже лежат в `predictions_*.json`, поэтому прогон идёт на CPU.

Калибровка и пороги подбираются на dev-наборе, проверка — на закрытом test:

    python scripts/research/bayes_gate.py \
        --fit-predictions results/seed8/dev_known/predictions_dev_known.json \
        --fit-truth results/seed8/dev_known/truth_dev_known.json \
        --check-predictions results/seed8/known_recall600/predictions_known_recall600.json \
        --check-truth results/seed8/known_recall600/truth_known_recall600.json \
        --label known --out results/seed8/bayes_gate_known.json

Сравнение честное: базовая схема тоже подбирает свои два порога на том же dev,
иначе гейт выигрывал бы у сервисных констант, перенесённых из другого проекта.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from logo_service.metrics import iou, match, mean_ap  # noqa: E402

IOU_THRESHOLD = 0.5
BASELINE_MARGIN = 0.10
BASELINE_LOGONESS = 0.015
SERVICE_CUES = ("similarity", "margin", "text", "logoness")


def sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exponent = math.exp(value)
    return exponent / (1.0 + exponent)


def fit_logistic(values: list[float], labels: list[int], steps: int = 60) -> tuple[float, float]:
    """a, b для p = σ(a·x + b) по максимуму правдоподобия (метод Ньютона)."""
    if len(set(labels)) < 2:
        return 0.0, 0.0
    a, b, ridge = 0.0, 0.0, 1e-6
    for _ in range(steps):
        ga = gb = haa = hab = hbb = 0.0
        for x, y in zip(values, labels, strict=True):
            p = sigmoid(a * x + b)
            ga += (p - y) * x
            gb += p - y
            weight = p * (1.0 - p)
            haa, hab, hbb = haa + weight * x * x, hab + weight * x, hbb + weight
        haa, hbb = haa + ridge, hbb + ridge
        det = haa * hbb - hab * hab
        if abs(det) < 1e-12:
            break
        da, db = (hbb * ga - hab * gb) / det, (haa * gb - hab * ga) / det
        a, b = a - da, b - db
        if abs(da) + abs(db) < 1e-10:
            break
    return a, b


def rows_from(predictions: list[dict], truth: dict[str, list[dict]]) -> list[dict]:
    """Признаки и метки: cover — рамка накрывает любой логотип, tp — верный бренд."""
    rows = []
    for prediction in predictions:
        best_any = best_same = 0.0
        for obj in truth.get(prediction["file"], []):
            overlap = iou(tuple(prediction["bbox"]), tuple(obj["bbox"]))
            best_any = max(best_any, overlap)
            if obj["label"] == prediction["class_name"]:
                best_same = max(best_same, overlap)
        rows.append(
            {
                "file": prediction["file"],
                "bbox": prediction["bbox"],
                "class_name": prediction["class_name"],
                "similarity": float(prediction["score"]),
                "margin": float(prediction.get("margin", 0.0)),
                "text": float(prediction.get("text_score", 0.0)),
                "logoness": float(prediction.get("logoness", 0.0)),
                "objectness": float(prediction.get("objectness", 0.0)),
                "cover": best_any >= IOU_THRESHOLD,
                "tp": best_same >= IOU_THRESHOLD,
            }
        )
    return rows


def fit_model(rows: list[dict]) -> dict:
    gate = fit_logistic([row["objectness"] for row in rows], [int(row["cover"]) for row in rows])
    cues = {
        name: fit_logistic([row[name] for row in rows], [int(row["tp"]) for row in rows])
        for name in SERVICE_CUES
    }
    cues["objectness"] = gate
    prior = sum(1 for row in rows if row["tp"]) / max(1, len(rows))
    return {"cues": cues, "prior": prior}


def gate_probability(row: dict, gate: tuple[float, float]) -> float:
    a, b = gate
    return sigmoid(a * row["objectness"] + b)


def bayes_probability(row: dict, cues: dict[str, tuple[float, float]], prior: float) -> float:
    """Наивный Байес: сумма лог-шансов свидетельств с поправкой на априорные."""
    z = 0.0
    for name, (a, b) in cues.items():
        z += a * row[name] + b
    if 0.0 < prior < 1.0:
        z += (1 - len(cues)) * math.log(prior / (1.0 - prior))
    return sigmoid(z)


def score_on(rows: list[dict], truth: dict[str, list[dict]], keep, score) -> dict:
    kept = [
        {"file": row["file"], "bbox": row["bbox"], "class_name": row["class_name"], "score": score(row)}
        for row in rows
        if keep(row)
    ]
    matched, _ = match(kept, truth, IOU_THRESHOLD)
    true_positives = sum(1 for _, hit, _index in matched if hit)
    objects = sum(len(value) for value in truth.values())
    return {
        "mAP@0.5": round(mean_ap(kept, truth, IOU_THRESHOLD, "voc"), 4),
        "precision": round(true_positives / len(kept), 4) if kept else 0.0,
        "recall": round(true_positives / objects, 4) if objects else 0.0,
        "predictions": len(kept),
        "false_positives": len(kept) - true_positives,
        "fppi": round((len(kept) - true_positives) / len(truth), 4) if truth else 0.0,
    }


def baseline_keep(row: dict) -> bool:
    return row["margin"] >= BASELINE_MARGIN and row["logoness"] >= BASELINE_LOGONESS and row["similarity"] >= 0.0


def baseline_score(row: dict) -> float:
    return row["similarity"]


def tune_baseline(rows: list[dict], truth: dict[str, list[dict]]) -> tuple[float, float, float]:
    """Сетка margin × logoness по mAP на подборе — как в оригинале."""
    best = (BASELINE_MARGIN, BASELINE_LOGONESS, -1.0)
    for margin_step in range(0, 16):
        margin = round(0.01 * margin_step, 2)
        for logoness_step in range(-5, 6):
            logoness = round(0.01 * logoness_step, 2)
            result = score_on(
                rows,
                truth,
                lambda row, m=margin, logo=logoness: (
                    row["margin"] >= m and row["logoness"] >= logo and row["similarity"] >= 0.0
                ),
                baseline_score,
            )
            if result["mAP@0.5"] > best[2]:
                best = (margin, logoness, result["mAP@0.5"])
    return best


def tune_threshold(rows, truth, probability, step_count: int, step: float) -> tuple[float, float]:
    best = (0.0, -1.0)
    for index in range(1, step_count):
        threshold = round(step * index, 2)
        result = score_on(rows, truth, lambda row, t=threshold: probability(row) >= t, probability)
        if result["mAP@0.5"] > best[1]:
            best = (threshold, result["mAP@0.5"])
    return best


def tune_gate_threshold(rows: list[dict], truth: dict[str, list[dict]], gate_pick) -> tuple[float, float]:
    """Порог гейта поверх подобранной базы — по mAP на подборе, как в оригинале."""
    best = (0.0, -1.0)
    for index in range(1, 48):
        threshold = round(0.02 * index, 2)
        result = score_on(rows, truth, lambda row, t=threshold: gate_pick(row, t), baseline_score)
        if result["mAP@0.5"] > best[1]:
            best = (threshold, result["mAP@0.5"])
    return best


def bootstrap_difference(
    rows: list[dict],
    truth: dict[str, list[dict]],
    first,
    second,
    samples: int,
    seed: int = 7,
) -> dict:
    """Интервал разницы mAP: бутстрап по кадрам проверочного набора."""
    by_file: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_file[row["file"]].append(row)
    names = sorted(truth)
    generator = random.Random(seed)
    differences = []
    for _ in range(samples):
        chosen = [generator.choice(names) for _ in names]
        rows_sample: list[dict] = []
        truth_sample: dict[str, list[dict]] = {}
        for index, name in enumerate(chosen):
            alias = f"{name}#{index}"
            rows_sample.extend({**row, "file": alias} for row in by_file[name])
            truth_sample[alias] = truth[name]
        first_result = score_on(rows_sample, truth_sample, *first)
        second_result = score_on(rows_sample, truth_sample, *second)
        differences.append(second_result["mAP@0.5"] - first_result["mAP@0.5"])
    differences.sort()
    return {
        "samples": samples,
        "mean": round(sum(differences) / len(differences), 4),
        "p2_5": round(differences[int(0.025 * len(differences))], 4),
        "p97_5": round(differences[int(0.975 * len(differences))], 4),
        "share_better": round(sum(1 for value in differences if value > 0) / len(differences), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-predictions", type=Path, required=True)
    parser.add_argument("--fit-truth", type=Path, required=True)
    parser.add_argument("--check-predictions", type=Path, required=True)
    parser.add_argument("--check-truth", type=Path, required=True)
    parser.add_argument("--label", default="", help="метка набора: known или new")
    parser.add_argument("--bootstrap", type=int, default=1000, help="0 — без интервала")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    fit_predictions = json.loads(args.fit_predictions.read_text(encoding="utf-8"))
    fit_truth = json.loads(args.fit_truth.read_text(encoding="utf-8"))
    check_predictions = json.loads(args.check_predictions.read_text(encoding="utf-8"))
    check_truth = json.loads(args.check_truth.read_text(encoding="utf-8"))

    fit_rows = rows_from(fit_predictions, fit_truth)
    check_rows = rows_from(check_predictions, check_truth)
    if not fit_rows or not check_rows:
        print("Пустые наборы: проверьте предсказания и разметку", file=sys.stderr)
        return 2

    model = fit_model(fit_rows)
    cues = model["cues"]
    prior = model["prior"]
    gate = cues["objectness"]

    tuned_margin, tuned_logoness, tuned_map = tune_baseline(fit_rows, fit_truth)

    def tuned_keep(row: dict) -> bool:
        return (
            row["margin"] >= tuned_margin and row["logoness"] >= tuned_logoness and row["similarity"] >= 0.0
        )

    def gate_pick(row: dict, threshold: float) -> bool:
        return tuned_keep(row) and gate_probability(row, gate) >= threshold

    def bayes_pick(row: dict, threshold: float) -> bool:
        return bayes_probability(row, cues, prior) >= threshold

    gate_threshold, gate_map = tune_gate_threshold(fit_rows, fit_truth, gate_pick)
    bayes_threshold, bayes_map = tune_threshold(
        fit_rows, fit_truth, lambda row: bayes_probability(row, cues, prior), 20, 0.05
    )

    rules = [
        ("сервис: margin 0,10 + логотипность 0,015", baseline_keep, baseline_score),
        (f"база, подобрано: margin {tuned_margin} + логотипность {tuned_logoness}", tuned_keep, baseline_score),
        (f"гейт: objectness ≥ {gate_threshold}", lambda row: gate_pick(row, gate_threshold), baseline_score),
        (
            f"Байес: порог {bayes_threshold}",
            lambda row: bayes_pick(row, bayes_threshold),
            lambda row: bayes_probability(row, cues, prior),
        ),
    ]
    results = []
    for name, keep, score in rules:
        result = score_on(check_rows, check_truth, keep, score)
        results.append({"rule": name, **result})

    bootstrap = None
    if args.bootstrap > 0:
        bootstrap = bootstrap_difference(
            check_rows,
            check_truth,
            (tuned_keep, baseline_score),
            (lambda row: bayes_pick(row, bayes_threshold), lambda row: bayes_probability(row, cues, prior)),
            args.bootstrap,
            args.seed,
        )

    summary = {
        "label": args.label,
        "fit": {
            "predictions": str(args.fit_predictions),
            "truth": str(args.fit_truth),
            "rows": len(fit_rows),
            "frames": len(fit_truth),
            "positive_share": round(sum(1 for row in fit_rows if row["tp"]) / len(fit_rows), 4),
        },
        "check": {
            "predictions": str(args.check_predictions),
            "truth": str(args.check_truth),
            "rows": len(check_rows),
            "frames": len(check_truth),
        },
        "calibration": {
            "prior": round(prior, 4),
            "gate_threshold": gate_threshold,
            "gate_mAP_on_fit": round(gate_map, 4),
            "tuned_margin": tuned_margin,
            "tuned_logoness": tuned_logoness,
            "tuned_mAP_on_fit": round(tuned_map, 4),
            "bayes_threshold": bayes_threshold,
            "bayes_mAP_on_fit": round(bayes_map, 4),
            "cues": {name: {"a": round(a, 4), "b": round(b, 4)} for name, (a, b) in cues.items()},
        },
        "rules": results,
        "bootstrap_tuned_vs_bayes": bootstrap,
        "note": "Калибровка на dev, проверка на test; сравнение с базой, у которой пороги подобраны на том же dev.",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# Байесовский гейт: {args.label}".strip(),
        "",
        f"Подбор: {len(fit_rows)} находок на {len(fit_truth)} кадрах; проверка: "
        f"{len(check_rows)} находок на {len(check_truth)} кадрах.",
        "",
        "| Правило | mAP@0,5 | Precision | Recall | FPPI | Находок |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in results:
        lines.append(
            f"| {item['rule']} | {item['mAP@0.5']:.4f} | {item['precision']:.4f} | "
            f"{item['recall']:.4f} | {item['fppi']:.2f} | {item['predictions']} |"
        )
    if bootstrap:
        lines += [
            "",
            f"Разница «Байес − база, подобрано»: {bootstrap['mean']:+.4f} mAP, "
            f"95 % интервал [{bootstrap['p2_5']:+.4f}; {bootstrap['p97_5']:+.4f}], "
            f"доля ресэмплов лучше {bootstrap['share_better']:.1%}.",
        ]
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Записано: {args.out}")
    for item in results:
        print(f"  {item['rule']}: mAP {item['mAP@0.5']}, precision {item['precision']}, recall {item['recall']}")
    if bootstrap:
        print(
            f"  Байес − база: {bootstrap['mean']:+.4f} "
            f"[{bootstrap['p2_5']:+.4f}; {bootstrap['p97_5']:+.4f}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
