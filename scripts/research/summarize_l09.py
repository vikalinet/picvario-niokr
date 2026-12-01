"""Сводка L09: помогает ли синтетика эталонов на чужом наборе.

    python scripts/research/summarize_l09.py --exp experiments/logos/L09_negative_results --seed 7

Сравниваются два прогона на LogoDet-3K: база (k=3) и k=3 + синтетические
варианты. Разница mAP — с интервалом по кадрам (bootstrap).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from logo_service.metrics import mean_ap  # noqa: E402

from common import now_iso, read_json, write_json  # noqa: E402

BASE_TAG = "logodet_base_k3"
SYNTH_TAG = "logodet_synth4_k3"


def load_run(results: Path, tag: str) -> tuple[list[dict], dict[str, list[dict]] | None]:
    """Предсказания и разметка; замер внешних наборов кладёт их в корень results."""
    predictions = json.loads((results / f"predictions_{tag}.json").read_text(encoding="utf-8"))
    truth_path = results / f"truth_{tag}.json"
    truth = json.loads(truth_path.read_text(encoding="utf-8")) if truth_path.exists() else None
    return predictions, truth


def bootstrap_delta(
    first: list[dict],
    second: list[dict],
    truth: dict[str, list[dict]],
    samples: int = 1000,
    seed: int = 7,
) -> dict:
    """Интервал разницы mAP (второй минус первый) с ресэмплингом кадров."""
    by_file_first: dict[str, list[dict]] = defaultdict(list)
    by_file_second: dict[str, list[dict]] = defaultdict(list)
    for row in first:
        by_file_first[row["file"]].append(row)
    for row in second:
        by_file_second[row["file"]].append(row)
    names = sorted(truth)
    generator = random.Random(seed)
    deltas = []
    for _ in range(samples):
        chosen = [generator.choice(names) for _ in names]
        truth_sample: dict[str, list[dict]] = {}
        rows_first: list[dict] = []
        rows_second: list[dict] = []
        for index, name in enumerate(chosen):
            alias = f"{name}#{index}"
            truth_sample[alias] = truth[name]
            rows_first.extend({**row, "file": alias} for row in by_file_first[name])
            rows_second.extend({**row, "file": alias} for row in by_file_second[name])
        deltas.append(
            mean_ap(rows_second, truth_sample, 0.5, "voc") - mean_ap(rows_first, truth_sample, 0.5, "voc")
        )
    deltas.sort()
    return {
        "samples": samples,
        "mean": round(sum(deltas) / len(deltas), 4),
        "p2_5": round(deltas[int(0.025 * len(deltas))], 4),
        "p97_5": round(deltas[int(0.975 * len(deltas))], 4),
        "share_better": round(sum(1 for value in deltas if value > 0) / len(deltas), 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    results = args.exp / "results" / f"seed{args.seed}"
    base_summary = read_json(results / f"summary_{BASE_TAG}.json")
    synth_summary = read_json(results / f"summary_{SYNTH_TAG}.json")

    def rule_metrics(summary: dict) -> dict:
        block = summary.get("metrics_rule") or summary.get("metrics") or {}
        return {
            "mAP@0.5": block.get("mAP@0.5 (VOC)"),
            "precision": block.get("precision"),
            "recall": block.get("recall"),
        }

    base_predictions, base_truth = load_run(results, BASE_TAG)
    synth_predictions, synth_truth = load_run(results, SYNTH_TAG)

    bootstrap = None
    if args.bootstrap > 0 and base_truth is not None and synth_truth is not None:
        bootstrap = bootstrap_delta(base_predictions, synth_predictions, base_truth, samples=args.bootstrap)
    delta = round(rule_metrics(synth_summary).get("mAP@0.5", 0) - rule_metrics(base_summary).get("mAP@0.5", 0), 4)

    summary = {
        "experiment": args.exp.name,
        "domain": "logos",
        "created_at": now_iso(),
        "seed": args.seed,
        "dataset": "logodet",
        "by_variant": {
            "base_k3": rule_metrics(base_summary),
            "synthetic4_k3": rule_metrics(synth_summary),
        },
        "delta_mAP_synthetic_minus_base": delta,
        "bootstrap": bootstrap,
        "note": "Один набор (LogoDet-3K, 48 брендов, 1000 кадров), один сид. "
        "Синтетика — те же искажения ТЗ, что в конвейере; меняется только галерея. "
        + ("" if bootstrap else "Интервал не построен: замер не сохраняет truth по кадрам."),
    }
    write_json(args.exp / "summary.json", summary)

    lines = [
        "# L09: синтетика эталонов на чужом наборе",
        "",
        "| Вариант | mAP@0,5 | Precision | Recall |",
        "|---|---:|---:|---:|",
    ]
    for name, row in summary["by_variant"].items():
        lines.append(f"| {name} | {row['mAP@0.5']} | {row['precision']} | {row['recall']} |")
    lines += ["", f"Разница: {delta:+.4f} mAP (синтетика минус база)."]
    if bootstrap:
        lines.append(
            f"95 % интервал: [{bootstrap['p2_5']:+.4f}; {bootstrap['p97_5']:+.4f}], "
            f"доля ресэмплов лучше {bootstrap['share_better']:.1%}."
        )
    (args.exp / "l09.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Сводка: {args.exp / 'summary.json'}")
    print(f"  база {summary['by_variant']['base_k3']['mAP@0.5']}, синтетика {summary['by_variant']['synthetic4_k3']['mAP@0.5']}")
    if bootstrap:
        print(f"  разница {delta:+.4f} [{bootstrap['p2_5']:+.4f}; {bootstrap['p97_5']:+.4f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
