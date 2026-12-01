"""Сводка L01 по сидам: known/new и разрыв для сидов 7, 8, 9.

    python scripts/research/summarize_l01_seeds.py --exp experiments/logos/L01_known_vs_new

Сид 7 лежит в results/ корнем, остальные — в results/seedN/. Скрипт не
перезаписывает существующий summary.json целиком: добавляет блок `seeds`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from brand_level import metrics_for_run  # noqa: E402
from common import now_iso, read_json, write_json  # noqa: E402

TAGS = {
    "known_recall": "known_recall600",
    "new_recall": "new_recall600",
    "known_balance": "known_bal600",
    "new_balance": "new_bal600",
}


def seed_dirs(exp: Path) -> dict[str, Path]:
    found = {}
    if (exp / "results" / "known_recall600").exists():
        found["7"] = exp / "results"
    for path in sorted((exp / "results").glob("seed*")):
        if path.is_dir():
            found[path.name.removeprefix("seed")] = path
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", type=Path, required=True)
    args = parser.parse_args()

    main_summary_path = args.exp / "summary.json"
    existing = read_json(main_summary_path) if main_summary_path.exists() else {}
    by_seed: dict[str, dict] = {}
    for seed, base in seed_dirs(args.exp).items():
        row = {}
        for label, tag in TAGS.items():
            run_dir = base / tag
            summary_path = run_dir / f"summary_{tag}.json"
            if summary_path.exists():
                data = read_json(summary_path)
                row[label] = {
                    "mAP_frame": data.get("mAP@0.5 (VOC)"),
                    "mAP_brand": metrics_for_run(run_dir, tag).get("mAP@0.5 (VOC)"),
                    "precision": data.get("precision"),
                    "recall": data.get("recall"),
                }
                continue
            if seed != "7":
                continue
            scenario = (existing.get("by_scenario") or {}).get(tag)
            if scenario:
                brands = (scenario.get("metrics_brands") or {}).get("mAP@0.5 (VOC)")
                row[label] = {
                    "mAP_frame": (scenario.get("metrics") or {}).get("mAP@0.5 (VOC)"),
                    "mAP_brand": brands,
                    "precision": (scenario.get("metrics") or {}).get("precision"),
                    "recall": (scenario.get("metrics") or {}).get("recall"),
                }
        if "known_recall" in row and "new_recall" in row:
            row["gap_recall_pp"] = round(
                (row["known_recall"]["mAP_brand"] - row["new_recall"]["mAP_brand"]) * 100, 2
            )
        if "known_balance" in row and "new_balance" in row:
            row["gap_balance_pp"] = round(
                (row["known_balance"]["mAP_brand"] - row["new_balance"]["mAP_brand"]) * 100, 2
            )
        if not row:
            continue
        by_seed[seed] = row

    def aggregate(label: str, key: str) -> dict:
        values = [row[label][key] for row in by_seed.values() if label in row and row[label].get(key) is not None]
        if not values:
            return {}
        return {"values": values, "mean": round(sum(values) / len(values), 4), "range": [min(values), max(values)]}

    aggregates = {
        label: {
            "mAP_brand": aggregate(label, "mAP_brand"),
            "mAP_frame": aggregate(label, "mAP_frame"),
        }
        for label in TAGS
    }
    gap_values = [row["gap_recall_pp"] for row in by_seed.values() if "gap_recall_pp" in row]
    balance_gap_values = [row["gap_balance_pp"] for row in by_seed.values() if "gap_balance_pp" in row]
    gaps = {
        "recall_pp": {
            "values": gap_values,
            "mean": round(sum(gap_values) / len(gap_values), 2) if gap_values else None,
            "range": [min(gap_values), max(gap_values)] if gap_values else None,
        },
        "balance_pp": {
            "values": balance_gap_values,
            "mean": round(sum(balance_gap_values) / len(balance_gap_values), 2) if balance_gap_values else None,
            "range": [min(balance_gap_values), max(balance_gap_values)] if balance_gap_values else None,
        },
    }

    summary_path = args.exp / "summary.json"
    summary = read_json(summary_path) if summary_path.exists() else {}
    summary.update(
        {
            "experiment": args.exp.name,
            "domain": "logos",
            "updated_at": now_iso(),
            "seeds": by_seed,
            "seed_aggregates": aggregates,
            "seed_gaps": gaps,
            "note_seeds": "Сид 7 — исходный прогон; сиды 8/9 — повторы с другим разбиением и эталонами.",
        }
    )
    write_json(summary_path, summary)

    lines = ["# L01: повторы по сидам", "", "| Сид | known R, бренды | new R, бренды | Разрыв, п.п. |", "|---|---:|---:|---:|"]
    for seed, row in sorted(by_seed.items(), key=lambda item: int(item[0])):
        known = row.get("known_recall", {}).get("mAP_brand")
        new = row.get("new_recall", {}).get("mAP_brand")
        gap = row.get("gap_recall_pp")
        lines.append(f"| {seed} | {known if known is not None else '—'} | {new if new is not None else '—'} | {gap if gap is not None else '—'} |")
    lines.append("")
    (args.exp / "seeds.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Сводка: {summary_path}")
    for seed, row in sorted(by_seed.items(), key=lambda item: int(item[0])):
        print(f"  seed {seed}: gap {row.get('gap_recall_pp')} п.п.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
