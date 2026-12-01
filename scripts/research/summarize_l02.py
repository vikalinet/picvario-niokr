"""Сводка L02: кривая mAP и R@1 по числу эталонов.

    python scripts/research/summarize_l02.py --exp experiments/logos/L02_exemplar_count --seed 8

Читает результаты прогонов `results/seed<N>/ex<k>/summary_ex<k>.json` и
пересчитывает mAP@0,5 на уровне брендов из сохранённых предсказаний.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from brand_level import metrics_for_run  # noqa: E402
from common import now_iso, read_json, write_json  # noqa: E402

K_VALUES = (0, 1, 3, 5)


def summarize_dirs(results: Path, ks=K_VALUES) -> dict[str, dict]:
    """Собирает метрики по k; отсутствующие прогоны пропускает."""
    by_k: dict[str, dict] = {}
    for k in ks:
        tag = f"ex{k}"
        run_dir = results / tag
        summary_path = run_dir / f"summary_{tag}.json"
        if not summary_path.exists():
            continue
        data = read_json(summary_path)
        by_k[str(k)] = {
            "mAP_frame": data.get("mAP@0.5 (VOC)"),
            "mAP_brand": metrics_for_run(run_dir, tag).get("mAP@0.5 (VOC)"),
            "R@1_true_boxes": data.get("recognition_on_true_boxes"),
            "precision": data.get("precision"),
            "recall": data.get("recall"),
            "proposal_recall": data.get("proposal_recall@0.5"),
            "sec_per_image": data.get("sec_per_image"),
            "images": data.get("images"),
        }
    return by_k


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=8)
    parser.add_argument("--scenario", choices=("new", "known"), default="new")
    args = parser.parse_args()

    suffix = "" if args.scenario == "new" else f"_{args.scenario}"
    results = args.exp / "results" / f"seed{args.seed}{suffix}"
    by_k = summarize_dirs(results)
    if not by_k:
        print(f"Нет результатов в {results}", file=sys.stderr)
        return 2

    summary = {
        "experiment": args.exp.name,
        "domain": "logos",
        "seed": args.seed,
        "created_at": now_iso(),
        "scenario": args.scenario,
        "by_k": by_k,
        "note": "k — число визуальных эталонов на бренд; k=0 — только текст. mAP@0,5 на уровне брендов.",
    }
    write_json(args.exp / f"summary{suffix}.json", summary)
    if args.scenario == "known":
        combined_path = args.exp / "summary.json"
        combined = read_json(combined_path) if combined_path.exists() else {}
        combined["scenarios"] = {"new": combined.get("by_k", {}), "known": by_k}
        combined["note"] = (
            "k — число визуальных эталонов на бренд; k=0 — только текст. "
            "mAP@0,5 на уровне брендов. by_k — сценарий new, scenarios — оба сценария."
        )
        write_json(combined_path, combined)

    lines = [
        f"# L02: сколько нужно эталонов ({args.scenario})",
        "",
        "| Эталонов | mAP@0,5 (бренды) | mAP@0,5 (кадры) | R@1 на истинных рамках | Precision | Recall |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for k, row in sorted(by_k.items(), key=lambda item: int(item[0])):
        lines.append(
            f"| {k} | {row['mAP_brand']} | {row['mAP_frame']} | {row['R@1_true_boxes']} | "
            f"{row['precision']} | {row['recall']} |"
        )
    lines.append("")
    (args.exp / f"l02{suffix}.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"Сводка: {args.exp / f'summary{suffix}.json'}")
    for k, row in sorted(by_k.items(), key=lambda item: int(item[0])):
        print(f"  k={k}: mAP брендов {row['mAP_brand']}, R@1 {row['R@1_true_boxes']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
