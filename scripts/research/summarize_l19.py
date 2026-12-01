"""Сводка L19: одиночные детекторы и способы слияния на одних кадрах.

    python scripts/research/summarize_l19.py \
        --exp experiments/logos/L19_detector_ensemble --seed 7

Числа берутся из `results/<tag>/summary_<tag>.json`; бренд-уровень
пересчитывается по сохранённым находкам. Формат `summary.json` — как у матриц
L05/L13, чтобы отчёт мог ссылаться на `by_model.<tag>.metrics_brands`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from brand_level import metrics_for_run  # noqa: E402
from common import now_iso, read_json, write_json  # noqa: E402

ROWS = {
    "ens_owlvit": ("OWL-ViT, открытый словарь", "candidate"),
    "ens_frcnn_new": ("Faster R-CNN без брендов зачёта", "main"),
    "ens_wbf": ("WBF(D0+D2), калибровка на dev", "candidate"),
    "ens_nms": ("NMS(D0+D2), калибровка на dev", "candidate"),
    "ens_soft_nms": ("Soft-NMS(D0+D2), калибровка на dev", "candidate"),
    "ens_proben": ("ProbEn(D0+D2), калибровка на dev", "candidate"),
}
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--results-dir", type=Path, default=None, help="по умолчанию <exp>/results")
    parser.add_argument("--summary-out", type=Path, default=None, help="по умолчанию <exp>/summary.json")
    parser.add_argument("--matrix-out", type=Path, default=None, help="по умолчанию <exp>/matrix.md")
    args = parser.parse_args()

    exp = Path(args.exp).resolve()
    results_dir = args.results_dir.resolve() if args.results_dir else exp / "results"
    summary_out = args.summary_out or exp / "summary.json"
    matrix_out = args.matrix_out or exp / "matrix.md"
    by_model: dict[str, dict] = {}
    images = classes = None
    manifest = None
    for tag, (label, role) in ROWS.items():
        summary_path = results_dir / tag / f"summary_{tag}.json"
        if not summary_path.exists():
            summary_path = results_dir / f"summary_{tag}.json"
        if not summary_path.exists():
            print(f"пропуск {tag}: нет summary_{tag}.json")
            continue
        data = read_json(summary_path)
        images = images or data.get("images")
        classes = classes or data.get("classes")
        run_dir = results_dir / tag
        if not (run_dir / f"predictions_{tag}.json").exists():
            run_dir = results_dir
        marker = run_dir / "run_id.txt"
        by_model[tag] = {
            "label": label,
            "role": role,
            "run_id": marker.read_text(encoding="utf-8").strip() if marker.exists() else None,
            "metrics": {key: data.get(key) for key in METRICS if isinstance(data.get(key), (int, float))},
            "metrics_brands": metrics_for_run(run_dir, tag),
        }
        manifest = manifest or (results_dir / tag / "manifest.json")

    if not by_model:
        raise SystemExit("Нет ни одного прогона L19")

    ordered = dict(
        sorted(
            by_model.items(),
            key=lambda item: (-(item[1]["metrics"].get("mAP@0.5 (VOC)") or 0), item[0]),
        )
    )
    summary = {
        "experiment": exp.name,
        "domain": "logos",
        "scenario": "detector_ensemble",
        "created_at": now_iso(),
        "seed": args.seed,
        "images": images,
        "classes": classes,
        "scoring": "ранжирование без порогов; для ensemble — после калибровки на dev",
        "by_model": ordered,
        "note": (
            "WBF и альтернативы сравниваются с одиночными детекторами на одних кадрах. "
            "Калибровка подобрана на dev и не менялась после открытия теста; "
            "для сценария new используется detector_new, а не stage1."
        ),
    }
    write_json(summary_out, summary)

    lines = [
        "# L19: объединение детекторов",
        "",
        "| Способ | mAP (бренды) | Полнота предложений | Precision | Recall | R@1 (GT) | с/кадр |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tag, row in ordered.items():
        metrics = row["metrics"]
        brands = row["metrics_brands"].get("mAP@0.5 (VOC)")
        lines.append(
            f"| {row['label']} | {brands if brands is not None else '—'} | "
            f"{metrics.get('proposal_recall@0.5', '—')} | {metrics.get('precision', '—')} | "
            f"{metrics.get('recall', '—')} | {metrics.get('recognition_on_true_boxes', '—')} | "
            f"{metrics.get('sec_per_image', '—')} |"
        )
    (matrix_out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Сводка: {summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
