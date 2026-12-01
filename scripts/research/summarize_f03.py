"""Сводка F03: TAR и разрыв при разных способах калибровки.

    python scripts/research/summarize_f03.py --exp experiments/faces/F03_calibration
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import now_iso, read_json, write_json  # noqa: E402

PACKS = {"m0": ("M0", "MobileFaceNet (buffalo_s)"), "m1": ("M1", "ResNet50 (buffalo_l)"), "m2": ("M2", "ResNet100 (antelopev2)")}
MODES = ("global", "calibrated", "calibrated_anyneg", "fsn")
LABELS = {
    "global": "общий порог",
    "calibrated": "порог на подгруппу",
    "calibrated_anyneg": "порог на подгруппу, чужие — все",
    "fsn": "FSN",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", type=Path, required=True)
    args = parser.parse_args()

    by_model: dict[str, dict] = {}
    for tag, (model, label) in PACKS.items():
        path = args.exp / "results" / f"summary_f03_{tag}.json"
        if not path.exists():
            continue
        data = read_json(path)
        by_model[model] = {
            "label": label,
            "embedding": data.get("embeddings"),
            "people": data.get("people"),
            "by_mode": {
                mode: {
                    "TAR": data.get(f"TAR_{mode}"),
                    "gap_pp": data.get(f"gap_{mode}_pp"),
                    "FAR_ratio": data.get(f"FAR_ratio_{mode}"),
                }
                for mode in MODES
            },
        }

    summary = {
        "experiment": args.exp.name,
        "domain": "faces",
        "created_at": now_iso(),
        "primary_metric": "TAR@FAR=1e-3",
        "by_model": by_model,
        "note": (
            "Калибровка не меняет эмбеддинги: сравниваются правила выбора порога. "
            "Общий порог — как в протоколе; порог на подгруппу выравнивает FAR, "
            "но может увеличить разрыв TAR; FSN — нормализация без меток групп."
        ),
    }
    write_json(args.exp / "summary.json", summary)

    lines = ["# F03: калибровка порога", "", "| Модель | Правило | TAR | Разрыв, п.п. |", "|---|---|---:|---:|"]
    for model, block in by_model.items():
        for mode, row in block["by_mode"].items():
            lines.append(f"| {block['label']} | {LABELS[mode]} | {row['TAR']:.4f} | {row['gap_pp']:.2f} |")
    lines.append("")
    (args.exp / "f03.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Сводка: {args.exp / 'summary.json'}")
    for model, block in by_model.items():
        print(f"  {model}: " + ", ".join(f"{m}={r['gap_pp']:.2f}" for m, r in block["by_mode"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
