"""Сводка F04: перенос разрыва с BFW на RFW.

    python scripts/research/summarize_rfw.py \
        --input work/rfw/results.json \
        --exp experiments/faces/F04_rfw_transfer

RFW — независимый набор: 4 расы, по 6 000 пар на расу, 10 разбиений, FAR=1e-3.
Числа приходят из `eval_rfw.py`; сводка переводит имена паков в M0/M1 и
складывает `summary.json`, чтобы отчёт ссылался маркерами, а не руками.

Оговорки попадают в сводку явно: прогон прямой, без `run.py`, поэтому `run_id`
нет; RFW размечает только расу, без пола; абсолютную величину разрыва нельзя
сравнивать с BFW, только направление.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import now_iso, write_json  # noqa: E402

PACKS = {
    "buffalo_s": ("M0", "MobileFaceNet (buffalo_s)"),
    "buffalo_l": ("M1", "ResNet50 (buffalo_l)"),
    "antelopev2": ("M2", "ResNet100 (antelopev2)"),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--exp", type=Path, required=True)
    args = parser.parse_args()

    raw = json.loads(args.input.read_text(encoding="utf-8"))
    by_model = {}
    for pack, (model, label) in PACKS.items():
        if pack not in raw:
            continue
        block = raw[pack]
        by_race = {
            row["race"]: {
                "tar": round(float(row["tar"]), 4),
                "far": round(float(row["far"]), 6),
                "pairs": int(row["pairs"]),
                "missing_faces": int(row["missing_faces"]),
            }
            for row in block["by_race"]
        }
        by_model[model] = {
            "label": label,
            "pack": pack,
            "by_race": by_race,
            "tar_gap_pp": round(float(block["tar_gap_pp"]), 2),
            "tar_mean": round(sum(item["tar"] for item in by_race.values()) / len(by_race), 4),
        }

    summary = {
        "experiment": args.exp.name,
        "domain": "faces",
        "created_at": now_iso(),
        "dataset": "RFW",
        "protocol": "4 расы × 6 000 пар, 10 разбиений, FAR=1e-3",
        "by_model": by_model,
        "source": str(args.input).replace("\\", "/"),
        "note": (
            "предварительная независимая проверка: прямой прогон eval_rfw.py без run.py, "
            "поэтому run_id не присвоен. RFW размечает только расу, без пола. "
            "Абсолютную величину разрыва с BFW не сравнивать — сравнивается направление."
        ),
    }
    write_json(args.exp / "summary.json", summary)

    lines = [
        "# F04: перенос на RFW",
        "",
        f"Источник: `{summary['source']}`. {summary['protocol']}.",
        "",
        "| Модель | African | Asian | Caucasian | Indian | Разрыв, п.п. |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for model, block in by_model.items():
        cells = [
            f"{block['by_race'][race]['tar']:.4f}"
            for race in ("African", "Asian", "Caucasian", "Indian")
            if race in block["by_race"]
        ]
        lines.append(f"| {block['label']} | " + " | ".join(cells) + f" | {block['tar_gap_pp']:.2f} |")
    lines += [
        "",
        "Предварительно: прямой прогон, `run_id` не присвоен; с BFW сравнивается",
        "только направление разрыва, не абсолютная величина.",
        "",
    ]
    (args.exp / "rfw.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Сводка: {args.exp / 'summary.json'}")
    for model, block in by_model.items():
        print(f"  {model}: разрыв {block['tar_gap_pp']:.2f} п.п.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
