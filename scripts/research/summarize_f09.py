"""Сводка F09: приватность — контроль, блюр фона, блюр лица."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import now_iso, read_json, write_json  # noqa: E402

MODES = ("none", "background", "face")
LABELS = {"none": "контроль", "background": "блюр фона", "face": "блюр лица"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", type=Path, required=True)
    args = parser.parse_args()

    by_mode: dict[str, dict] = {}
    for mode in MODES:
        path = args.exp / "results" / f"summary_privacy_{mode}.json"
        if not path.exists():
            continue
        data = read_json(path)
        by_mode[mode] = {
            "label": LABELS[mode],
            "run_id": path.stem.removeprefix("summary_"),
            "TAR": data.get("TAR@FAR=1e-3"),
            "gap_pp": data.get("subgroup_gap_pp"),
            "TAR_ci": [data.get("TAR@FAR=1e-3_ci_low"), data.get("TAR@FAR=1e-3_ci_high")],
            "gap_ci": [data.get("subgroup_gap_pp_ci_low"), data.get("subgroup_gap_pp_ci_high")],
        }
    summary = {
        "experiment": args.exp.name,
        "domain": "faces",
        "created_at": now_iso(),
        "primary_metric": "TAR@FAR=1e-3",
        "by_mode": by_mode,
        "note": "Блюр фона не должен менять выровненный кроп; блюр лица делает верификацию нерешаемой.",
    }
    write_json(args.exp / "summary.json", summary)

    lines = ["# F09: приватность", "", "| Режим | TAR | Разрыв, п.п. |", "|---|---:|---:|"]
    for mode, row in by_mode.items():
        lines.append(f"| {row['label']} | {row['TAR']:.4f} | {row['gap_pp']:.2f} |")
    lines.append("")
    (args.exp / "f09.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Сводка: {args.exp / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
