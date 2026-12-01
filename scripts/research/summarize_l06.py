"""Сводка L06: перенос на FlickrLogos-47 и LogoDet-3K."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import now_iso, read_json, write_json  # noqa: E402

PATTERN = re.compile(r"summary_(\w+?)_(ens|base)_k(\d+)\.json$")


def metric(data: dict, key: str):
    block = data.get("metrics_rule") or data.get("metrics") or {}
    return block.get(key)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", type=Path, required=True)
    args = parser.parse_args()

    by_dataset: dict[str, dict] = {}
    for path in sorted((args.exp / "results").glob("summary_*_k*.json")):
        match = PATTERN.search(path.name)
        if not match:
            continue
        dataset, kind, k = match.group(1), match.group(2), match.group(3)
        data = read_json(path)
        by_dataset.setdefault(dataset, {}).setdefault("by_run", {})[path.stem.removeprefix("summary_")] = {
            "kind": kind,
            "k": int(k),
            "mAP@0.5": metric(data, "mAP@0.5 (VOC)"),
            "precision": metric(data, "precision"),
            "recall": metric(data, "recall"),
            "fpr_photo": (data.get("fpr") or {}).get("доля фото без логотипов с находкой"),
            "new_mAP": ((data.get("brands") or {}).get("новые") or {}).get("metrics", {}).get("mAP@0.5 (VOC)"),
            "known_mAP": ((data.get("brands") or {}).get("знакомые") or {}).get("metrics", {}).get("mAP@0.5 (VOC)"),
            "seconds_per_image": data.get("seconds_per_image"),
        }

    summary = {
        "experiment": args.exp.name,
        "domain": "logos",
        "created_at": now_iso(),
        "by_dataset": by_dataset,
        "note": "FlickrLogos-47 — знакомые бренды на новых кадрах; LogoDet-3K — незнакомые бренды. Числа не смешивать.",
    }
    write_json(args.exp / "summary.json", summary)

    lines = ["# L06: внешние наборы", ""]
    for dataset, block in by_dataset.items():
        lines += [
            f"## {dataset}",
            "",
            "| Прогон | k | mAP | P | R | FPR фото | mAP новых | mAP знакомых |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for tag, row in sorted(block["by_run"].items()):
            lines.append(
                f"| {tag} | {row['k']} | {row['mAP@0.5']} | {row['precision']} | "
                f"{row['recall']} | {row['fpr_photo']} | {row['new_mAP']} | {row['known_mAP']} |"
            )
        lines.append("")
    (args.exp / "l06.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Сводка: {args.exp / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
