"""F03: TAR и разрыв при разных способах калибровки порога.

Считает на готовых эмбеддингах BFW, без GPU. Режимы:
- global — один порог на всех при заданном FAR;
- calibrated — порог на каждую подгруппу;
- calibrated_anyneg — порог по «чужим» парам подгруппы, как у авторов BFW;
- fsn — fair score normalization (Terhörst и др.).

    python scripts/research/measure_calibration.py \
        --emb work/bfw/emb_buffalo_l.npz \
        --pairs data/raw/bfw/bfw-datatable.csv --tag m1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts" / "research"))

import eval_bfw  # noqa: E402
from measure_faces import load_pairs  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emb", type=Path, required=True)
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--tag", default="f03")
    parser.add_argument("--limit", type=int, default=0, help="первые N людей (проверка)")
    parser.add_argument("--results-dir", type=Path, default=None)
    args = parser.parse_args()

    data = np.load(args.emb)
    paths = [str(p) for p in data["paths"]]
    emb = np.asarray(data["emb"], dtype=float)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.where(norms == 0, 1.0, norms)
    index = {path: i for i, path in enumerate(paths)}

    if args.limit:
        keep = sorted({p.split("/")[1] for p in paths})[: args.limit]
        keep_set = set(keep)
        paths = [p for p in paths if p.split("/")[1] in keep_set]
        emb = emb[[index[p] for p in paths]]
        index = {path: i for i, path in enumerate(paths)}

    rows, skipped = load_pairs(args.pairs, set(index))
    if not rows:
        raise SystemExit("Нет пар, пересекающихся с эмбеддингами")
    pairs = pd.DataFrame(rows)
    pairs["label"] = pairs["label"].astype(int)
    pairs["fold"] = pairs["fold"].astype(int)
    i1, i2 = eval_bfw.pair_index(pairs, np.array(paths))
    scores = eval_bfw.pair_scores(emb, i1, i2)
    verification = eval_bfw.verification(pairs, scores, (i1, i2), emb)

    def mean_of(prefix: str) -> float:
        values = [verification[f"{prefix}/{group}"] for group in eval_bfw.SUBGROUPS]
        return round(float(np.mean(values)), 4)

    metrics = {
        "experiment_id": "F03",
        "embeddings": args.emb.name,
        "images": len(index),
        "people": len({p.split("/")[1] for p in index}),
        "pairs_used": len(rows),
        "pairs_skipped": skipped,
        "TAR_global": round(float(verification["tar"]), 4),
        "gap_global_pp": round(float(verification["tar_gap_global"]) * 100, 2),
        "TAR_calibrated": mean_of("tar_calibrated"),
        "gap_calibrated_pp": round(float(verification["tar_gap_calibrated"]) * 100, 2),
        "TAR_calibrated_anyneg": mean_of("tar_calibrated_anyneg"),
        "gap_calibrated_anyneg_pp": round(float(verification["tar_gap_calibrated_anyneg"]) * 100, 2),
        "TAR_fsn": round(float(verification["tar_fsn"]), 4),
        "gap_fsn_pp": round(float(verification["tar_gap_fsn"]) * 100, 2),
        "FAR_ratio_global": round(float(verification["far_ratio_global"]), 2),
        "FAR_ratio_calibrated": round(float(verification["far_ratio_calibrated"]), 2),
        "FAR_ratio_fsn": round(float(verification["far_ratio_fsn"]), 2),
        "per_subgroup": {
            group: {
                "global": verification.get(f"tar_global/{group}"),
                "calibrated": verification.get(f"tar_calibrated/{group}"),
                "fsn": verification.get(f"tar_fsn/{group}"),
            }
            for group in eval_bfw.SUBGROUPS
        },
    }
    out_dir = args.results_dir or Path.cwd()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"summary_f03_{args.tag}.json"
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Результат: {path}")
    for mode in ("global", "calibrated", "calibrated_anyneg", "fsn"):
        print(
            f"  {mode}: TAR={metrics[f'TAR_{mode}']:.4f}, "
            f"разрыв={metrics[f'gap_{mode}_pp']:.2f} п.п."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
