"""Пересчёт TAR/разрыва BFW с порогом на калибровочной части.

Схема: leave-one-fold-out. Порог FAR выбирается на четырёх фолдах, применяется
к пятому; агрегат считается по всем отложенным фолдам. Это устраняет выбор
порога по полной выборке.

    python scripts/measure_faces_calibrated.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from measure_faces import load_pairs, pair_scores  # noqa: E402
from face_service.metrics import threshold_at_far  # noqa: E402

FAR = 1e-3
BOOTSTRAP = 10_000
SEED = 7
MODELS = {
    "M0": ROOT / "work" / "bfw" / "emb_buffalo_s.npz",
    "M1": ROOT / "work" / "bfw" / "emb_buffalo_l.npz",
    "M2": ROOT / "work" / "bfw" / "emb_antelopev2.npz",
}
PAIRS = ROOT / "data" / "raw" / "bfw" / "bfw-datatable.csv"
OUT = ROOT / "experiments" / "faces" / "F01_target_tar_calibrated" / "summary.json"


def calibrated(scores: dict, far: float, bootstrap: int, seed: int) -> dict:
    folds = sorted(set(scores["impostor_fold"].tolist()))
    thresholds = {}
    heldout_far = {}
    per_fold = []
    for held in folds:
        train = scores["impostor_fold"] != held
        threshold = threshold_at_far(scores["impostor"][train], far)
        thresholds[held] = float(threshold)
        test = scores["genuine_fold"] == held
        hits = scores["genuine"][test] >= threshold
        per_fold.append({
            "fold": int(held),
            "threshold": round(float(threshold), 6),
            "tar": round(float(hits.mean()), 4) if hits.size else None,
            "genuine_pairs": int(hits.size),
        })
        imp = scores["impostor_fold"] == held
        heldout_far[str(held)] = round(float((scores["impostor"][imp] >= threshold).mean()), 6)

    thresholds_per_pair = np.array([thresholds[int(fold)] for fold in scores["genuine_fold"]])
    hits = scores["genuine"] >= thresholds_per_pair
    tar = float(hits.mean())

    people = sorted(set(scores["person"].tolist()))
    index = {name: i for i, name in enumerate(people)}
    totals = np.zeros(len(people), dtype=np.int64)
    person_hits = np.zeros(len(people), dtype=np.int64)
    groups = np.empty(len(people), dtype=object)
    for hit, name, group in zip(hits, scores["person"], scores["subgroup"], strict=True):
        i = index[name]
        totals[i] += 1
        person_hits[i] += int(hit)
        groups[i] = group

    def aggregate(hit_counts: np.ndarray, total_counts: np.ndarray, group_labels: np.ndarray) -> tuple[float, float]:
        per_group_hits: dict[str, int] = {}
        per_group_total: dict[str, int] = {}
        for i, group in enumerate(group_labels):
            if total_counts[i] == 0:
                continue
            per_group_hits[group] = per_group_hits.get(group, 0) + int(hit_counts[i])
            per_group_total[group] = per_group_total.get(group, 0) + int(total_counts[i])
        tars = {g: per_group_hits[g] / per_group_total[g] for g in per_group_hits}
        return (
            sum(per_group_hits.values()) / sum(per_group_total.values()),
            (max(tars.values()) - min(tars.values())) * 100.0,
        )

    point_tar, point_gap = aggregate(person_hits, totals, groups)
    rng = np.random.default_rng(seed)
    tar_values, gap_values = [], []
    for _ in range(bootstrap):
        chosen = rng.integers(0, len(people), size=len(people))
        boot_tar, boot_gap = aggregate(person_hits[chosen], totals[chosen], groups[chosen])
        tar_values.append(boot_tar)
        gap_values.append(boot_gap)

    def interval(values: list[float]) -> tuple[float, float]:
        values = sorted(values)
        return round(values[int(0.025 * len(values))], 4), round(values[min(len(values) - 1, int(0.975 * len(values)))], 4)

    tar_low, tar_high = interval(tar_values)
    gap_low, gap_high = interval(gap_values)
    return {
        "TAR@FAR=1e-3": round(point_tar, 4),
        "ci_low": tar_low,
        "ci_high": tar_high,
        "gap_pp": round(point_gap, 2),
        "gap_ci_low": gap_low,
        "gap_ci_high": gap_high,
        "people": len(people),
        "genuine_pairs": int(hits.size),
        "impostor_pairs": int(scores["impostor"].size),
        "per_fold": per_fold,
        "heldout_far": heldout_far,
        "thresholds": {str(k): round(v, 6) for k, v in thresholds.items()},
    }


def main() -> int:
    from measure_faces import load_pairs

    result = {
        "experiment": "F01_target_tar_calibrated",
        "domain": "faces",
        "protocol": "leave-one-fold-out: threshold on 4 folds, test on held-out fold",
        "far": FAR,
        "bootstrap": BOOTSTRAP,
        "seed": SEED,
        "models": {},
    }
    for name, path in MODELS.items():
        data = np.load(path, allow_pickle=True)
        paths = [str(p) for p in data["paths"]]
        emb = data["emb"]
        index = {path: i for i, path in enumerate(paths)}
        rows, skipped = load_pairs(PAIRS, set(paths))
        scores = pair_scores(rows, index, emb)
        result["models"][name] = calibrated(scores, FAR, BOOTSTRAP, SEED)
        result["models"][name]["skipped_pairs"] = skipped
        print(name, result["models"][name]["TAR@FAR=1e-3"], result["models"][name]["ci_low"], result["models"][name]["ci_high"], result["models"][name]["gap_pp"])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("записано:", OUT.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
