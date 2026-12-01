"""TAR и FMR по восьми подгруппам BFW на сохранённых эмбеддингах.

Зачем: разрыв max−min по TAR показывает величину, но не показывает, кто именно
его создаёт и как при этом меняется доля ложных совпадений. NIST FRTE отмечает,
что межгрупповые расхождения сильнее видны в FMR, чем в FNMR, поэтому одной
таблицы TAR недостаточно.

Схема та же, что в F01_target_tar_calibrated: leave-one-fold-out. Порог
FAR = 10⁻³ выбирается по импостерным парам четырёх фолдов и применяется к
отложенному пятому; TAR и FMR считаются по отложенным парам. Это убирает
выбор порога по тестовой части.

Дополнительно считается FMR при фиксированном FNMR: порог подбирается отдельно
для каждой подгруппы так, чтобы FNMR был равен заданному, и сравнивается FMR.
Так видно, какая группа при одинаковой полноте чаще пропускает «чужих».

Интервалы:
- TAR — кластерный bootstrap по людям (кластер — человек);
- FMR — bootstrap по парам (пара — единица сравнения; пары внутри подгруппы
  не независимы, поэтому интервал ориентировочный, это указано в summary).

Запуск:

    python scripts/measure_faces_subgroups.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from measure_faces import load_pairs  # noqa: E402
from face_service.metrics import threshold_at_far  # noqa: E402

FAR = 1e-3
BOOTSTRAP = 10_000
SEED = 7
BLOCK = 50_000
FNMR_TARGETS = (0.05, 0.1, 0.2)
MODELS = {
    "M0": ROOT / "work" / "bfw" / "emb_buffalo_s.npz",
    "M1": ROOT / "work" / "bfw" / "emb_buffalo_l.npz",
    "M2": ROOT / "work" / "bfw" / "emb_antelopev2.npz",
}
PAIRS = ROOT / "data" / "raw" / "bfw" / "bfw-datatable.csv"
OUT = ROOT / "experiments" / "faces" / "F14_subgroup_fmr" / "summary.json"


def scores_for(rows: list[dict], index: dict[str, int], emb: np.ndarray) -> dict:
    """Косинусы всех пар и разметка: метка, фолд, подгруппы сторон, человек.

    Подлинные пары BFW всегда внутри одной подгруппы, импостерные — нет:
    большинство ложных пар соединяет разные подгруппы. Поэтому FMR считается
    в двух понятиях (см. `analyse_model`), а не по одной метке пары.
    """
    count = len(rows)
    i1 = np.fromiter((index[row["p1"]] for row in rows), dtype=np.int64, count=count)
    i2 = np.fromiter((index[row["p2"]] for row in rows), dtype=np.int64, count=count)
    scores = np.empty(count, dtype=np.float64)
    for start in range(0, count, BLOCK):
        stop = min(start + BLOCK, count)
        scores[start:stop] = np.einsum(
            "ij,ij->i", emb[i1[start:stop]], emb[i2[start:stop]], optimize=True
        )

    label = np.fromiter((int(row["label"]) for row in rows), dtype=np.int8, count=count)
    fold = np.fromiter((int(row["fold"]) for row in rows), dtype=np.int16, count=count)
    group1 = np.array([row["att1"] for row in rows], dtype=object)
    group2 = np.array([row["att2"] for row in rows], dtype=object)
    person = np.array([row["p1"].split("/")[1] for row in rows], dtype=object)

    return {
        "scores": scores,
        "label": label,
        "fold": fold,
        "group1": group1,
        "group2": group2,
        "person": person,
    }


def calibrated_scores(data: dict, far: float) -> tuple[np.ndarray, dict[int, float]]:
    """Порог на четырёх фолдах, применение к пятому. Возвращает маски и пороги."""
    impostor = data["label"] == 0
    folds = sorted(int(f) for f in set(data["fold"].tolist()))
    thresholds: dict[int, float] = {}
    for held in folds:
        train = impostor & (data["fold"] != held)
        thresholds[held] = threshold_at_far(data["scores"][train], far)
    pair_threshold = np.array([thresholds[int(f)] for f in data["fold"]])
    return data["scores"] >= pair_threshold, thresholds


def cluster_bootstrap_tar(
    hits: np.ndarray, people: np.ndarray, samples: int, seed: int
) -> np.ndarray:
    """Bootstrap-распределение TAR: ресэмплируются люди, а не пары."""
    names = sorted(set(people.tolist()))
    index = {name: i for i, name in enumerate(names)}
    person_hits = np.zeros(len(names), dtype=np.int64)
    person_total = np.zeros(len(names), dtype=np.int64)
    for hit, name in zip(hits, people, strict=True):
        i = index[name]
        person_hits[i] += int(hit)
        person_total[i] += 1
    rng = np.random.default_rng(seed)
    values = np.empty(samples)
    for i in range(samples):
        chosen = rng.integers(0, len(names), size=len(names))
        values[i] = person_hits[chosen].sum() / person_total[chosen].sum()
    return values


def pair_bootstrap_rate(values: np.ndarray, samples: int, seed: int) -> np.ndarray:
    """Bootstrap-распределение доли по парам: пара — единица ресэмплирования."""
    rng = np.random.default_rng(seed)
    out = np.empty(samples)
    for i in range(samples):
        chosen = rng.integers(0, values.size, size=values.size)
        out[i] = values[chosen].mean()
    return out


def interval(values: np.ndarray) -> tuple[float, float]:
    """95 % интервал по bootstrap-распределению."""
    low, high = np.quantile(values, [0.025, 0.975])
    return round(float(low), 4), round(float(high), 4)


def holm(pvalues: list[float]) -> list[float]:
    """Поправка Холма—Бонферрони для набора p-значений."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted = [0.0] * len(pvalues)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def compare_to_reference(
    distributions: dict[str, np.ndarray],
    reference: str,
) -> dict:
    """Bootstrap-тест отличия доли подгруппы от референсной, затем поправка Холма.

    Нулевая гипотеза — равенство долей. Берутся независимые bootstrap-
    распределения каждой группы; p — удвоенная доля разниц, зашедших за ноль
    в меньшую сторону. При 10 000 ресэмплов значения ниже 1e-4 упираются в
    разрешение и печатаются как p < 0,0001.
    """
    names = [name for name in sorted(distributions) if name != reference]
    raw: list[float] = []
    for name in names:
        diff = distributions[reference] - distributions[name]
        left = float((diff <= 0).mean())
        right = float((diff >= 0).mean())
        raw.append(min(1.0, 2.0 * min(left, right)))
    adjusted = holm(raw)
    return {
        name: {
            "p_raw": round(raw[i], 6),
            "p_holm": round(adjusted[i], 6),
            "significant": adjusted[i] < 0.05,
        }
        for i, name in enumerate(names)
    }


def analyse_model(name: str, data: dict, far: float, samples: int, seed: int) -> dict:
    hit, thresholds = calibrated_scores(data, far)
    genuine = data["label"] == 1
    impostor = ~genuine
    groups = sorted(set(data["group1"].tolist()) | set(data["group2"].tolist()))

    by_subgroup: dict[str, dict] = {}
    tar_dist: dict[str, np.ndarray] = {}
    fmr_dist: dict[str, np.ndarray] = {}
    for group_index, group in enumerate(groups):
        gmask = genuine & (data["group1"] == group)
        imask = impostor & (data["group1"] == group) & (data["group2"] == group)
        emask = impostor & ((data["group1"] == group) | (data["group2"] == group))
        if not gmask.any() or not imask.any():
            raise ValueError(f"{name}/{group}: нет подлинных или импостерных пар внутри подгруппы")

        tar = float(hit[gmask].mean())
        fmr = float(hit[imask].mean())
        group_seed = seed + group_index
        tar_dist[group] = cluster_bootstrap_tar(
            hit[gmask], data["person"][gmask], samples, group_seed
        )
        fmr_dist[group] = pair_bootstrap_rate(hit[imask].astype(float), samples, group_seed)
        tar_ci = interval(tar_dist[group])
        fmr_ci = interval(fmr_dist[group])

        by_subgroup[group] = {
            "tar": round(tar, 4),
            "tar_ci_low": tar_ci[0],
            "tar_ci_high": tar_ci[1],
            "fnmr": round(1.0 - tar, 4),
            "fmr": round(fmr, 4),
            "fmr_ci_low": fmr_ci[0],
            "fmr_ci_high": fmr_ci[1],
            "fmr_all_pairs": round(float(hit[emask].mean()), 4),
            "genuine_pairs": int(gmask.sum()),
            "impostor_pairs": int(imask.sum()),
            "impostor_pairs_all": int(emask.sum()),
            "people": int(len(set(data["person"][gmask].tolist()))),
        }

    tars = {group: by_subgroup[group]["tar"] for group in groups}
    fmrs = {group: by_subgroup[group]["fmr"] for group in groups}
    best_tar = max(groups, key=lambda g: tars[g])
    worst_tar = min(groups, key=lambda g: tars[g])
    best_fmr = min(groups, key=lambda g: fmrs[g])
    worst_fmr = max(groups, key=lambda g: fmrs[g])
    fmr_ratio = fmrs[worst_fmr] / fmrs[best_fmr] if fmrs[best_fmr] else None

    fmr_at_fnmr: dict[str, dict[str, float]] = {}
    for target in FNMR_TARGETS:
        block: dict[str, float] = {}
        for group in groups:
            gmask = (data["label"] == 1) & (data["group1"] == group)
            imask = (
                (data["label"] == 0)
                & (data["group1"] == group)
                & (data["group2"] == group)
            )
            threshold = float(np.quantile(data["scores"][gmask], target, method="higher"))
            block[group] = round(float((data["scores"][imask] >= threshold).mean()), 4)
        fmr_at_fnmr[f"{target:.0e}"] = block

    return {
        "overall": {
            "tar": round(float(hit[genuine].mean()), 4),
            "fmr": round(float(hit[impostor].mean()), 4),
            "genuine_pairs": int(genuine.sum()),
            "impostor_pairs": int(impostor.sum()),
            "thresholds": {str(k): round(v, 6) for k, v in thresholds.items()},
        },
        "by_subgroup": by_subgroup,
        "gap_pp": round((max(tars.values()) - min(tars.values())) * 100.0, 2),
        "fmr_gap_pp": round((max(fmrs.values()) - min(fmrs.values())) * 100.0, 2),
        "fmr_ratio_worst_best": round(fmr_ratio, 1) if fmr_ratio else None,
        "worst_tar": worst_tar,
        "worst_fmr": worst_fmr,
        "best_tar": best_tar,
        "best_fmr": best_fmr,
        "fmr_at_fnmr": fmr_at_fnmr,
        "tests": {
            "tar_reference": best_tar,
            "fmr_reference": best_fmr,
            "tar_vs_best": compare_to_reference(tar_dist, best_tar),
            "fmr_vs_best": compare_to_reference(fmr_dist, best_fmr),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--far", type=float, default=FAR)
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--pairs", type=Path, default=PAIRS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    result = {
        "experiment": "F14_subgroup_fmr",
        "domain": "faces",
        "created_at": None,
        "protocol": (
            "leave-one-fold-out: порог FAR на четырёх фолдах, TAR и FMR — на "
            "отложенном пятом; FMR при фиксированном FNMR — порог подгруппы по её "
            "подлинным парам"
        ),
        "far": args.far,
        "fnmr_targets": list(FNMR_TARGETS),
        "bootstrap": args.bootstrap,
        "seed": args.seed,
        "fmr_definition": (
            "FMR — доля ложных совпадений среди импостерных пар, у которых обе стороны "
            "из одной подгруппы; fmr_all_pairs — среди всех пар, где участвует группа"
        ),
        "interval_note": (
            "TAR — кластерный bootstrap по людям; FMR — bootstrap по парам, пары "
            "внутри подгруппы не независимы, поэтому интервал FMR ориентировочный"
        ),
        "by_model": {},
    }

    for name in args.models:
        path = MODELS[name]
        if not path.exists():
            print(f"нет файла эмбеддингов: {path}", file=sys.stderr)
            return 2
        raw = np.load(path, allow_pickle=True)
        paths = [str(p) for p in raw["paths"]]
        emb = np.asarray(raw["emb"], dtype=np.float64)
        norm = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / np.where(norm == 0, 1.0, norm)
        index = {p: i for i, p in enumerate(paths)}

        rows, skipped = load_pairs(args.pairs, set(paths))
        data = scores_for(rows, index, emb)
        block = analyse_model(name, data, args.far, args.bootstrap, args.seed)
        block["pairs_skipped"] = skipped
        result["by_model"][name] = block

        print(f"\n=== {name} ===")
        print(f"{'подгруппа':<16} {'TAR':>6} {'95% CI':>16} {'FMR':>7} {'95% CI':>16} {'FNMR':>6}")
        for group, values in block["by_subgroup"].items():
            print(
                f"{group:<16} {values['tar']:>6.4f} "
                f"[{values['tar_ci_low']:.4f}; {values['tar_ci_high']:.4f}] "
                f"{values['fmr']:>7.4f} "
                f"[{values['fmr_ci_low']:.4f}; {values['fmr_ci_high']:.4f}] "
                f"{values['fnmr']:>6.4f}"
            )
        print(
            f"разрыв TAR {block['gap_pp']:.2f} п.п.; разрыв FMR {block['fmr_gap_pp']:.2f} п.п.; "
            f"худший TAR — {block['worst_tar']}, худший FMR — {block['worst_fmr']}"
        )

    from datetime import datetime, timezone

    result["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nзаписано: {args.out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
