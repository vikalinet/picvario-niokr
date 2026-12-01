"""Retrieval-каскад: лёгкая модель отбирает top-N кандидатов, тяжёлая только
их переранжирует. Идея из пропозала Макарову (equal_litsa) — путь обойти
рост ложных принятий с размером галереи (FAR растёт как N·FAR) без полного
прогона тяжёлой модели по всей галерее.

Переиспользует split_gallery/templates/gallery_sim/rank_of_true из eval_bfw.py
и уже готовые эмбеддинги из work/bfw/emb_<pack>.npz (эксперимент 2026-10-17).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from bfw_common import WORK_DIR
from eval_bfw import SUBGROUPS, gallery_sim, split_gallery, templates


def cascade_identification(
    emb_light: np.ndarray,
    emb_heavy: np.ndarray,
    subject_images: dict,
    subject_group: dict,
    k: int,
    cand_ns: list[int],
    seeds: int,
    groups: list[str] | None = None,
) -> dict:
    """Для каждого N: лёгкая модель берёт top-N кандидатов (по сходству со
    средним эталоном), тяжёлая переранжирует только их. Если истинный человек
    не попал в top-N лёгкой модели — безвозвратный промах."""
    groups_list = groups or SUBGROUPS
    subjects = sorted(subject_images)
    groups_arr = np.array([subject_group[s] for s in subjects])
    out = {}
    for n in cand_ns:
        rows = []
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            g_idx, q_idx, q_subj = split_gallery(subject_images, subjects, k, rng)
            sim_light = gallery_sim(emb_light, g_idx, q_idx, "mean")
            n_eff = min(n, sim_light.shape[1])
            cand = np.argpartition(sim_light, -n_eff, axis=1)[:, -n_eff:]

            templ_heavy = templates(emb_heavy, g_idx)
            sim_cand = np.einsum("qd,qnd->qn", emb_heavy[q_idx], templ_heavy[cand])

            true_in_cand = (cand == q_subj[:, None]).any(axis=1)
            true_score = np.where(cand == q_subj[:, None], sim_cand, -np.inf).max(axis=1)
            rank = (sim_cand > true_score[:, None]).sum(axis=1)
            rank = np.where(true_in_cand, rank, n_eff)

            row = {
                "recall@1": (rank < 1).mean(),
                "recall@5": (rank < 5).mean(),
                "miss_rate_light": (~true_in_cand).mean(),
            }
            for g in groups_list:
                m = groups_arr[q_subj] == g
                row[f"recall@5/{g}"] = (rank[m] < 5).mean()
            rows.append(row)
        mean = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
        vals = [mean[f"recall@5/{g}"] for g in groups_list]
        mean["recall@5_gap"] = max(vals) - min(vals)
        out[f"n{n}"] = mean
    return out


def latency_projection(speed_heavy: dict, gallery_sizes: list[int], cand_ns: list[int]) -> dict:
    """Оценка задержки поиска: лёгкая модель сравнивает запрос со всей
    галереей (дёшево — скалярное произведение, не отдельный проход сети),
    тяжёлая — извлекает эмбеддинг только для top-N кандидатов на лету
    (вместо того, чтобы иметь его заранее для всей галереи).
    Берём мс/лицо тяжёлой модели (батч=1) как стоимость одного извлечения."""
    ms_heavy_per_face = speed_heavy.get("ms_per_face_batch1")
    out = {}
    for size in gallery_sizes:
        out[f"gallery_{size}"] = {
            f"n{n}": {
                "heavy_extractions_full": size,
                "heavy_extractions_cascade": n,
                "share_of_gallery": round(n / size, 5),
                "heavy_ms_saved_per_query": round(ms_heavy_per_face * (size - n), 1) if ms_heavy_per_face else None,
            }
            for n in cand_ns
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--light", default="buffalo_s")
    parser.add_argument("--heavy", nargs="+", default=["buffalo_l", "antelopev2"])
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--cand-ns", type=int, nargs="+", default=[5, 10, 20, 50, 100])
    parser.add_argument("--gallery-sizes", type=int, nargs="+", default=[1000, 10000, 100000])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--out", default=str(WORK_DIR.parent.parent / "experiments" / "2026-10-26_cascade_retrieval" / "results.json"))
    args = parser.parse_args()

    light_path = WORK_DIR / f"emb_{args.light}.npz"
    if not light_path.exists():
        raise SystemExit(f"Нет {light_path} — сначала эксперимент 2026-10-17_backbones_bfw")
    light_data = np.load(light_path)
    paths, emb_light = light_data["paths"], light_data["emb"]

    subject_images: dict[str, list[int]] = {}
    subject_group: dict[str, str] = {}
    for i, p in enumerate(paths):
        group, subj, _ = p.split("/")
        subject_images.setdefault(f"{group}/{subj}", []).append(i)
        subject_group[f"{group}/{subj}"] = group
    subject_images = {s: np.array(v) for s, v in subject_images.items()}

    results = {"light": args.light, "k": args.k, "cand_ns": args.cand_ns, "heavy": {}}
    for heavy in args.heavy:
        heavy_path = WORK_DIR / f"emb_{heavy}.npz"
        if not heavy_path.exists():
            print(f"нет {heavy_path}, пропускаю {heavy}", flush=True)
            continue
        heavy_data = np.load(heavy_path)
        emb_heavy = heavy_data["emb"]
        assert list(heavy_data["paths"]) == list(paths), "эмбеддинги лёгкой и тяжёлой моделей не выровнены по путям"

        cascade = cascade_identification(
            emb_light, emb_heavy, subject_images, subject_group, args.k, args.cand_ns, args.seeds
        )
        speed_heavy_path = WORK_DIR / f"speed_{heavy}.json"
        speed_heavy = json.loads(speed_heavy_path.read_text(encoding="utf-8")) if speed_heavy_path.exists() else {}
        latency = latency_projection(speed_heavy, args.gallery_sizes, args.cand_ns) if speed_heavy else {}

        results["heavy"][heavy] = {"identification": cascade, "latency_projection": latency}
        for n in args.cand_ns:
            row = cascade[f"n{n}"]
            print(
                f"{args.light}->{heavy} N={n}: Recall@5 {row['recall@5']:.4f} "
                f"(промах лёгкой {row['miss_rate_light']:.4f}), разрыв {row['recall@5_gap']*100:.1f} п.п.",
                flush=True,
            )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Сохранено: {out}", flush=True)


if __name__ == "__main__":
    main()
