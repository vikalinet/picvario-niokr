"""Шаг 3. Метрики заявки на BFW по готовым эмбеддингам.

1. Верификация (пары BFW, 5 фолдов): порог подбирается на 4 фолдах под
   FAR=10⁻³, качество меряется на пятом; среднее по фолдам.
   - общий порог: TAR и FAR по каждой подгруппе, разрыв = max − min;
   - порог на подгруппу (калибровка): TAR по подгруппам и разрыв.
   Оценки трёх моделей авторов BFW (vgg16/resnet50/senet50) уже есть в таблице
   пар — считаются как ориентир.
2. Идентификация с малой галереей: k фото на человека (среднее эмбеддингов),
   остальные — запросы. Recall@1 и Recall@5 по всем 800 людям и по подгруппам.
3. «Случайные 100»: галерея из 100 случайных людей, много выборок — среднее и
   худший Recall@5 и доля выборок со 100%.
4. Открытое множество: 20% людей не в галерее; порог под FPIR=1% (доля
   чужих, принятых за своих), DIR = доля своих, узнанных верно и выше порога.
   Оценка для отказа — косинус, NAC (Park и др., 2023) или коэффициент Лоу
   (как в Pr3vision; порог здесь подбирается под FPIR, а не фиксирован 1,5).
Для п. 2 дополнительно: сходство как максимум по фото галереи вместо
усреднённого эталона (Günther и др., 2017).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bfw_common import MODEL_PACKS, PAIRS_CSV, WORK_DIR

SUBGROUPS = ["asian_females", "asian_males", "black_females", "black_males",
             "indian_females", "indian_males", "white_females", "white_males"]
AUTHOR_MODELS = ["vgg16", "resnet50", "senet50"]
FAR = 1e-3
FSN_CLUSTERS = 100


def threshold_at(neg_scores: np.ndarray, far: float) -> float:
    return float(np.quantile(neg_scores, 1 - far, method="higher"))



def fair_score_normalization(scores, label, train, i1, i2, emb, t_global, k=None, seed=0):
    """Fair Score Normalization (Terhörst и др., 2020) — без меток групп.

    k-means по эмбеддингам обучающих фолдов; для каждого кластера свой порог под
    FAR=10⁻³ по парам, где хотя бы одно лицо из кластера; оценка пары сдвигается
    на половину суммы отклонений порогов кластеров её лиц от общего порога.
    """
    from sklearn.cluster import KMeans

    k = k or FSN_CLUSTERS
    train_imgs = np.unique(np.concatenate([i1[train], i2[train]]))
    km = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(emb[train_imgs])
    cluster = km.predict(emb)
    c1, c2 = cluster[i1], cluster[i2]
    delta = np.zeros(k)
    imp = train & ~label
    for c in range(k):
        m = imp & ((c1 == c) | (c2 == c))
        if m.sum() >= 1000:
            delta[c] = threshold_at(scores[m], FAR) - t_global
    return scores - 0.5 * (delta[c1] + delta[c2])


def verification(pairs: pd.DataFrame, scores: np.ndarray, pair_idx=None, emb=None, groups=None) -> dict:
    """pair_idx=(i1, i2) и emb — если есть эмбеддинги: тогда считается ещё и режим FSN.
    groups — названия групп в столбцах att1/att2 (по умолчанию 8 подгрупп BFW)."""
    groups = groups or SUBGROUPS
    label = pairs["label"].to_numpy() == 1
    att1, att2 = pairs["att1"].to_numpy(), pairs["att2"].to_numpy()
    fold = pairs["fold"].to_numpy()
    same = att1 == att2
    modes = ["global", "calibrated", "calibrated_anyneg"] + (["fsn"] if emb is not None else [])

    per_fold = []
    for f in sorted(np.unique(fold)):
        train, test = fold != f, fold == f
        t_global = threshold_at(scores[train & ~label], FAR)
        row = {
            "tar": float((scores[test & label] >= t_global).mean()),
            "far": float((scores[test & ~label] >= t_global).mean()),
        }
        if emb is not None:
            fsn = fair_score_normalization(scores, label, train, *pair_idx, emb, t_global)
            t_fsn = threshold_at(fsn[train & ~label], FAR)
            row["tar_fsn"] = float((fsn[test & label] >= t_fsn).mean())
            row["far_fsn"] = float((fsn[test & ~label] >= t_fsn).mean())
        for g in groups:
            pos = test & label & (att1 == g)
            neg = test & ~label & same & (att1 == g)
            t_g = threshold_at(scores[train & ~label & same & (att1 == g)], FAR)
            row[f"tar_global/{g}"] = float((scores[pos] >= t_global).mean())
            row[f"far_global/{g}"] = float((scores[neg] >= t_global).mean())
            if emb is not None:
                row[f"tar_fsn/{g}"] = float((fsn[pos] >= t_fsn).mean())
                row[f"far_fsn/{g}"] = float((fsn[neg] >= t_fsn).mean())
            row[f"tar_calibrated/{g}"] = float((scores[pos] >= t_g).mean())
            row[f"far_calibrated/{g}"] = float((scores[neg] >= t_g).mean())
            any_neg = ~label & (att1 == g)
            t_g_any = threshold_at(scores[train & any_neg], FAR)
            row[f"tar_calibrated_anyneg/{g}"] = float((scores[pos] >= t_g_any).mean())
            row[f"far_calibrated_anyneg/{g}"] = float((scores[test & any_neg] >= t_g_any).mean())
        per_fold.append(row)

    mean = {k: float(np.mean([r[k] for r in per_fold])) for k in per_fold[0]}
    for mode in modes:
        tars = [mean[f"tar_{mode}/{g}"] for g in groups]
        fars = [mean[f"far_{mode}/{g}"] for g in groups]
        mean[f"tar_gap_{mode}"] = max(tars) - min(tars)
        mean[f"far_ratio_{mode}"] = max(fars) / max(min(fars), 1e-9)
    return mean


def pair_index(pairs: pd.DataFrame, paths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    index = {p: i for i, p in enumerate(paths)}
    return pairs["p1"].map(index).to_numpy(), pairs["p2"].map(index).to_numpy()


def pair_scores(emb: np.ndarray, i1: np.ndarray, i2: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", emb[i1], emb[i2])



def split_gallery(subject_images: dict, subjects: list, k: int, rng) -> tuple:
    gallery_idx, query_idx, query_subj = [], [], []
    for s_i, s in enumerate(subjects):
        imgs = rng.permutation(subject_images[s])
        gallery_idx.append(imgs[:k])
        query_idx.extend(imgs[k:])
        query_subj.extend([s_i] * (len(imgs) - k))
    return gallery_idx, np.array(query_idx), np.array(query_subj)


def templates(emb: np.ndarray, gallery_idx: list) -> np.ndarray:
    t = np.stack([emb[idx].mean(axis=0) for idx in gallery_idx])
    return t / np.linalg.norm(t, axis=1, keepdims=True)


def gallery_sim(emb: np.ndarray, gallery_idx: list, query_idx: np.ndarray, mode: str) -> np.ndarray:
    """Сходство запросов с людьми галереи: с усреднённым эталоном или максимум по фото."""
    if mode == "mean":
        return emb[query_idx] @ templates(emb, gallery_idx).T
    k = len(gallery_idx[0])
    sim = emb[query_idx] @ emb[np.concatenate(gallery_idx)].T
    return sim.reshape(len(query_idx), len(gallery_idx), k).max(axis=2)


def nac_top1(sim: np.ndarray, k: int = 16) -> np.ndarray:
    """Neighborhood Aware Cosine (Park и др., 2023): доля лучшего эталона в softmax по k ближайшим."""
    k = min(k, sim.shape[1])
    top = np.partition(sim, -k, axis=1)[:, -k:]
    e = np.exp(top)
    return e.max(axis=1) / e.sum(axis=1)


def lowe_ratio(sim: np.ndarray) -> np.ndarray:
    """Коэффициент Лоу, как в Pr3vision: сходство с лучшим / со вторым, косинусы в [0, 1]."""
    top2 = np.sort(np.partition(sim, -2, axis=1)[:, -2:], axis=1)
    return (top2[:, 1] * 0.5 + 0.5) / (top2[:, 0] * 0.5 + 0.5)


def rank_of_true(sim: np.ndarray, true: np.ndarray) -> np.ndarray:
    true_score = sim[np.arange(len(true)), true]
    return (sim > true_score[:, None]).sum(axis=1)


def identification(emb, subject_images, subject_group, ks, seeds, mode="mean", groups=None) -> dict:
    groups_list = groups or SUBGROUPS
    subjects = sorted(subject_images)
    groups = np.array([subject_group[s] for s in subjects])
    out = {}
    for k in ks:
        rows = []
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            g_idx, q_idx, q_subj = split_gallery(subject_images, subjects, k, rng)
            rank = rank_of_true(gallery_sim(emb, g_idx, q_idx, mode), q_subj)
            row = {"recall@1": (rank < 1).mean(), "recall@5": (rank < 5).mean()}
            for g in groups_list:
                m = groups[q_subj] == g
                row[f"recall@1/{g}"] = (rank[m] < 1).mean()
                row[f"recall@5/{g}"] = (rank[m] < 5).mean()
            rows.append(row)
        mean = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
        for r in (1, 5):
            vals = [mean[f"recall@{r}/{g}"] for g in groups_list]
            mean[f"recall@{r}_gap"] = max(vals) - min(vals)
        out[f"k{k}"] = mean
    return out


def random_galleries(emb, subject_images, ks, size, draws) -> dict:
    subjects = sorted(subject_images)
    out = {}
    for k in ks:
        r1, r5 = [], []
        for seed in range(draws):
            rng = np.random.default_rng(1000 + seed)
            chosen = [subjects[i] for i in rng.choice(len(subjects), size, replace=False)]
            g_idx, q_idx, q_subj = split_gallery(subject_images, chosen, k, rng)
            rank = rank_of_true(emb[q_idx] @ templates(emb, g_idx).T, q_subj)
            r1.append((rank < 1).mean())
            r5.append((rank < 5).mean())
        out[f"k{k}"] = {
            "recall@1_mean": float(np.mean(r1)), "recall@1_min": float(np.min(r1)),
            "recall@5_mean": float(np.mean(r5)), "recall@5_min": float(np.min(r5)),
            "share_draws_recall@5_100": float(np.mean(np.array(r5) == 1.0)),
        }
    return out


def open_set(emb, subject_images, subject_group, k, seeds, unknown_share=0.2, fpir=0.01, groups=None) -> dict:
    groups_list = groups or SUBGROUPS
    subjects = sorted(subject_images)
    rows = []
    for seed in range(seeds):
        rng = np.random.default_rng(2000 + seed)
        perm = rng.permutation(len(subjects))
        n_unknown = int(len(subjects) * unknown_share)
        known = [subjects[i] for i in perm[n_unknown:]]
        unknown = [subjects[i] for i in perm[:n_unknown]]
        g_idx, q_idx, q_subj = split_gallery(subject_images, known, k, rng)
        gal = templates(emb, g_idx)
        sim_known = emb[q_idx] @ gal.T
        u_idx = np.concatenate([subject_images[s] for s in unknown])
        u_groups = np.concatenate([[subject_group[s]] * len(subject_images[s]) for s in unknown])
        best_unknown = (emb[u_idx] @ gal.T).max(axis=1)
        top1 = sim_known.argmax(axis=1)
        correct = top1 == q_subj
        k_groups = np.array([subject_group[known[s]] for s in q_subj])
        sim_unknown = emb[u_idx] @ gal.T
        scores = {
            "cos": (sim_known.max(axis=1), best_unknown),
            "nac": (nac_top1(sim_known), nac_top1(sim_unknown)),
            "lowe": (lowe_ratio(sim_known), lowe_ratio(sim_unknown)),
        }
        row = {}
        for name, (s_known, s_unknown) in scores.items():
            t = threshold_at(s_unknown, fpir)
            hit = correct & (s_known >= t)
            row[f"dir_{name}"] = hit.mean()
            row[f"fpir_{name}"] = (s_unknown >= t).mean()
            for g in groups_list:
                row[f"dir_{name}/{g}"] = hit[k_groups == g].mean()
                row[f"fpir_{name}/{g}"] = (s_unknown[u_groups == g] >= t).mean()
        rows.append(row)
    mean = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
    for name in ("cos", "nac", "lowe"):
        dirs = [mean[f"dir_{name}/{g}"] for g in groups_list]
        mean[f"dir_{name}_gap"] = max(dirs) - min(dirs)
    return mean


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packs", nargs="+", default=list(MODEL_PACKS))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--draws", type=int, default=100)
    parser.add_argument("--out", default=str(WORK_DIR / "results.json"))
    args = parser.parse_args()

    pairs = pd.read_csv(
        PAIRS_CSV,
        usecols=["fold", "p1", "p2", "label", "att1", "att2", *AUTHOR_MODELS],
        dtype={"att1": "category", "att2": "category"},
    )
    results = {"verification": {}, "identification": {}, "identification_max": {},
               "random100": {}, "open_set": {}, "speed": {}}

    for name in AUTHOR_MODELS:
        results["verification"][f"bfw_{name}"] = verification(pairs, pairs[name].to_numpy())
        print(f"bfw_{name}: TAR@FAR=1e-3 {results['verification'][f'bfw_{name}']['tar']:.4f}", flush=True)

    for pack in args.packs:
        path = WORK_DIR / f"emb_{pack}.npz"
        if not path.exists():
            print(f"нет {path}, пропускаю", flush=True)
            continue
        data = np.load(path)
        paths, emb = data["paths"], data["emb"]

        subject_images: dict[str, list[int]] = {}
        subject_group: dict[str, str] = {}
        for i, p in enumerate(paths):
            group, subj, _ = p.split("/")
            subject_images.setdefault(f"{group}/{subj}", []).append(i)
            subject_group[f"{group}/{subj}"] = group
        subject_images = {s: np.array(v) for s, v in subject_images.items()}

        i1, i2 = pair_index(pairs, paths)
        results["verification"][pack] = verification(pairs, pair_scores(emb, i1, i2), (i1, i2), emb)
        results["identification"][pack] = identification(emb, subject_images, subject_group, (1, 3, 5), args.seeds)
        results["identification_max"][pack] = identification(
            emb, subject_images, subject_group, (3, 5), args.seeds, mode="max")
        results["random100"][pack] = random_galleries(emb, subject_images, (1, 3, 5), 100, args.draws)
        results["open_set"][pack] = open_set(emb, subject_images, subject_group, 3, args.seeds)
        speed_path = WORK_DIR / f"speed_{pack}.json"
        if speed_path.exists():
            results["speed"][pack] = json.loads(speed_path.read_text(encoding="utf-8"))

        v, i3 = results["verification"][pack], results["identification"][pack]["k3"]
        print(f"{pack}: TAR {v['tar']:.4f}, разрыв {v['tar_gap_global'] * 100:.1f} п.п. "
              f"(с калибровкой {v['tar_gap_calibrated'] * 100:.1f}), Recall@5 k=3 {i3['recall@5']:.4f}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Сохранено: {out}", flush=True)


if __name__ == "__main__":
    main()
