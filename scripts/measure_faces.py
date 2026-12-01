"""Измерения домена «лица» по готовым эмбеддингам.

Замеры отделены от инференса: эмбеддинги считаются один раз (scripts/embed_bfw.py
из проекта лиц), а этот скрипт считает метрики. Поэтому весь домен проверяется
без GPU и без скачивания наборов — на сохранённых .npz.

Что считается:
1. Верификация: пары BFW по фолдам. Порог подбирается на 4 фолдах под
   заданный FAR, качество меряется на пятом. Отдельно — TAR по каждой
   подгруппе при общем пороге и разрыв max−min в п.п.
2. Идентификация: галерея из k снимков на человека, остальные — запросы.
   Recall@1 и Recall@5 по всем людям и по подгруппам.

    python scripts/measure_faces.py --emb work/bfw/emb_buffalo_l.npz \\
        --pairs data/bfw/bfw-datatable.csv --tag buffalo_l --shots 1 3 5

Пути к данным задаются флагами или переменными окружения `BFW_EMB` и
`BFW_PAIRS`: эмбеддинги и таблица пар лежат вне репозитория, потому что
лицензии наборов некоммерческие. Параметры прогона (снимки в галерее, лимит
людей, сид) читаются из `experiment.json`, если передан `--experiment`.

Пишет summary_<tag>.json в --results-dir (или в $FACE_RESULTS_DIR, или в
текущую папку). Числа без run_id в отчёт не попадают: скрипт вызывается через
scripts/research/run.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from face_service.metrics import (  # noqa: E402
    recall_at_k,
    subgroup_gap,
    tar_at_far,
    tar_by_subgroup,
    threshold_at_far,
)


def _env_path(name: str) -> Path | None:
    """Путь из переменной окружения; пустое значение — как отсутствие."""
    value = os.environ.get(name, "").strip()
    return Path(value) if value else None


def far_label(far: float) -> str:
    """Имя метрики по FAR: 0.001 → '1e-3'.

    Ключ должен совпадать с `metrics.FAR_PRIMARY` в константах домена и с тем,
    что читает агрегатор: `TAR@FAR=1e-3`. Печать через `:g` дала бы
    `0.001`, и метрика молча выпала бы из сводки.
    """
    text = f"{far:.0e}"
    mantissa, exponent = text.split("e")
    return f"{mantissa}e{int(exponent)}"


def load_pairs(path: Path, available: set[str]) -> list[dict]:
    """Пары из таблицы BFW; строки с отсутствующими файлами отбрасываются с учётом."""
    rows = []
    skipped = 0
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["p1"] not in available or row["p2"] not in available:
                skipped += 1
                continue
            rows.append(row)
    return rows, skipped


def pair_scores(rows: list[dict], index: dict[str, int], emb: np.ndarray) -> dict:
    """Косинусы пар с разметкой: подлинные, импосторские, подгруппа и фолд.

    Фолд хранится отдельно для подлинных и импосторских пар: маски фолда
    применяются к своему массиву, иначе индексация расходится.
    """
    genuine, genuine_fold, genuine_group, genuine_person = [], [], [], []
    impostor, impostor_fold = [], []
    for row in rows:
        score = float(emb[index[row["p1"]]] @ emb[index[row["p2"]]])
        if int(row["label"]) == 1:
            genuine.append(score)
            genuine_fold.append(int(row["fold"]))
            genuine_group.append(row["att1"])
            genuine_person.append(row["p1"].split("/")[1])
        else:
            impostor.append(score)
            impostor_fold.append(int(row["fold"]))
    return {
        "genuine": np.array(genuine),
        "genuine_fold": np.array(genuine_fold),
        "subgroup": np.array(genuine_group),
        "person": np.array(genuine_person),
        "impostor": np.array(impostor),
        "impostor_fold": np.array(impostor_fold),
    }


def bootstrap_by_person(
    genuine: np.ndarray,
    person: np.ndarray,
    subgroup: np.ndarray,
    threshold: float,
    samples: int,
    seed: int,
) -> dict:
    """Кластерный bootstrap TAR и разрыва: кластер — человек.

    Порог фиксируется по полной выборке (общий для подгрупп, как в протоколе),
    а ресэмплируются люди. Так интервал отражает неопределённость состава
    людей, но не порога; это записывается в примечании, чтобы не выдавать
    интервал за полный.

    Считаются не пары, а суммы попаданий по человеку: при 923 тыс. пар и
    10 тыс. ресэмплов перебор пар был бы квадратичным по времени.
    """
    people = sorted(set(person.tolist()))
    index = {name: i for i, name in enumerate(people)}
    hits = np.zeros(len(people), dtype=np.int64)
    totals = np.zeros(len(people), dtype=np.int64)
    groups = np.empty(len(people), dtype=object)
    for score, name, group in zip(genuine, person, subgroup, strict=True):
        i = index[name]
        totals[i] += 1
        hits[i] += int(score >= threshold)
        groups[i] = group

    rng = np.random.default_rng(seed)
    tar_values, gap_values = [], []
    for _ in range(samples):
        chosen = rng.integers(0, len(people), size=len(people))
        per_group_hits: dict[str, int] = {}
        per_group_total: dict[str, int] = {}
        for i in chosen:
            group = groups[i]
            per_group_hits[group] = per_group_hits.get(group, 0) + int(hits[i])
            per_group_total[group] = per_group_total.get(group, 0) + int(totals[i])
        tars = {group: per_group_hits[group] / per_group_total[group] for group in per_group_hits}
        tar_values.append(sum(per_group_hits.values()) / sum(per_group_total.values()))
        gap_values.append((max(tars.values()) - min(tars.values())) * 100.0)

    def interval(values: list[float]) -> dict:
        values = sorted(values)
        return {
            "mean": round(sum(values) / len(values), 4),
            "ci_low": round(values[int(0.025 * len(values))], 4),
            "ci_high": round(values[min(len(values) - 1, int(0.975 * len(values)))], 4),
        }

    return {
        "cluster": "человек",
        "samples": samples,
        "people": len(people),
        "threshold": threshold,
        "note": "порог зафиксирован по полной выборке; интервал — по составу людей",
        "TAR": interval(tar_values),
        "subgroup_gap_pp": interval(gap_values),
    }


def verification(
    rows: list[dict],
    index: dict[str, int],
    emb: np.ndarray,
    far: float,
    folds: int,
    bootstrap_samples: int = 0,
    seed: int = 7,
) -> dict:
    """Верификация по фолдам: порог на всех, кроме одного; качество — на нём."""
    scores = pair_scores(rows, index, emb)
    genuine = scores["genuine"]
    impostor = scores["impostor"]
    per_fold = []
    for held in sorted(set(scores["impostor_fold"].tolist())):
        train = scores["impostor_fold"] != held
        if not train.any():
            continue
        threshold = threshold_at_far(impostor[train], far)
        test = scores["genuine_fold"] == held
        tar = float((genuine[test] >= threshold).mean()) if test.any() else None
        per_fold.append({"fold": int(held), "tar": round(tar, 4) if tar is not None else None})

    threshold = threshold_at_far(impostor, far)
    tar = float((genuine >= threshold).mean())
    per_group = tar_by_subgroup(genuine, impostor, scores["subgroup"], far)
    out = {
        "TAR@FAR": round(tar, 4),
        "FAR": far,
        "threshold": round(threshold, 6),
        "genuine_pairs": int(genuine.size),
        "impostor_pairs": int(impostor.size),
        "per_fold": per_fold,
        "per_subgroup": per_group,
        "subgroup_gap_pp": subgroup_gap(per_group),
        "folds_used": folds,
    }
    if bootstrap_samples:
        out["bootstrap"] = bootstrap_by_person(
            genuine, scores["person"], scores["subgroup"], threshold, bootstrap_samples, seed
        )
    return out


def identification(
    rows: list[dict],
    index: dict[str, int],
    emb: np.ndarray,
    people: dict[str, str],
    shots: list[int],
    seed: int,
) -> dict:
    """Идентификация: k снимков человека в галерее, остальные — запросы."""
    rng = np.random.default_rng(seed)
    by_person: dict[str, list[str]] = {}
    for path in index:
        parts = path.split("/")
        if len(parts) < 2:
            continue
        by_person.setdefault(parts[1], []).append(path)

    out: dict[str, dict] = {}
    for k in shots:
        gallery_paths: list[str] = []
        query_paths: list[str] = []
        for person, files in sorted(by_person.items()):
            files = sorted(files)
            if len(files) < k + 1:
                continue
            chosen = rng.choice(len(files), size=k, replace=False)
            chosen_set = {files[i] for i in chosen}
            gallery_paths.extend(sorted(chosen_set))
            query_paths.extend([f for f in files if f not in chosen_set])
        if not gallery_paths or not query_paths:
            out[f"k={k}"] = {"note": "недостаточно людей с k+1 снимками"}
            continue
        gallery = emb[[index[p] for p in gallery_paths]]
        query = emb[[index[p] for p in query_paths]]
        gallery_ids = np.array([p.split("/")[1] for p in gallery_paths])
        query_ids = np.array([p.split("/")[1] for p in query_paths])
        out[f"k={k}"] = {
            "Recall@1": recall_at_k(query, gallery, query_ids, gallery_ids, 1),
            "Recall@5": recall_at_k(query, gallery, query_ids, gallery_ids, 5),
            "gallery": int(gallery.shape[0]),
            "queries": int(query.shape[0]),
            "people": int(len(set(gallery_ids.tolist()))),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        type=Path,
        default=None,
        help="папка эксперимента: параметры берутся из experiment.json",
    )
    parser.add_argument("--emb", type=Path, default=None, help="npz с полями paths и emb")
    parser.add_argument("--pairs", type=Path, default=None, help="bfw-datatable.csv")
    parser.add_argument("--tag", default=None, help="суффикс файлов результата")
    parser.add_argument("--far", type=float, default=1e-3)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--shots", type=int, nargs="+", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="только первые N людей (проверка)")
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=10000,
        help="ресэмплов кластерного bootstrap по людям; 0 — не строить",
    )
    parser.add_argument("--results-dir", type=Path, default=None)
    args = parser.parse_args()

    spec: dict = {}
    if args.experiment is not None:
        spec_path = args.experiment / "experiment.json"
        if not spec_path.exists():
            print(f"Нет {spec_path}", file=sys.stderr)
            return 2
        spec = json.loads(spec_path.read_text(encoding="utf-8"))

    emb_path = args.emb or _env_path("BFW_EMB")
    pairs_path = args.pairs or _env_path("BFW_PAIRS")
    if emb_path is None or pairs_path is None:
        print(
            "Не указаны данные: передайте --emb и --pairs или задайте BFW_EMB и BFW_PAIRS.\n"
            "Наборы BFW лежат вне репозитория — лицензия некоммерческая.",
            file=sys.stderr,
        )
        return 2
    if not emb_path.exists():
        print(f"Нет файла эмбеддингов: {emb_path}", file=sys.stderr)
        return 2
    if not pairs_path.exists():
        print(f"Нет таблицы пар: {pairs_path}", file=sys.stderr)
        return 2

    shots = args.shots or spec.get("shots") or [1, 3, 5]
    seed = args.seed if args.seed is not None else (spec.get("seeds") or [7])[0]
    limit = args.limit if args.limit is not None else spec.get("people_limit", 0) or 0
    tag = args.tag or spec.get("id", "run").lower()

    data = np.load(emb_path, allow_pickle=True)
    paths = [str(p) for p in data["paths"]]
    emb = np.asarray(data["emb"], dtype=float)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.where(norms == 0, 1.0, norms)
    index = {path: i for i, path in enumerate(paths)}

    if limit:
        keep = sorted({p.split("/")[1] for p in paths})[:limit]
        keep_set = set(keep)
        paths = [p for p in paths if p.split("/")[1] in keep_set]
        emb = emb[[index[p] for p in paths]]
        index = {path: i for i, path in enumerate(paths)}

    rows, skipped = load_pairs(pairs_path, set(index))
    if not rows:
        print("Нет пар, пересекающихся с эмбеддингами", file=sys.stderr)
        return 2

    metrics = {
        "experiment_id": spec.get("id"),
        "embeddings": emb_path.name,
        "images": len(index),
        "people": len({p.split("/")[1] for p in index}),
        "subgroups_present": sorted({p.split("/")[0] for p in index}),
        "pairs_used": len(rows),
        "pairs_skipped": skipped,
        "verification": verification(
            rows, index, emb, args.far, args.folds, args.bootstrap, seed
        ),
        "identification": identification(rows, index, emb, {}, shots, seed),
    }
    tar_key = f"TAR@FAR={far_label(args.far)}"
    metrics[tar_key] = metrics["verification"]["TAR@FAR"]
    metrics["subgroup_gap_pp"] = metrics["verification"]["subgroup_gap_pp"]
    interval = metrics["verification"].get("bootstrap")
    if interval:
        metrics[f"{tar_key}_ci_low"] = interval["TAR"]["ci_low"]
        metrics[f"{tar_key}_ci_high"] = interval["TAR"]["ci_high"]
        metrics["subgroup_gap_pp_ci_low"] = interval["subgroup_gap_pp"]["ci_low"]
        metrics["subgroup_gap_pp_ci_high"] = interval["subgroup_gap_pp"]["ci_high"]
    for k, block in metrics["identification"].items():
        for name in ("Recall@1", "Recall@5"):
            if name in block:
                metrics[f"{name} ({k})"] = block[name]

    out_dir = args.results_dir or _env_path("FACE_RESULTS_DIR") or Path.cwd()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"summary_{tag}.json"
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Результат: {path}")
    print(
        f"  изображений: {metrics['images']}, людей: {metrics['people']}, "
        f"подгрупп: {len(metrics['subgroups_present'])}"
    )
    print(
        f"  TAR@FAR={far_label(args.far)} = {metrics[tar_key]:.4f}, "
        f"разрыв = {metrics['subgroup_gap_pp']} п.п."
    )
    if len(metrics["subgroups_present"]) < 2:
        print(
            "  ВНИМАНИЕ: в подвыборке одна подгруппа — разрыв по подгруппам не считается, "
            "число не переносится на набор целиком."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
