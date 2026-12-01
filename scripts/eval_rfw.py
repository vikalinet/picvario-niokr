"""Замер TAR@FAR и разрыва между расами на RFW (Racial Faces in-the-Wild).

Независимая от BFW проверка: другой набор, только 4 расы (без пола и тона
кожи), 10 разбиений по 300+300 пар, как в LFW. Выравнивание — по 5 точкам,
которые уже даёт сам набор, свой детектор не нужен.

Локально (CPU, оннxruntime без пакета insightface) доступны только
MobileFaceNet (buffalo_s) и ResNet50 (buffalo_l) — веса ResNet100
(antelopev2) в локальном кэше нет, для него нужен A10.

Результат: work/rfw/results.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live_demo import REC_PATHS, Embedder, align

ROOT = Path(__file__).resolve().parents[1]
RFW_DIR = ROOT / "data" / "raw" / "rfw" / "test"
if not RFW_DIR.exists():
    RFW_DIR = ROOT / "data" / "rfw" / "test"
WORK_DIR = ROOT / "work" / "rfw"
RACES = ["African", "Asian", "Caucasian", "Indian"]
FAR = 1e-3
PAIRS_PER_FOLD = 600

MODEL_PATHS = {
    "buffalo_s": REC_PATHS["MobileFaceNet (buffalo_s, лёгкая)"],
    "buffalo_l": REC_PATHS["ResNet50 (buffalo_l, тяжёлая)"],
    "antelopev2": REC_PATHS["ResNet100 (antelopev2, офлайн)"],
}
_antelope = MODEL_PATHS["antelopev2"]
if not _antelope.exists():
    _nested = _antelope.parent / "antelopev2" / _antelope.name
    if _nested.exists():
        MODEL_PATHS["antelopev2"] = _nested


def load_landmarks(race: str) -> dict[str, np.ndarray]:
    """имя файла -> 5x2 точек."""
    kps = {}
    for line in (RFW_DIR / "txts" / race / f"{race}_lmk.txt").read_text().splitlines():
        parts = line.split("\t")
        name = Path(parts[0]).name
        kps[name] = np.array(parts[2:12], dtype=np.float32).reshape(5, 2)
    return kps


def load_pairs(race: str) -> pd.DataFrame:
    rows = []
    lines = (RFW_DIR / "txts" / race / f"{race}_pairs.txt").read_text().splitlines()
    for i, line in enumerate(lines):
        parts = line.split("\t")
        fold = i // PAIRS_PER_FOLD
        if len(parts) == 3:
            pid, n1, n2 = parts
            rows.append((f"{pid}_{int(n1):04d}.jpg", f"{pid}_{int(n2):04d}.jpg", 1, fold))
        else:
            pid1, n1, pid2, n2 = parts
            rows.append((f"{pid1}_{int(n1):04d}.jpg", f"{pid2}_{int(n2):04d}.jpg", 0, fold))
    return pd.DataFrame(rows, columns=["f1", "f2", "label", "fold"])


def image_path(race: str, fname: str) -> Path:
    pid = fname.rsplit("_", 1)[0]
    return RFW_DIR / "data" / race / pid / fname


def embed_all(model: Embedder, race: str, files: list[str], kps_map: dict) -> dict[str, np.ndarray | None]:
    emb = {}
    for fname in files:
        kps = kps_map.get(fname)
        img = None if kps is None else cv2.imread(str(image_path(race, fname)))
        emb[fname] = None if img is None else model.embed(align(img, kps))
    return emb


def threshold_at(neg_scores: np.ndarray, far: float) -> float:
    return float(np.quantile(neg_scores, 1 - far, method="higher"))


def verify_race(model: Embedder, race: str) -> dict:
    pairs = load_pairs(race)
    kps_map = load_landmarks(race)
    files = sorted(set(pairs["f1"]) | set(pairs["f2"]))
    emb = embed_all(model, race, files, kps_map)
    missing = sum(v is None for v in emb.values())

    scores = np.full(len(pairs), np.nan)
    for i, (f1, f2) in enumerate(zip(pairs["f1"], pairs["f2"])):
        e1, e2 = emb[f1], emb[f2]
        if e1 is not None and e2 is not None:
            scores[i] = float(np.dot(e1, e2))
    pairs["score"] = scores
    valid = ~pairs["score"].isna()
    label = pairs["label"].to_numpy() == 1
    fold = pairs["fold"].to_numpy()
    score = pairs["score"].to_numpy()

    tars, fars = [], []
    for f in range(10):
        train, test = valid & (fold != f), valid & (fold == f)
        t = threshold_at(score[train & ~label], FAR)
        tars.append(float((score[test & label] >= t).mean()))
        fars.append(float((score[test & ~label] >= t).mean()))
    return {
        "race": race,
        "pairs": int(valid.sum()),
        "missing_faces": missing,
        "tar": float(np.mean(tars)),
        "far": float(np.mean(fars)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--packs", nargs="+", default=list(MODEL_PATHS), choices=list(MODEL_PATHS))
    parser.add_argument("--races", nargs="+", default=RACES, choices=RACES)
    parser.add_argument("--out", default=str(WORK_DIR / "results.json"))
    parser.add_argument(
        "--providers",
        nargs="+",
        default=["CPUExecutionProvider"],
        help="провайдеры onnxruntime; на A10 — CUDAExecutionProvider CPUExecutionProvider",
    )
    args = parser.parse_args()

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    all_results = {}
    for pack in args.packs:
        model = Embedder(MODEL_PATHS[pack], providers=args.providers)
        print(f"=== {pack} ===", flush=True)
        rows = []
        start = time.time()
        for race in args.races:
            r = verify_race(model, race)
            rows.append(r)
            print(
                f"  {race}: TAR={r['tar'] * 100:.1f}% FAR={r['far'] * 100:.3f}% "
                f"({r['pairs']} пар, {r['missing_faces']} фото без точек)",
                flush=True,
            )
        tars = [r["tar"] for r in rows]
        gap = (max(tars) - min(tars)) * 100
        print(f"  разрыв TAR: {gap:.1f} п.п., {time.time() - start:.0f} с", flush=True)
        all_results[pack] = {"by_race": rows, "tar_gap_pp": gap}

    Path(args.out).write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Готово: {args.out}", flush=True)


if __name__ == "__main__":
    main()
