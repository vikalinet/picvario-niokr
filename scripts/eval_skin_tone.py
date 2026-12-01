"""Метрики заявки по группам тона кожи (ITA) вместо этничности.

    python scripts/eval_skin_tone.py --models buffalo_s buffalo_l antelopev2 mbf_int8_pc ...

Тон человека — медиана ITA его снимков (compute_ita.py). Группы — по шкале ITA
(Chardon и др., 1991; Del Bino и др., 2006), крайние объединены, чтобы в
каждой было достаточно людей:
  светлый > 41°, промежуточный 28–41°, смуглый 10–28°, тёмный < 10°.
Заявка требует контроля «для людей с тёмным тоном кожи», поэтому отдельно —
разрыв «тёмный против остальных».

Метрики те же, что в eval_bfw.py (верификация с общим порогом, порогом на группу
и FSN; идентификация k=3; открытое множество), плюс таблица «этничность ×
тон»: насколько этничность BFW вообще совпадает с тоном кожи.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import eval_bfw as E
from bfw_common import PAIRS_CSV, WORK_DIR

TONES = ["светлый", "промежуточный", "смуглый", "тёмный"]


def tone_of(ita: float) -> str:
    if ita > 41:
        return "светлый"
    if ita > 28:
        return "промежуточный"
    if ita > 10:
        return "смуглый"
    return "тёмный"


def subject_tones(paths: np.ndarray, ita: np.ndarray) -> dict[str, str]:
    by: dict[str, list[float]] = {}
    for p, v in zip(paths, ita, strict=True):
        if not np.isnan(v):
            by.setdefault("/".join(p.split("/")[:2]), []).append(float(v))
    return {s: tone_of(float(np.median(v))) for s, v in by.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="имена emb_<имя>.npz в work/bfw")
    ap.add_argument("--ita", default=str(WORK_DIR / "ita.npz"))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default=str(WORK_DIR / "results_skin_tone.json"))
    args = ap.parse_args()

    d = np.load(args.ita)
    tones = subject_tones(d["paths"], d["ita"])
    pairs = pd.read_csv(PAIRS_CSV, usecols=["fold", "p1", "p2", "label", "att1", "att2"])
    subj = lambda p: "/".join(p.split("/")[:2])  # noqa: E731
    pairs["eth1"], pairs["eth2"] = pairs["att1"], pairs["att2"]
    pairs["att1"] = pairs["p1"].map(lambda p: tones.get(subj(p), "нет"))
    pairs["att2"] = pairs["p2"].map(lambda p: tones.get(subj(p), "нет"))

    eth_by_subject = {s: s.split("/")[0] for s in tones}
    cross = Counter((eth_by_subject[s], t) for s, t in tones.items())
    table = {e: {t: cross.get((e, t), 0) for t in TONES} for e in sorted(set(eth_by_subject.values()))}
    sizes = Counter(tones.values())
    print("людей по тону:", {t: sizes.get(t, 0) for t in TONES}, flush=True)
    for e, row in table.items():
        print(f"  {e:15s}", row, flush=True)
    groups = [t for t in TONES if sizes.get(t, 0) >= 20]

    results = {"subjects_by_tone": {t: sizes.get(t, 0) for t in TONES}, "ethnicity_x_tone": table,
               "groups_used": groups, "models": {}}
    for name in args.models:
        data = np.load(WORK_DIR / f"emb_{name}.npz")
        paths, emb = data["paths"], data["emb"]
        i1, i2 = E.pair_index(pairs, paths)
        v = E.verification(pairs, E.pair_scores(emb, i1, i2), (i1, i2), emb, groups=groups)

        subject_images: dict[str, list[int]] = {}
        for i, p in enumerate(paths):
            if subj(p) in tones:
                subject_images.setdefault(subj(p), []).append(i)
        subject_images = {s: np.array(v_) for s, v_ in subject_images.items()}
        subject_group = {s: tones[s] for s in subject_images}
        ident = E.identification(emb, subject_images, subject_group, (3,), args.seeds, groups=groups)["k3"]
        osr = E.open_set(emb, subject_images, subject_group, 3, args.seeds, groups=groups)

        dark_vs_rest = None
        if "тёмный" in groups:
            rest = [g for g in groups if g != "тёмный"]
            dark_vs_rest = {
                "tar_global": v["tar_global/тёмный"] - float(np.mean([v[f"tar_global/{g}"] for g in rest])),
                "far_ratio_global": v["far_global/тёмный"] / max(float(np.mean([v[f"far_global/{g}"] for g in rest])), 1e-9),
                "recall@5": ident["recall@5/тёмный"] - float(np.mean([ident[f"recall@5/{g}"] for g in rest])),
            }
        results["models"][name] = {"verification": v, "identification_k3": ident, "open_set": osr,
                                   "dark_vs_rest": dark_vs_rest}
        line = (f"{name:14s} TAR {v['tar'] * 100:5.1f} | разрыв TAR {v['tar_gap_global'] * 100:4.1f} (FSN "
                f"{v['tar_gap_fsn'] * 100:4.1f}) | FAR max/min {v['far_ratio_global']:.1f} (FSN {v['far_ratio_fsn']:.1f}) "
                f"| Recall@5 k3 {ident['recall@5'] * 100:.1f}, разрыв {ident['recall@5_gap'] * 100:.1f}")
        if dark_vs_rest:
            line += (f" | тёмный−остальные: TAR {dark_vs_rest['tar_global'] * 100:+.1f} п.п., "
                     f"FAR ×{dark_vs_rest['far_ratio_global']:.1f}")
        print(line, flush=True)

    Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Сохранено:", args.out, flush=True)


if __name__ == "__main__":
    main()
