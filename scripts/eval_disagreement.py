"""Где лёгкая и тяжёлая модели расходятся — и кого это касается (идея CIE, Hooker и др., 2020).

    python scripts/eval_disagreement.py --light buffalo_s --heavy antelopev2 [--ita work/bfw/ita.npz]

Hooker и др. называют «примерами, выявленными сжатием» (CIE) те, где решения
сжатой и полной моделей расходятся, и показывают, что в них перепредставлены
малочисленные группы — без всякой разметки групп. Здесь то же для пар BFW:
у каждой модели свой порог под FAR=10⁻³ (по всем отрицательным парам), и
берутся пары, где решения расходятся:
- пропуски лёгкой: своя пара, тяжёлая приняла, лёгкая отвергла;
- ложные лёгкой: чужая пара, лёгкая приняла, тяжёлая отвергла.
Для каждой группы — доля среди расхождений против доли среди всех пар того же
типа (отношение > 1 — группа перепредставлена). Группы — этничность × пол и,
если передан --ita, тон кожи.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

import eval_bfw as E
from bfw_common import PAIRS_CSV, WORK_DIR
from eval_skin_tone import TONES, subject_tones


def over_representation(groups: np.ndarray, mask: np.ndarray, base: np.ndarray) -> dict[str, dict]:
    out = {}
    n_mask, n_base = mask.sum(), base.sum()
    for g in sorted(set(groups[base])):
        share_dis = float(((groups == g) & mask).sum() / max(n_mask, 1))
        share_all = float(((groups == g) & base).sum() / max(n_base, 1))
        out[g] = {"share_disagree": share_dis, "share_all": share_all,
                  "ratio": share_dis / share_all if share_all else float("nan")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--light", required=True)
    ap.add_argument("--heavy", required=True)
    ap.add_argument("--ita", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    pairs = pd.read_csv(PAIRS_CSV, usecols=["p1", "p2", "label", "att1", "att2"])
    label = pairs["label"].to_numpy() == 1
    scores = {}
    for name in (args.light, args.heavy):
        d = np.load(WORK_DIR / f"emb_{name}.npz")
        i1, i2 = E.pair_index(pairs, d["paths"])
        s = E.pair_scores(d["emb"], i1, i2)
        scores[name] = s >= E.threshold_at(s[~label], E.FAR)
    acc_l, acc_h = scores[args.light], scores[args.heavy]
    miss_light = label & acc_h & ~acc_l
    fa_light = ~label & acc_l & ~acc_h

    eth = pairs["att1"].to_numpy()
    res = {
        "light": args.light, "heavy": args.heavy,
        "counts": {"miss_light": int(miss_light.sum()), "false_accept_light": int(fa_light.sum()),
                   "miss_heavy_only": int((label & acc_l & ~acc_h).sum()),
                   "false_accept_heavy_only": int((~label & acc_h & ~acc_l).sum())},
        "ethnicity_gender": {"miss_light": over_representation(eth, miss_light, label),
                             "false_accept_light": over_representation(eth, fa_light, ~label)},
    }
    print(res["counts"], flush=True)
    for kind in ("miss_light", "false_accept_light"):
        print(kind, {g: round(v["ratio"], 2) for g, v in res["ethnicity_gender"][kind].items()}, flush=True)

    if args.ita:
        d = np.load(args.ita)
        tones = subject_tones(d["paths"], d["ita"])
        tone = pairs["p1"].map(lambda p: tones.get("/".join(p.split("/")[:2]), "нет")).to_numpy()
        res["tone"] = {"miss_light": over_representation(tone, miss_light, label),
                       "false_accept_light": over_representation(tone, fa_light, ~label)}
        for kind in ("miss_light", "false_accept_light"):
            print("тон", kind, {g: round(res["tone"][kind][g]["ratio"], 2) for g in TONES if g in res["tone"][kind]},
                  flush=True)

    out = args.out or str(WORK_DIR / f"disagreement_{args.light}_vs_{args.heavy}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("Сохранено:", out, flush=True)


if __name__ == "__main__":
    main()
