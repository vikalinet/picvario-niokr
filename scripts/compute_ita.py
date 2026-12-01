"""Тон кожи по ITA (individual typology angle) для каждого фото BFW.

    python scripts/compute_ita.py [--landmarks work/bfw/landmarks.npz]

ITA = arctan((L − 50) / b) · 180/π в пространстве CIE-Lab; чем меньше, тем
темнее кожа (как в Robinson и др., IEEE TIP 2023). Участки — щёки на
выровненном лице 112×112 (лоб не берём: его часто закрывает чёлка); пиксели
дальше 1σ от среднего по L и по b отбрасываются (тени, блики). ITA снимка —
среднее по оставшимся пикселям.

Результат: work/bfw/ita.npz (paths, ita, pixels) и work/bfw/ita_check.jpg —
16 лиц с отмеченными участками и значением ITA для проверки глазами.
Оговорка: ITA зависит от освещения, у одного человека разброс между снимками
большой; поэтому группы строятся по медиане ITA человека (eval_skin_tone.py).
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np
from insightface.utils import face_align

from bfw_common import IMAGES_DIR, WORK_DIR

PATCHES = [(30, 66, 44, 80), (68, 66, 82, 80)]


def ita_of(crop_bgr: np.ndarray) -> tuple[float, int]:
    lab = cv2.cvtColor(crop_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    px = np.concatenate([lab[y1:y2, x1:x2].reshape(-1, 3) for x1, y1, x2, y2 in PATCHES])
    L, b = px[:, 0], px[:, 2]
    keep = (np.abs(L - L.mean()) <= L.std()) & (np.abs(b - b.mean()) <= b.std())
    L, b = L[keep], b[keep]
    if len(L) == 0:
        return float("nan"), 0
    ita = np.degrees(np.arctan2(L - 50, np.maximum(b, 1e-3)))
    return float(ita.mean()), int(len(L))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--landmarks", default=str(WORK_DIR / "landmarks.npz"))
    args = p.parse_args()

    d = np.load(args.landmarks)
    paths, kps, ok = d["paths"], d["kps"], d["ok"]
    ita = np.full(len(paths), np.nan, dtype=np.float32)
    pixels = np.zeros(len(paths), dtype=np.int32)
    tiles = []
    check = set(np.linspace(0, len(paths) - 1, 16).astype(int))
    for i, rel in enumerate(paths):
        if not ok[i]:
            continue
        crop = face_align.norm_crop(cv2.imread(str(IMAGES_DIR / rel)), kps[i], 112)
        ita[i], pixels[i] = ita_of(crop)
        if i in check:
            tile = crop.copy()
            for x1, y1, x2, y2 in PATCHES:
                cv2.rectangle(tile, (x1, y1), (x2, y2), (0, 255, 0), 1)
            cv2.putText(tile, f"{ita[i]:.0f}", (3, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            tiles.append(tile)
        if (i + 1) % 5000 == 0:
            print(f"  {i + 1}/{len(paths)}", flush=True)

    suffix = "" if len(paths) == 20000 else f"_n{len(paths)}"
    np.savez(WORK_DIR / f"ita{suffix}.npz", paths=paths, ita=ita, pixels=pixels)
    if tiles:
        rows = [np.hstack(tiles[r * 8 : r * 8 + 8]) for r in range(len(tiles) // 8)]
        cv2.imwrite(str(WORK_DIR / f"ita_check{suffix}.jpg"), np.vstack(rows) if rows else np.hstack(tiles))
    print(f"ITA: медиана {np.nanmedian(ita):.1f}, 5–95 % {np.nanpercentile(ita, 5):.1f}…{np.nanpercentile(ita, 95):.1f}",
          flush=True)


if __name__ == "__main__":
    main()
