"""Аугментированные эмбеддинги BFW для F11 (illumination_aug).

Гипотеза эксперимента: часть разрыва между подгруппами объясняется условиями
съёмки (освещение, гамма, резкость), а не этничностью. Проверка — прогнать те
же лица через модель после аугментации и посмотреть, двигается ли разрыв.

Аугментация применяется к кропу 112x112 ПОСЛЕ выравнивания (тот же кроп, что
видит модель); детекция и выравнивание остаются на исходном кадре, иначе
смешиваются две ступени пайплайна.

Уровни аугментации:
- none        — контроль, тот же кроп без изменений;
- gamma_light — гамма 0.8/1.25 (смягчение/затемнение), имитирует разную
                экспозицию;
- gamma_strong — гамма 0.6/1.6 плюс сдвиг яркости +-20;
- blur        — гауссово размытие 3x3, имитирует низкую резкость/сжатие.

Направление аугментации фиксировано сидом (константа seeds.sampling), чтобы
прогон был воспроизводимым: у каждого человека своя, но детерминированная
пара параметров.

Результат: work/bfw/emb_<pack>_<level>.npz (paths, emb) — тот же формат, что
у embed_bfw.py, поэтому measure_faces.py работает без изменений.

    python scripts/augment_faces.py --pack buffalo_l \
        --levels none gamma_light gamma_strong blur --device cuda
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from bfw_common import IMAGES_DIR, MODEL_PACKS, WORK_DIR, load_model, providers
from embed_bfw import aligned_crop

BATCH = 64
LEVELS = ("none", "gamma_light", "gamma_strong", "blur")
SEED = 7


def augment(crop: np.ndarray, level: str, rng: np.random.Generator) -> np.ndarray:
    """Одна аугментация к кропу BGR 112x112. Пары параметров детерминированы rng."""
    if level == "none":
        return crop
    if level == "gamma_light":
        gamma = float(rng.choice([0.8, 1.25]))
    elif level == "gamma_strong":
        gamma = float(rng.choice([0.6, 1.6]))
    else:
        out = cv2.GaussianBlur(crop, (3, 3), 0)
        shift = int(rng.choice([-20, 20]))
        return np.clip(out.astype(np.int16) + shift, 0, 255).astype(np.uint8)
    lut = np.power(np.arange(256, dtype=np.float32) / 255.0, gamma) * 255.0
    if level == "gamma_strong":
        lut = np.clip(lut + float(rng.choice([-20.0, 20.0])), 0, 255)
    return cv2.LUT(crop, lut.astype(np.uint8))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", required=True, choices=list(MODEL_PACKS))
    parser.add_argument("--levels", nargs="+", default=list(LEVELS), choices=list(LEVELS))
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--landmarks", default=str(WORK_DIR / "landmarks.npz"))
    parser.add_argument("--limit", type=int, default=0, help="только первые N фото (проверка контура)")
    args = parser.parse_args()

    data = np.load(args.landmarks)
    paths, kps, ok = data["paths"], data["kps"], data["ok"]
    if args.limit:
        paths, kps, ok = paths[: args.limit], kps[: args.limit], ok[: args.limit]

    model, name = load_model(args.pack, "recognition", providers(args.device))
    print(f"Модель: {args.pack} ({name}), фото: {len(paths)}, уровни: {args.levels}", flush=True)

    for level in args.levels:
        emb = np.zeros((len(paths), 512), dtype=np.float32)
        start = time.time()
        for b in range(0, len(paths), BATCH):
            crops = []
            for i in range(b, min(b + BATCH, len(paths))):
                image = cv2.imread(str(IMAGES_DIR / paths[i]))
                crop = aligned_crop(image, kps[i], bool(ok[i]))
                rng = np.random.default_rng(SEED * 1_000_003 + int(i))
                crops.append(augment(crop, level, rng))
            feats = model.get_feat(crops)
            emb[b : b + len(crops)] = feats / np.linalg.norm(feats, axis=1, keepdims=True)
            if (b // BATCH) % 50 == 0:
                print(f"  {level}: {b + len(crops)}/{len(paths)}, {time.time() - start:.0f} с", flush=True)
        out = WORK_DIR / f"emb_{args.pack}_{level}.npz"
        np.savez(out, paths=paths, emb=emb)
        print(f"Готово: {out}", flush=True)


if __name__ == "__main__":
    main()
