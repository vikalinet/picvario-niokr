"""F09: эмбеддинги BFW при трёх режимах приватности.

- none — контроль;
- background — размыт весь кадр, кроме области лица; выровненный кроп не меняется;
- face — размыт сам выровненный кроп 112×112, то есть лицо как биометрия.

    python scripts/augment_privacy.py --pack buffalo_l --mode face --device cuda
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


def blur_background(image: np.ndarray, kps: np.ndarray, ok: bool, sigma: float) -> np.ndarray:
    blurred = cv2.GaussianBlur(image, (0, 0), sigma)
    if not ok:
        return blurred
    xs, ys = kps[:, 0], kps[:, 1]
    width, height = xs.max() - xs.min(), ys.max() - ys.min()
    pad_x, pad_y = int(width * 0.25), int(height * 0.25)
    x0 = max(0, int(xs.min()) - pad_x)
    x1 = min(image.shape[1], int(xs.max()) + pad_x)
    y0 = max(0, int(ys.min()) - pad_y)
    y1 = min(image.shape[0], int(ys.max()) + pad_y)
    blurred[y0:y1, x0:x1] = image[y0:y1, x0:x1]
    return blurred


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", required=True, choices=list(MODEL_PACKS))
    parser.add_argument("--mode", required=True, choices=("none", "background", "face"))
    parser.add_argument("--sigma", type=float, default=12.0)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--landmarks", default=str(WORK_DIR / "landmarks.npz"))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    data = np.load(args.landmarks)
    paths, kps, ok = data["paths"], data["kps"], data["ok"]
    if args.limit:
        paths, kps, ok = paths[: args.limit], kps[: args.limit], ok[: args.limit]

    model, name = load_model(args.pack, "recognition", providers(args.device))
    print(f"Модель: {args.pack} ({name}), режим: {args.mode}, фото: {len(paths)}", flush=True)

    emb = np.zeros((len(paths), 512), dtype=np.float32)
    start = time.time()
    for b in range(0, len(paths), BATCH):
        crops = []
        for i in range(b, min(b + BATCH, len(paths))):
            image = cv2.imread(str(IMAGES_DIR / paths[i]))
            if args.mode == "background":
                image = blur_background(image, kps[i], bool(ok[i]), args.sigma)
            crop = aligned_crop(image, kps[i], bool(ok[i]))
            if args.mode == "face":
                crop = cv2.GaussianBlur(crop, (0, 0), args.sigma)
            crops.append(crop)
        feats = model.get_feat(crops)
        emb[b : b + len(crops)] = feats / np.linalg.norm(feats, axis=1, keepdims=True)
        if (b // BATCH) % 50 == 0:
            print(f"  {b + len(crops)}/{len(paths)}, {time.time() - start:.0f} с", flush=True)

    out = WORK_DIR / f"emb_{args.pack}_privacy_{args.mode}.npz"
    np.savez(out, paths=paths, emb=emb)
    print(f"Готово: {out}", flush=True)


if __name__ == "__main__":
    main()
