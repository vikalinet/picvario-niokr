"""Шаг 2. Эмбеддинги BFW для одной модели распознавания + замер скорости.

Выравнивание по точкам из шага 1 (стандартный шаблон ArcFace 112×112).
Результат: work/bfw/emb_<pack>.npz (paths, emb — L2-нормированные) и
work/bfw/speed_<pack>.json.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from insightface.utils import face_align

from bfw_common import IMAGES_DIR, MODEL_PACKS, WORK_DIR, load_model, providers

BATCH = 64


def aligned_crop(image: np.ndarray, kps: np.ndarray, ok: bool) -> np.ndarray:
    if ok:
        return face_align.norm_crop(image, kps, image_size=112)
    h, w = image.shape[:2]
    side = min(h, w)
    y0, x0 = (h - side) // 2, (w - side) // 2
    return cv2.resize(image[y0 : y0 + side, x0 : x0 + side], (112, 112))


def measure_speed(model, crops: list[np.ndarray]) -> dict:
    result = {}
    for batch in (1, 32):
        sample = crops[:batch]
        for _ in range(5):
            model.get_feat(sample)
        runs = 50 if batch == 1 else 10
        start = time.perf_counter()
        for _ in range(runs):
            model.get_feat(sample)
        result[f"ms_per_face_batch{batch}"] = (time.perf_counter() - start) * 1000 / (runs * batch)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", choices=list(MODEL_PACKS), help="пакет InsightFace")
    parser.add_argument("--onnx", help="или произвольная ONNX-модель распознавания (напр. квантованная)")
    parser.add_argument("--name", help="имя для файлов результата при --onnx (emb_<name>.npz)")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--landmarks", default=str(WORK_DIR / "landmarks.npz"))
    args = parser.parse_args()

    data = np.load(args.landmarks)
    paths, kps, ok = data["paths"], data["kps"], data["ok"]

    if args.onnx:
        from insightface.model_zoo import model_zoo

        if not args.name:
            raise SystemExit("--onnx требует --name")
        model = model_zoo.get_model(args.onnx, providers=providers(args.device))
        if model is None or model.taskname != "recognition":
            raise SystemExit(f"{args.onnx}: не модель распознавания")
        name, tag = Path(args.onnx).name, args.name
        print(f"{tag}: {model.session.get_providers()[0]}", flush=True)
    elif args.pack:
        model, name = load_model(args.pack, "recognition", providers(args.device))
        tag = args.pack
    else:
        raise SystemExit("нужен --pack или --onnx")
    print(f"Модель: {tag} ({name}), фото: {len(paths)}", flush=True)

    emb = np.zeros((len(paths), 512), dtype=np.float32)
    start = time.time()
    for b in range(0, len(paths), BATCH):
        crops = [
            aligned_crop(cv2.imread(str(IMAGES_DIR / paths[i])), kps[i], bool(ok[i]))
            for i in range(b, min(b + BATCH, len(paths)))
        ]
        feats = model.get_feat(crops)
        emb[b : b + len(crops)] = feats / np.linalg.norm(feats, axis=1, keepdims=True)
        if (b // BATCH) % 50 == 0:
            print(f"  {b + len(crops)}/{len(paths)}, {time.time() - start:.0f} с", flush=True)

    speed = measure_speed(model, crops if len(crops) >= 32 else crops * 32)
    speed.update(pack=tag, model_file=name, device=args.device,
                 providers=model.session.get_providers())

    suffix = "" if len(paths) == 20000 else f"_n{len(paths)}"
    np.savez(WORK_DIR / f"emb_{tag}{suffix}.npz", paths=paths, emb=emb)
    (WORK_DIR / f"speed_{tag}{suffix}.json").write_text(json.dumps(speed, indent=2), encoding="utf-8")
    print(f"Готово, скорость: {speed}", flush=True)


if __name__ == "__main__":
    main()
