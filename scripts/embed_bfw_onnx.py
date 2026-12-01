"""Полные эмбеддинги BFW через ONNX Runtime, без пакета insightface.

Использует те же ONNX-веса и то же выравнивание, что демо-контур:
SCRFD (buffalo_l/det_10g.onnx) + ArcFace 112×112 + модели buffalo_s/buffalo_l.

Зачем: полные эмбеддинги на 20 000 фото BFW нужны для F01/F02. На CPU это
занимает десятки минут, но не требует GPU и пакета insightface.

    python scripts/embed_bfw_onnx.py --limit 200          # проверка
    python scripts/embed_bfw_onnx.py                      # все 20 000 фото
    python scripts/embed_bfw_onnx.py --models buffalo_s   # только одна модель

Результаты:
    work/bfw/landmarks.npz
    work/bfw/emb_buffalo_s.npz
    work/bfw/emb_buffalo_l.npz
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

import live_demo as ld
from bfw_common import IMAGES_DIR, WORK_DIR, list_images

ld.ort.set_default_logger_severity(3)

MODEL_LABELS = {
    "buffalo_s": "MobileFaceNet (buffalo_s, лёгкая)",
    "buffalo_l": "ResNet50 (buffalo_l, тяжёлая)",
}


def center_crop(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    side = min(h, w)
    y0, x0 = (h - side) // 2, (w - side) // 2
    return cv2.resize(image[y0 : y0 + side, x0 : x0 + side], (112, 112))


def providers_for(device: str) -> list[str]:
    if device == "cuda":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def make_landmarks(paths: list[str], force: bool, limit: int, device: str) -> Path:
    suffix = f"_n{limit}" if limit else ""
    target = WORK_DIR / f"landmarks{suffix}.npz"
    if target.exists() and not force:
        print(f"landmarks уже есть: {target}", flush=True)
        return target

    detector = ld.Scrfd(ld.DET_PATH, providers=providers_for(device))
    kps_all = np.zeros((len(paths), 5, 2), dtype=np.float32)
    ok = np.zeros(len(paths), dtype=bool)
    started = time.time()
    for index, rel in enumerate(paths):
        image = cv2.imread(str(IMAGES_DIR / rel))
        if image is None:
            continue
        try:
            kps, _score = ld.detect_landmarks(detector, image)
        except RuntimeError:
            continue
        kps_all[index], ok[index] = kps, True
        if (index + 1) % 1000 == 0:
            print(
                f"  детекция {index + 1}/{len(paths)}, не найдено: {(~ok[: index + 1]).sum()}, "
                f"{time.time() - started:.0f} с",
                flush=True,
            )

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(target, paths=np.array(paths), kps=kps_all, ok=ok)
    print(f"Готово: {target}; лицо не найдено на {(~ok).sum()} из {len(paths)}", flush=True)
    return target


def make_embeddings(
    model: str, paths: list[str], landmarks: Path, force: bool, limit: int, device: str
) -> Path:
    suffix = f"_n{limit}" if limit else ""
    target = WORK_DIR / f"emb_{model}{suffix}.npz"
    if target.exists() and not force:
        print(f"эмбеддинги уже есть: {target}", flush=True)
        return target

    data = np.load(landmarks)
    kps_all, ok = data["kps"], data["ok"]
    embedder = ld.Embedder(ld.REC_PATHS[MODEL_LABELS[model]], providers=providers_for(device))
    if device == "cuda" and "CUDAExecutionProvider" not in embedder.session.get_providers():
        raise SystemExit("CUDAExecutionProvider не подключился: проверьте onnxruntime-gpu")
    emb = np.zeros((len(paths), 512), dtype=np.float32)
    started = time.time()
    for index, rel in enumerate(paths):
        image = cv2.imread(str(IMAGES_DIR / rel))
        if image is None:
            continue
        crop = ld.align(image, kps_all[index]) if ok[index] else center_crop(image)
        emb[index] = embedder.embed(crop)
        if (index + 1) % 1000 == 0:
            print(
                f"  {model} {index + 1}/{len(paths)}, {time.time() - started:.0f} с",
                flush=True,
            )

    np.savez(target, paths=np.array(paths), emb=emb)
    speed = {
        "model": model,
        "device": device,
        "providers": embedder.session.get_providers(),
        "faces": len(paths),
        "elapsed_s": round(time.time() - started, 1),
    }
    (WORK_DIR / f"speed_{model}{suffix}.json").write_text(
        json.dumps(speed, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Готово: {target}; {speed['elapsed_s']} с", flush=True)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=sorted(MODEL_LABELS), default=sorted(MODEL_LABELS))
    parser.add_argument("--limit", type=int, default=0, help="только первые N фото для проверки")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--force", action="store_true", help="пересчитать существующие файлы")
    args = parser.parse_args()

    paths = list_images()
    if args.limit:
        paths = paths[: args.limit]
    print(f"Фото: {len(paths)}; модели: {', '.join(args.models)}", flush=True)

    landmarks = make_landmarks(paths, args.force, args.limit, args.device)
    for model in args.models:
        make_embeddings(model, paths, landmarks, args.force, args.limit, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
