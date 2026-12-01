"""Шаг 1. Находит лицо и 5 опорных точек на каждом фото BFW (SCRFD из buffalo_l).

Детектор и выравнивание одни для всех моделей распознавания, чтобы сравнение
моделей не зависело от детекции. Результат: work/bfw/landmarks.npz.

Если лицо не найдено, точки не заполняются (ok=False) — шаг 2 берёт для такого
фото центральную часть кадра; число таких фото попадает в отчёт.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from bfw_common import DETECTOR_PACK, IMAGES_DIR, WORK_DIR, list_images, load_model, providers

PAD = 0.3


def detect_one(detector, image: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Возвращает 5 точек и рамку лучшего лица в координатах исходного кадра."""
    h, w = image.shape[:2]
    pad_y, pad_x = int(h * PAD), int(w * PAD)
    padded = cv2.copyMakeBorder(image, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT)
    boxes, kps = detector.detect(padded, max_num=0, metric="default")
    if boxes is None or len(boxes) == 0:
        return None
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    best = int(np.argmax(areas))
    offset = np.array([pad_x, pad_y, pad_x, pad_y], dtype=np.float32)
    box = np.asarray(boxes[best], dtype=np.float32)[:4]
    return kps[best] - offset[:2], box - offset


def save_example(image: np.ndarray, result, target: Path) -> None:
    """Отрисовывает рамку и 5 точек; пропуск остаётся видимым, а не теряется."""
    canvas = image.copy()
    if result is None:
        cv2.putText(
            canvas, "face not found", (12, 32), cv2.FONT_HERSHEY_SIMPLEX,
            0.9, (0, 0, 220), 2, cv2.LINE_AA,
        )
    else:
        kps, box = result
        x1, y1, x2, y2 = (int(round(v)) for v in box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 180, 0), 2)
        for x, y in kps:
            cv2.circle(canvas, (int(round(x)), int(round(y))), 3, (0, 0, 220), -1)
    target.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(target), canvas)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--limit", type=int, default=0, help="только первые N фото (проверка)")
    parser.add_argument(
        "--examples-dir",
        type=Path,
        default=None,
        help="сохранить N кадров с рамкой и 5 точками (для отчёта)",
    )
    parser.add_argument("--examples", type=int, default=12, help="сколько примеров сохранить")
    parser.add_argument(
        "--examples-only",
        action="store_true",
        help="только сохранить примеры детекции, не пересчитывая landmarks.npz",
    )
    args = parser.parse_args()

    paths = list_images()
    if args.limit:
        paths = paths[: args.limit]

    if args.examples_only and args.examples_dir is None:
        parser.error("--examples-only требует --examples-dir")

    example_indices: set[int] = set()
    if args.examples_dir is not None:
        count = min(args.examples, len(paths))
        if count:
            example_indices = set(np.linspace(0, len(paths) - 1, count).astype(int).tolist())

    detector, name = load_model(DETECTOR_PACK, "detection", providers(args.device))
    detector.prepare(ctx_id=0 if args.device == "cuda" else -1, input_size=(320, 320), det_thresh=0.3)
    print(f"Детектор: {DETECTOR_PACK}/{name}, фото: {len(paths)}", flush=True)

    if args.examples_only:
        for i in sorted(example_indices):
            rel = paths[i]
            image = cv2.imread(str(IMAGES_DIR / rel))
            result = detect_one(detector, image)
            save_example(image, result, args.examples_dir / f"{i:05d}_{Path(rel).name}")
        print(f"Примеры детекции: {args.examples_dir} ({len(example_indices)} шт.)", flush=True)
        return

    kps_all = np.zeros((len(paths), 5, 2), dtype=np.float32)
    ok = np.zeros(len(paths), dtype=bool)
    start = time.time()
    for i, rel in enumerate(paths):
        image = cv2.imread(str(IMAGES_DIR / rel))
        result = detect_one(detector, image)
        if result is not None:
            kps_all[i], ok[i] = result[0], True
        if i in example_indices:
            save_example(
                image,
                result,
                args.examples_dir / f"{i:05d}_{Path(rel).name}",
            )
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1}/{len(paths)}, не найдено: {(~ok[: i + 1]).sum()}, {time.time() - start:.0f} с", flush=True)

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    out = WORK_DIR / ("landmarks.npz" if not args.limit else f"landmarks_limit{args.limit}.npz")
    np.savez(out, paths=np.array(paths), kps=kps_all, ok=ok)
    print(f"Готово: {out}, лицо не найдено на {(~ok).sum()} из {len(paths)} фото", flush=True)
    if args.examples_dir is not None:
        print(f"Примеры детекции: {args.examples_dir} ({len(example_indices)} шт.)", flush=True)


if __name__ == "__main__":
    main()
