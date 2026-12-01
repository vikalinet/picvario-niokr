"""Импорт RFW из pickled `.bin` в раскладку, которую ждёт `scripts/eval_rfw.py`.

Официальный тестовый архив RFW_test.tar.gz содержит четыре файла
`<Раса>_test.bin` — pickle (protocol 2) с парой (список JPEG как строк latin1,
список меток пар). Разметки 5 точек в архиве нет, но кадры уже выровнены:
все 112x112, как вход ArcFace. Поэтому в `txts/<раса>/<раса>_lmk.txt`
записывается шаблон ArcFace — преобразование выравнивания становится
тождественным, и протокол замера не меняется.

    python scripts/research/import_rfw_bins.py \
        --bins-dir /root/datasets/rfw/RFW_test \
        --out data/raw/rfw/test

После импорта работает обычный замер:

    PATH=/root/face_recognition/.venv/bin:$PATH \
    bash experiments/faces/F04_rfw_transfer/run.sh
"""

from __future__ import annotations

import argparse
import io
import pickle
import sys
from pathlib import Path

from PIL import Image

ARCFACE_DST = (
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
)


def race_from_bin(path: Path) -> str:
    return path.stem.removesuffix("_test")


def pair_rows(labels: list[bool]) -> tuple[list[tuple[str, ...]], list[tuple[str, int]]]:
    """Строки pairs.txt и имена файлов в порядке кадров внутри pickle.

    Положительная пара — один pid с номерами 1 и 2; отрицательная — два разных
    pid, по одному кадру. Раскладка совпадает с load_pairs в eval_rfw.py.
    """
    rows: list[tuple[str, ...]] = []
    files: list[tuple[str, int]] = []
    for index, label in enumerate(labels):
        if label:
            pid = f"p{index:05d}"
            rows.append((pid, "1", "2"))
            files.extend([(pid, 1), (pid, 2)])
        else:
            left, right = f"a{index:05d}", f"b{index:05d}"
            rows.append((left, "1", right, "1"))
            files.extend([(left, 1), (right, 1)])
    return rows, files


def landmark_line(filename: str) -> str:
    points = "\t".join(f"{x:.4f}\t{y:.4f}" for x, y in ARCFACE_DST)
    return f"{filename}\t0\t{points}"


def import_bin(path: Path, out: Path) -> dict:
    race = race_from_bin(path)
    with path.open("rb") as handle:
        images, labels = pickle.load(handle, encoding="latin1")
    rows, files = pair_rows(labels)
    if len(files) != len(images):
        raise SystemExit(f"{path.name}: кадров {len(images)}, а по меткам ожидалось {len(files)}")

    images_dir = out / "data" / race
    txt_dir = out / "txts" / race
    images_dir.mkdir(parents=True, exist_ok=True)
    txt_dir.mkdir(parents=True, exist_ok=True)

    landmarks = []
    for (pid, number), blob in zip(files, images, strict=True):
        name = f"{pid}_{number:04d}.jpg"
        folder = images_dir / pid
        folder.mkdir(parents=True, exist_ok=True)
        with Image.open(io.BytesIO(blob.encode("latin1"))) as image:
            image.convert("RGB").save(folder / name, quality=95)
        landmarks.append(landmark_line(name))

    (txt_dir / f"{race}_pairs.txt").write_text("\n".join("\t".join(row) for row in rows) + "\n", encoding="utf-8")
    (txt_dir / f"{race}_lmk.txt").write_text("\n".join(landmarks) + "\n", encoding="utf-8")
    return {"race": race, "pairs": len(rows), "images": len(images)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bins-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--races", nargs="+", default=None)
    args = parser.parse_args()

    bins = sorted(args.bins_dir.glob("*_test.bin"))
    if args.races:
        wanted = {race.lower() for race in args.races}
        bins = [path for path in bins if race_from_bin(path).lower() in wanted]
    if not bins:
        print(f"Нет *_test.bin в {args.bins_dir}", file=sys.stderr)
        return 2

    total_pairs = total_images = 0
    for path in bins:
        result = import_bin(path, args.out)
        total_pairs += result["pairs"]
        total_images += result["images"]
        print(f"{result['race']}: {result['pairs']} пар, {result['images']} кадров")
    print(f"Итого: {total_pairs} пар, {total_images} кадров -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
