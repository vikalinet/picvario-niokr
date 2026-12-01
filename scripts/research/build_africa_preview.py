"""Превью африканских данных: логотипы и кадры в контакт-листы.

Собирает четыре картинки в `docs/africa/preview/`:
* `za_logos.png` — банк южноафриканских логотипов;
* `za_synth_frames.png` — примеры синтетических уличных сцен;
* `logodet_africa_frames.png` — примеры реальных кадров 14 африканских брендов;
* `african_brands_14.png` — по одному эталону на каждый из 14 брендов LogoDet.

    python scripts/research/build_africa_preview.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "docs" / "africa" / "preview"
TILE = 200
PAD = 10


def font(size: int = 14):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def grid(paths: list[Path], columns: int, tile: int, labels: list[str] | None = None, crops: list | None = None):
    rows = math.ceil(len(paths) / columns)
    label_height = 20 if labels else 0
    width = columns * (tile + PAD) + PAD
    height = rows * (tile + label_height + PAD) + PAD
    canvas = Image.new("RGB", (width, height), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    for index, path in enumerate(paths):
        row, column = divmod(index, columns)
        image = Image.open(path).convert("RGB")
        if crops is not None:
            x, y, w, h = crops[index]
            image = image.crop((x, y, x + w, y + h))
        image.thumbnail((tile, tile), Image.LANCZOS)
        left = PAD + column * (tile + PAD) + (tile - image.width) // 2
        top = PAD + row * (tile + label_height + PAD) + (tile - image.height) // 2
        canvas.paste(image, (left, top))
        if labels:
            text_y = PAD + row * (tile + label_height + PAD) + tile + 2
            draw.text((PAD + column * (tile + PAD) + 4, text_y), labels[index], fill=(30, 30, 30), font=font(12))
    return canvas


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)

    logos = sorted(
        [p for p in (RAW / "za_logos").glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    )[:48]
    if logos:
        grid(logos, columns=8, tile=140).save(OUT / "za_logos.png", quality=90)
        print(f"za_logos: {len(logos)}")

    za_frames = sorted((RAW / "za_synth" / "images").glob("*.jpg"))[:12]
    if za_frames:
        grid(za_frames, columns=4, tile=260).save(OUT / "za_synth_frames.png", quality=90)
        print(f"za_synth: {len(za_frames)}")

    af_dir = RAW / "logodet_africa"
    af_manifest = json.loads((af_dir / "manifest.json").read_text(encoding="utf-8"))
    brand_files: dict[str, Path] = {}
    for item in af_manifest["exemplars"]:
        brand_files.setdefault(item["label"], af_dir / "images" / item["file"])
    brands = sorted(brand_files)
    if brands:
        grid(
            [brand_files[brand] for brand in brands],
            columns=7,
            tile=170,
            labels=brands,
        ).save(OUT / "african_brands_14.png", quality=90)
        print(f"бренды: {len(brands)}")

    af_frames = sorted((af_dir / "images").glob("*.jpg"))[:12]
    if af_frames:
        names = [path.name.split("__")[0] for path in af_frames]
        grid(af_frames, columns=4, tile=240, labels=names).save(OUT / "logodet_africa_frames.png", quality=90)
        print(f"logodet_africa: {len(af_frames)}")

    print(f"Превью: {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
