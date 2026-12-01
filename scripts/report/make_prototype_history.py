"""Собирает примеры реальных проверок из истории прототипа logos.kalinet.tech."""

from __future__ import annotations

import io
import json
import ssl
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "docs" / "report" / "figures"
BASE = "https://logos.kalinet.tech"

CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE

CHECKS = [
    ("24b3cce3-264a-495e-83cd-b893921ebaf4", "Absa"),
    ("604656a0-5e6d-42c1-82cb-3acc8408e183", "Absa"),
    ("c0d11f73-b603-48ec-b623-4b389dede751", "Absa"),
    ("13ba7c69-1cb3-400b-9274-de769aba5614", "Pick n Pay"),
    ("a212b1b7-80fb-4410-8fb4-713f449b8ac4", "Pick n Pay"),
    ("c84bfc50-ffa4-41f3-b1c2-d70cb6581804", "Pick n Pay"),
]

BRAND_CHECKS = [
    ("6da8addb-114b-4220-88ab-bd117b27922b", "Fesco"),
    ("0c3bd82e-dd41-4673-980d-a466e7bbe35c", "Sber"),
    ("6ea38bcb-bae8-41f0-b51e-e22a32da7142", "Pick n Pay"),
    ("c2809c97-41d4-4375-a746-65ca8e7c589b", "Milka"),
    ("5313ef99-4fb6-4771-94ad-da866b4221f9", "Maersk"),
    ("af84d4e9-0b4f-4885-9ed1-e9cacc211ab2", "Fesco, Sber, Oreo: ложная Oreo"),
]


def font(size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def fetch(check_id: str) -> tuple[dict, Image.Image]:
    url = f"{BASE}/api/checks/{check_id}/thumb"
    with urllib.request.urlopen(url, context=CTX, timeout=30) as response:
        image = Image.open(io.BytesIO(response.read())).convert("RGB")
    return {}, image


def fetch_check(check_id: str) -> dict:
    for batch in batches():
        with urllib.request.urlopen(
            f"{BASE}/api/checks?limit=1000&batch={batch['id']}", context=CTX, timeout=30
        ) as response:
            for check in json.load(response)["checks"]:
                if check["id"] == check_id:
                    return check
    raise SystemExit(f"check not found: {check_id}")


def batches() -> list[dict]:
    with urllib.request.urlopen(f"{BASE}/api/checks/batches?limit=10&offset=0", context=CTX, timeout=30) as response:
        return json.load(response)["batches"]


def panel(check: dict) -> Image.Image:
    url = f"{BASE}/api/checks/{check['id']}/thumb"
    with urllib.request.urlopen(url, context=CTX, timeout=30) as response:
        image = Image.open(io.BytesIO(response.read())).convert("RGB")
    draw = ImageDraw.Draw(image)
    scale_x = image.width / check["width"]
    scale_y = image.height / check["height"]
    for detection in check.get("detections", []):
        box = detection["bbox"]
        x1 = box["x"] * scale_x
        y1 = box["y"] * scale_y
        x2 = (box["x"] + box["width"]) * scale_x
        y2 = (box["y"] + box["height"]) * scale_y
        draw.rectangle([x1, y1, x2, y2], outline=(200, 30, 30), width=3)
        label = f"{detection['brand_name']} {detection['confidence']:.2f}".replace(".", ",")
        draw.text((x1 + 2, max(0, y1 - 16)), label, fill=(200, 30, 30), font=font(14))
    return image


def main() -> int:
    cache = {check["id"]: check for batch in batches() for check in json.load(
        urllib.request.urlopen(
            f"{BASE}/api/checks?limit=1000&batch={batch['id']}", context=CTX, timeout=30
        )
    )["checks"]}

    images = []
    for check_id, caption in CHECKS:
        check = cache.get(check_id)
        if check is None:
            raise SystemExit(f"check not found: {check_id}")
        images.append((panel(check), caption))

    width, height = 480, 270
    margin = 12
    label_height = 26
    columns, rows = 3, 2
    canvas = Image.new(
        "RGB",
        (columns * width + (columns + 1) * margin, rows * (height + label_height) + (rows + 1) * margin),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    for index, (image, caption) in enumerate(images):
        row, column = divmod(index, columns)
        x = margin + column * (width + margin)
        y = margin + row * (height + label_height + margin)
        canvas.paste(image.resize((width, height)), (x, y))
        draw.text((x, y + height + 4), caption, fill="black", font=font(16))
    canvas.save(FIGURES / "prototype_real_history.jpg", quality=92)
    print("собрано: prototype_real_history.jpg")

    brand_images = []
    for check_id, caption in BRAND_CHECKS:
        check = cache.get(check_id)
        if check is not None:
            brand_images.append((panel(check), caption))
    if brand_images:
        brand_canvas = Image.new(
            "RGB",
            (columns * width + (columns + 1) * margin,
             rows * (height + label_height) + (rows + 1) * margin),
            "white",
        )
        brand_draw = ImageDraw.Draw(brand_canvas)
        for index, (image, caption) in enumerate(brand_images[: columns * rows]):
            row, column = divmod(index, columns)
            x = margin + column * (width + margin)
            y = margin + row * (height + label_height + margin)
            brand_canvas.paste(image.resize((width, height)), (x, y))
            brand_draw.text((x, y + height + 4), caption, fill="black", font=font(16))
        brand_canvas.save(FIGURES / "prototype_history_brands.jpg", quality=92)
        print("собрано: prototype_history_brands.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
