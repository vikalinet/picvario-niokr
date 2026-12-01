"""Собирает примеры интерфейса прототипа для отчёта.

Источник — соседний проект Logo_Detection. Путь можно переопределить
переменной окружения LOGO_DETECTION_DIR.
"""

from __future__ import annotations

import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(os.environ.get("LOGO_DETECTION_DIR", ROOT.parent / "logo_detection"))
FIGURES = ROOT / "docs" / "report" / "figures"


def font(size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def label(canvas: Image.Image, xy: tuple[int, int], text: str) -> None:
    ImageDraw.Draw(canvas).text(xy, text, fill="black", font=font(24))


def compose_ui() -> None:
    local_registration = FIGURES / "ui_registration.png"
    local_detection = FIGURES / "prototype_fesco_fesco_a.jpg"
    if local_registration.exists() and local_detection.exists():
        registration = Image.open(local_registration).convert("RGB")
        detection = Image.open(local_detection).convert("RGB")
        height = 430
        margin, label_height, gap = 18, 30, 18
        registration = registration.resize(
            (round(registration.width * height / registration.height), height),
            Image.Resampling.LANCZOS,
        )
        detection = detection.resize(
            (round(detection.width * height / detection.height), height),
            Image.Resampling.LANCZOS,
        )
        width = registration.width + detection.width + gap + margin * 2
        canvas = Image.new("RGB", (width, height + label_height + margin * 2), "white")
        label(canvas, (margin, 6), "Регистрация бренда")
        label(canvas, (margin + registration.width + gap, 6), "Проверка кадра: Fesco")
        y = margin + label_height
        canvas.paste(registration, (margin, y))
        canvas.paste(detection, (margin + registration.width + gap, y))
        canvas.save(FIGURES / "prototype_ui.png")
        return

    registration = Image.open(SOURCE / "docs/images/ui_detect.jpg").convert("RGB").crop((0, 0, 1000, 500))
    detection = Image.open(SOURCE / "docs/images/ui_result.jpg").convert("RGB").crop((0, 200, 1000, 1250))
    video = Image.open(SOURCE / "docs/images/ui_video.jpg").convert("RGB").crop((150, 120, 1000, 1028))

    height = 520
    registration = registration.resize((int(registration.width * height / registration.height), height))
    detection = detection.resize((int(detection.width * height / detection.height), height))
    top_width = registration.width + detection.width + 40
    video = video.resize((top_width, int(video.height * top_width / video.width)))

    margin = 20
    canvas = Image.new("RGB", (top_width + margin * 2, 40 + height + 40 + video.height + margin), "white")
    label(canvas, (margin, 8), "Регистрация бренда по эталонам")
    label(canvas, (margin + registration.width + 20, 8), "Проверка кадра")
    canvas.paste(registration, (margin, 40))
    canvas.paste(detection, (margin + registration.width + 20, 40))
    label(canvas, (margin, 40 + height + 8), "Видео и экспозиция бренда")
    canvas.paste(video, (margin, 40 + height + 40))
    canvas.save(FIGURES / "prototype_ui.png")


def copy_synthetic() -> None:
    local = FIGURES / "examples_za_synth_brands.jpg"
    source = local if local.exists() else SOURCE / "data/results/synthetic_samples.jpg"
    if not source.exists():
        source = SOURCE / "data/synthetic/preview_gt.jpg"
    image = Image.open(source).convert("RGB")
    image.save(FIGURES / "prototype_synthetic.jpg", quality=92)


def crop_storyboard() -> None:
    local = FIGURES / "prototype_video_fesco.png"
    if local.exists():
        Image.open(local).convert("RGB").save(FIGURES / "prototype_storyboard.jpg", quality=92)
        return
    image = Image.open(SOURCE / "data/clips/times_square/обзор_с_рамками.jpg").convert("RGB")
    image.crop((0, 0, image.width, min(image.height, 1782))).save(
        FIGURES / "prototype_storyboard.jpg", quality=92
    )


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    compose_ui()
    copy_synthetic()
    crop_storyboard()
    print("собраны: prototype_ui.png, prototype_synthetic.jpg, prototype_storyboard.jpg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
