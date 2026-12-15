"""Генератор синтетических вариантов логотипа (требование ТЗ, стр. 14).

Берёт эталон логотипа с прозрачностью и компонует его на фоновое изображение,
имитируя четыре группы искажений, названные в техническом задании:
ракурс, освещение, носитель и шум.

Побочный — и важный — эффект: положение логотипа известно точно, поэтому
генератор сразу отдаёт эталонную разметку (ground truth). Это позволяет
измерять mAP/FPR на контрольной выборке, не размечая ничего вручную.
"""

from __future__ import annotations

import io
import math
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

MATERIALS = ("fabric", "metal", "paper", "glass")

GRABCUT_EDGE_MARGIN = 0.08
GRABCUT_ITERATIONS = 5
GRABCUT_MIN_SHARE = 0.03
GRABCUT_MAX_SHARE = 0.92
GRABCUT_MIN_BORDER_CONTRAST = 15.0


@dataclass
class SyntheticSample:
    image: Image.Image
    bbox: tuple[int, int, int, int]
    class_name: str
    params: dict = field(default_factory=dict)


def _perspective_coefficients(
    source: list[tuple[float, float]], target: list[tuple[float, float]]
) -> tuple[float, ...]:
    """Коэффициенты для Image.transform(PERSPECTIVE) по четырём парам точек."""
    matrix = []
    for (sx, sy), (tx, ty) in zip(source, target, strict=True):
        matrix.append([tx, ty, 1, 0, 0, 0, -sx * tx, -sx * ty])
        matrix.append([0, 0, 0, tx, ty, 1, -sy * tx, -sy * ty])
    a = np.array(matrix, dtype=np.float64)
    b = np.array(source, dtype=np.float64).reshape(8)
    solution = np.linalg.solve(a, b)
    return tuple(solution)


MAX_ROTATION_DEGREES = 0.0


def apply_perspective(
    logo: Image.Image,
    rng: random.Random,
    strength: float = 0.22,
    max_rotation: float | None = None,
) -> Image.Image:
    """Ракурс: случайный наклон плоскости логотипа."""
    rotation = MAX_ROTATION_DEGREES if max_rotation is None else max_rotation
    width, height = logo.size
    max_shift_x = width * strength
    max_shift_y = height * strength

    def jitter(x: float, y: float) -> tuple[float, float]:
        return x + rng.uniform(-max_shift_x, max_shift_x), y + rng.uniform(-max_shift_y, max_shift_y)

    target = [jitter(0, 0), jitter(width, 0), jitter(width, height), jitter(0, height)]
    source: list[tuple[float, float]] = [(0, 0), (width, 0), (width, height), (0, height)]
    coefficients = _perspective_coefficients(source, target)
    warped = logo.transform(
        (width, height), Image.Transform.PERSPECTIVE, coefficients, Image.Resampling.BICUBIC
    )
    if rotation <= 0:
        return warped
    return warped.rotate(rng.uniform(-rotation, rotation), resample=Image.Resampling.BICUBIC, expand=True)


def apply_lighting(logo: Image.Image, rng: random.Random) -> Image.Image:
    """Освещение: неравномерная яркость по кадру плюс блик."""
    logo = ImageEnhance.Brightness(logo).enhance(rng.uniform(0.65, 1.3))
    logo = ImageEnhance.Contrast(logo).enhance(rng.uniform(0.7, 1.25))

    width, height = logo.size
    gradient = Image.linear_gradient("L").resize((width, height))
    gradient = gradient.rotate(rng.uniform(0, 360), expand=False)
    shade = np.asarray(gradient, dtype=np.float32) / 255.0
    factor = 0.75 + 0.5 * shade

    array = np.asarray(logo.convert("RGBA")).astype(np.float32)
    array[..., :3] = np.clip(array[..., :3] * factor[..., None], 0, 255)
    shaded = Image.fromarray(array.astype(np.uint8), "RGBA")
    alpha = shaded.split()[3]

    if rng.random() < 0.5:
        highlight = Image.new("RGBA", logo.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(highlight)
        x0 = rng.uniform(0, width)
        draw.polygon(
            [(x0, 0), (x0 + width * 0.18, 0), (x0 - width * 0.1, height), (x0 - width * 0.28, height)],
            fill=(255, 255, 255, rng.randint(40, 90)),
        )
        highlight.putalpha(Image.composite(highlight.split()[3], Image.new("L", logo.size, 0), alpha))
        shaded = Image.alpha_composite(shaded, highlight)
    return shaded


def apply_material(logo: Image.Image, material: str, rng: random.Random) -> Image.Image:
    """Носитель: ткань «съедает» контраст, металл добавляет блеск, бумага — матовая,
    стекло — полупрозрачное."""
    _red, _green, _blue, alpha = logo.split()
    if material == "fabric":
        logo = logo.filter(ImageFilter.GaussianBlur(rng.uniform(0.6, 1.4)))
        alpha = alpha.point(lambda v: int(v * rng.uniform(0.80, 0.92)))
    elif material == "metal":
        logo = ImageEnhance.Contrast(logo).enhance(rng.uniform(1.15, 1.45))
    elif material == "paper":
        logo = ImageEnhance.Color(logo).enhance(rng.uniform(0.75, 0.95))
    elif material == "glass":
        alpha = alpha.point(lambda v: int(v * rng.uniform(0.55, 0.75)))
    logo.putalpha(alpha)
    return logo


def harmonize_colours(
    logo: Image.Image,
    scene: Image.Image,
    rng: random.Random,
    strength_range: tuple[float, float] = (0.10, 0.26),
) -> Image.Image:
    """Подгоняет цветовую температуру логотипа под освещение сцены.

    Главный признак вклеенного изображения — несовпадение цветовой температуры:
    на закатном снимке всё вокруг тёплое, а логотип остаётся нейтральным, и
    граница видна сразу.

    Сдвигается только цветность; собственная яркость логотипа сохраняется. Это
    существенно: сдвиг вместе с яркостью подтягивает логотип к среднему тону
    сцены и на малоконтрастном фоне делает его нечитаемым — такой вариант в
    галерее бесполезен, поскольку узнавать в нём уже нечего.
    """
    strength = rng.uniform(*strength_range)
    scene_mean = np.asarray(scene.convert("RGB")).reshape(-1, 3).mean(axis=0)
    tint = scene_mean / max(1.0, float(scene_mean.mean()))

    array = np.asarray(logo.convert("RGBA")).astype(np.float32)
    rgb = array[..., :3]
    luminance = rgb.mean(axis=2, keepdims=True)
    tinted = rgb * (1 - strength) + rgb * tint * strength

    tinted_luminance = tinted.mean(axis=2, keepdims=True)
    array[..., :3] = tinted * (luminance / np.maximum(tinted_luminance, 1.0))
    return Image.fromarray(np.clip(array, 0, 255).astype(np.uint8), "RGBA")


def feather_edges(
    logo: Image.Image, rng: random.Random, radius_range: tuple[float, float] = (0.4, 1.6)
) -> Image.Image:
    """Смягчает границу логотипа.

    У настоящего объекта в кадре край размыт оптикой и матрицей; идеально резкая
    граница выдаёт наложение. Размывается только альфа-канал, сам рисунок
    остаётся чётким.
    """
    logo = logo.convert("RGBA")
    alpha = logo.split()[3].filter(ImageFilter.GaussianBlur(rng.uniform(*radius_range)))
    logo.putalpha(alpha)
    return logo


def apply_occlusion(
    logo: Image.Image, rng: random.Random, share_range: tuple[float, float] = (0.10, 0.30)
) -> Image.Image:
    """Частичное перекрытие логотипа посторонним предметом.

    В реальной съёмке логотип редко виден целиком: его закрывают складки ткани,
    руки, элементы конструкции. Модель, обученная только на полностью видимых
    логотипах, на такие кадры реагирует плохо.

    Перекрытие вырезается из альфа-канала, поэтому разметка, вычисляемая по
    непрозрачным пикселям, автоматически сузится до видимой части — как и
    должно быть.
    """
    logo = logo.convert("RGBA")
    width, height = logo.size
    alpha = logo.split()[3]
    draw = ImageDraw.Draw(alpha)
    share = rng.uniform(*share_range)

    if rng.random() < 0.5:
        if rng.random() < 0.5:
            box = (
                (0, 0, int(width * share), height)
                if rng.random() < 0.5
                else (int(width * (1 - share)), 0, width, height)
            )
        else:
            box = (
                (0, 0, width, int(height * share))
                if rng.random() < 0.5
                else (0, int(height * (1 - share)), width, height)
            )
        draw.rectangle(box, fill=0)
    else:
        radius = int(min(width, height) * share * 1.6)
        cx = rng.randint(0, width)
        cy = rng.randint(0, height)
        draw.ellipse((cx - radius, cy - radius, cx + radius, cy + radius), fill=0)

    logo.putalpha(alpha)
    return logo


def apply_motion_blur(image: Image.Image, rng: random.Random, max_shift: int = 7) -> Image.Image:
    """Смаз от движения — направленный, в отличие от гауссова размытия.

    Нужен потому, что техническое задание предусматривает обработку видео, где
    смаз при движении камеры или объекта встречается постоянно, а гауссово
    размытие его не воспроизводит: оно симметрично, а смаз вытянут вдоль
    направления движения.
    """
    shift = rng.randint(2, max_shift)
    angle = rng.uniform(0, math.pi)
    step_x = math.cos(angle)
    step_y = math.sin(angle)

    base = np.asarray(image.convert("RGB")).astype(np.float32)
    height, width = base.shape[:2]
    padded = np.pad(base, ((shift, shift), (shift, shift), (0, 0)), mode="edge")
    accumulated = np.zeros_like(base)
    for offset in range(shift):
        dx = round(step_x * (offset - shift / 2))
        dy = round(step_y * (offset - shift / 2))
        shifted = np.roll(np.roll(padded, dy, axis=0), dx, axis=1)
        accumulated += shifted[shift : shift + height, shift : shift + width]
    return Image.fromarray(np.clip(accumulated / shift, 0, 255).astype(np.uint8))


def apply_noise(image: Image.Image, rng: random.Random) -> Image.Image:
    """Шум и артефакты съёмки/сканирования — применяется уже к собранному кадру."""
    if rng.random() < 0.7:
        array = np.asarray(image).astype(np.int16)
        noise = np.random.default_rng(rng.randint(0, 2**31)).normal(0, rng.uniform(3, 11), array.shape)
        array = np.clip(array + noise, 0, 255).astype(np.uint8)
        image = Image.fromarray(array)
    if rng.random() < 0.4:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.1)))
    return image


def rotate_logo(logo: Image.Image, rotation: float) -> Image.Image:
    """Поворот логотипа в плоскости кадра на заданный угол (градусы).

    Ноль — без изменений: прежние измерения без поворотов должны
    воспроизводиться. expand=True: повёрнутый логотип не обрезается по краям
    исходного прямоугольника, прозрачные углы закрываются там же, где и
    остальные прозрачные зоны (compose — сценой, augment_exemplar — средним
    цветом эталона).
    """
    if not rotation:
        return logo
    return logo.rotate(rotation, resample=Image.Resampling.BICUBIC, expand=True)


def compose(
    background: Image.Image,
    logo: Image.Image,
    class_name: str,
    rng: random.Random,
    scale_range: tuple[float, float] = (0.10, 0.30),
    realistic: bool = True,
    rotation: float = 0.0,
) -> SyntheticSample:
    """Собирает один синтетический кадр и возвращает его вместе с точной разметкой.

    realistic включает согласование логотипа со сценой: подгонку цвета под
    освещение, смягчение границы, частичное перекрытие и смаз от движения.
    Выключается, чтобы воспроизвести прежние измерения без изменений.

    rotation — угол поворота логотипа в плоскости кадра (градусы); ноль
    оставляет прежнее поведение.
    """
    background = background.convert("RGB")
    logo = logo.convert("RGBA")

    material = rng.choice(MATERIALS)
    logo = apply_material(logo, material, rng)
    logo = apply_lighting(logo, rng)
    logo = rotate_logo(logo, rotation)
    logo = apply_perspective(logo, rng)

    occluded = False
    if realistic and rng.random() < 0.3:
        logo = apply_occlusion(logo, rng)
        occluded = True

    bg_width, bg_height = background.size
    target_width = int(bg_width * rng.uniform(*scale_range))
    ratio = target_width / logo.width
    logo = logo.resize((target_width, max(1, int(logo.height * ratio))), Image.Resampling.LANCZOS)

    max_x = max(0, bg_width - logo.width)
    max_y = max(0, bg_height - logo.height)
    x = rng.randint(0, max_x) if max_x else 0
    y = rng.randint(0, max_y) if max_y else 0

    harmonized = False
    if realistic:
        patch = background.crop((x, y, x + logo.width, y + logo.height))
        if patch.width and patch.height:
            logo = harmonize_colours(logo, patch, rng)
            harmonized = True
        logo = feather_edges(logo, rng)

    canvas = background.convert("RGBA")
    canvas.alpha_composite(logo, (x, y))
    image = canvas.convert("RGB")

    blurred = False
    if realistic and rng.random() < 0.25:
        image = apply_motion_blur(image, rng)
        blurred = True

    image = apply_noise(image, rng)

    alpha_array = np.asarray(logo.split()[3])
    rows = np.where(alpha_array.max(axis=1) > 10)[0]
    columns = np.where(alpha_array.max(axis=0) > 10)[0]
    if rows.size and columns.size:
        bbox = (
            x + int(columns[0]),
            y + int(rows[0]),
            int(columns[-1] - columns[0] + 1),
            int(rows[-1] - rows[0] + 1),
        )
    else:
        bbox = (x, y, logo.width, logo.height)

    return SyntheticSample(
        image=image,
        bbox=bbox,
        class_name=class_name,
        params={
            "material": material,
            "scale": round(target_width / bg_width, 3),
            "occluded": occluded,
            "harmonized": harmonized,
            "motion_blur": blurred,
        },
    )


def apply_resolution_loss(
    image: Image.Image, rng: random.Random, target_heights: tuple[int, ...] = (16, 24, 32, 48)
) -> Image.Image:
    """Потеря разрешения: логотип, снятый мелко, и увеличенный при вырезании.

    Пятая группа искажений, добавленная по результатам измерений, а не по тексту
    технического задания. Измерено, что на объектах высотой менее 32 пикселей
    точность сопоставления падает до 37,8 % против 83,4 % на крупных, при том что
    такие объекты составляют 28 % контрольной выборки. Прочие искажения этот режим
    не воспроизводят: галерея видит только крупные и резкие изображения эталона,
    тогда как ступень 2 на реальных кадрах получает размытый увеличенный фрагмент.

    Моделируется сам путь потери: уменьшение до реальной высоты, сжатие с потерями
    на этой высоте — именно так теряется мелкая деталь — и увеличение обратно.
    """
    width, height = image.size
    if height < 8:
        return image

    target = rng.choice([h for h in target_heights if h < height] or [max(4, height // 2)])
    scale = target / height
    small = image.resize((max(4, int(width * scale)), target), Image.Resampling.LANCZOS)

    if rng.random() < 0.7:
        buffer = io.BytesIO()
        small.convert("RGB").save(buffer, format="JPEG", quality=rng.randint(30, 70))
        buffer.seek(0)
        small = Image.open(buffer).convert("RGB")

    return small.resize((width, height), Image.Resampling.BICUBIC)


def augment_exemplar(
    crop: Image.Image,
    rng: random.Random,
    resolution_loss: float = 0.0,
    rotation: float = 0.0,
) -> Image.Image:
    """Синтетический вариант эталона, вырезанного из реального кадра.

    Отличается от compose тем, что сцену не собирает: эталон уже снят в реальных
    условиях, накладывать его на посторонний фон незачем и нечем — прозрачности
    у него нет. Применяются те же четыре группы искажений из ТЗ, но к самому
    фрагменту. Прозрачные углы, возникающие после проекционного преобразования,
    закрываются усреднённым цветом самого эталона, иначе на них реагирует
    кодировщик.

    resolution_loss — доля вариантов, к которым дополнительно применяется потеря
    разрешения. По умолчанию ноль: прежние измерения выполнены без неё и должны
    воспроизводиться без изменений.

    rotation — угол поворота фрагмента в плоскости кадра (градусы); ноль
    оставляет прежнее поведение.
    """
    logo = crop.convert("RGBA")
    logo = apply_material(logo, rng.choice(MATERIALS), rng)
    logo = apply_lighting(logo, rng)
    logo = rotate_logo(logo, rotation)
    logo = apply_perspective(logo, rng, strength=0.10)

    mean_color = tuple(int(c) for c in np.asarray(crop.convert("RGB")).reshape(-1, 3).mean(axis=0))
    canvas = Image.new("RGBA", logo.size, (*mean_color, 255))
    canvas.alpha_composite(logo)
    result = apply_noise(canvas.convert("RGB"), rng)

    if resolution_loss and rng.random() < resolution_loss:
        result = apply_resolution_loss(result, rng)
    return result


def load_rgba(path: Path) -> Image.Image:
    return Image.open(path).convert("RGBA")


def flatten_on_neutral(image: Image.Image) -> Image.Image:
    """RGB-заменит фон логотипа: прозрачные зоны заполнятся нейтральным
    фоном. Подходит для конвейера обработки изображений: логотипы могут
    иметь как светлый, так и тёмный прозрачный фон — это нормальная
    ситуация. Результат подаётся по заранее заданному цвету: белый для
    светлого логотипа, чёрный для тёмного. Это может быть и не тот цвет,
    что на самом деле, и это нормально.
    """
    if image.mode not in ("RGBA", "LA", "P"):
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    alpha = rgba.split()[3]
    opaque = np.asarray(alpha) > 128
    if not opaque.any():
        return rgba.convert("RGB")
    luminance = float(np.asarray(rgba.convert("L"), dtype=np.float32)[opaque].mean())
    background = (255, 255, 255) if luminance < 128 else (28, 28, 28)
    canvas = Image.new("RGB", rgba.size, background)
    canvas.paste(rgba.convert("RGB"), (0, 0), alpha)
    return canvas


def remove_background(image: Image.Image) -> Image.Image | None:
    """Вырезает логотип из простого фона (GrabCut) — для эталонов без
    альфа-канала, чтобы они тоже годились для compose(), а не только для
    более слабого augment_exemplar(). Возвращает None, если результат
    выглядит ненадёжным: вызывающий код тогда просто не использует вклейку.

    cv2 импортируется лениво: grabCut нужен только для эталонов без
    прозрачности; для стандартных PNG-логотипов с альфа-каналом эта
    функция не вызывается.
    """
    import cv2  # noqa: F811, local to avoid hard dependency
    rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    if height < 16 or width < 16:
        return None

    margin_x = max(1, int(width * GRABCUT_EDGE_MARGIN))
    margin_y = max(1, int(height * GRABCUT_EDGE_MARGIN))
    rect = (margin_x, margin_y, width - 2 * margin_x, height - 2 * margin_y)

    border = np.concatenate(
        [
            rgb[:margin_y].reshape(-1, 3),
            rgb[-margin_y:].reshape(-1, 3),
            rgb[:, :margin_x].reshape(-1, 3),
            rgb[:, -margin_x:].reshape(-1, 3),
        ]
    )
    center = rgb[margin_y : height - margin_y, margin_x : width - margin_x].reshape(-1, 3)
    border_contrast = float(np.linalg.norm(border.mean(axis=0) - center.mean(axis=0)))
    if border_contrast < GRABCUT_MIN_BORDER_CONTRAST:
        return None

    mask = np.zeros((height, width), np.uint8)
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(rgb, mask, rect, bg_model, fg_model, GRABCUT_ITERATIONS, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None

    foreground = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    share = float(foreground.mean()) / 255
    if share < GRABCUT_MIN_SHARE or share > GRABCUT_MAX_SHARE:
        return None

    softened = cv2.GaussianBlur(foreground, (5, 5), 0)

    rgba = image.convert("RGBA")
    rgba.putalpha(Image.fromarray(softened, mode="L"))
    return rgba
