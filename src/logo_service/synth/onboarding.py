"""Генерация синтетических вариантов эталона при регистрации бренда.

Требование ТЗ (стр. 14): при вводе логотипа выполняется автогенерация
синтетических вариантов эталона.

Качество вариантов решающим образом зависит от того, можно ли вырезать
логотип из фона, и путей поэтому три.

**Эталон с прозрачностью** — фирменный файл бренда. Логотип компонуется на
настоящую фотографию: он получает реальное окружение, границы смешиваются с
фоном, освещение ложится на сцену. Затем область логотипа вырезается обратно —
галерее нужен фрагмент, а не кадр целиком.

Насколько этот путь лучше искажения выреза, на нынешней методике не измерено:
единственная проверка (`2026-10-11_background_synthesis`, adidas+nike, 45
объектов) дала композиции AP50 32,3–32,6 % против 39,3 % у искажения. Выборка
мала, вывод не окончательный, но повторять цифру «до 26,6 п.п.» из более
раннего измерения нельзя — она не воспроизводится.

**Эталон без прозрачности, но на простом фоне** — большинство реальных
загрузок: скриншот, фото логотипа на белом/однотонном фоне. Фон вырезается
автоматически (generator.remove_background, по цвету углов кадра) — при удаче
эталон попадает в тот же сильный путь, что и файл с прозрачностью.

**Эталон, из которого фон вырезать не удалось** (сложная сцена, не простой
фон) — композиция невозможна. Применяются те же искажения, но к самому
фрагменту; прирост скромнее — около 4 п.п.

Различие существенно и для интерфейса: оператору полезно знать, какой путь
применился к его файлу и почему.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from logo_service.synth.generator import augment_exemplar, compose, flatten_on_neutral, remove_background

# Углы поворота (градусы), по которым идут варианты одного эталона: первый —
# без поворота, дальше наклоны вывески/упаковки, затем вертикальная надпись.
# К каждому углу добавляется небольшой случайный разброс, чтобы два эталона не
# давали одинаковых поворотов. Переворот на 180° не берём: логотип вверх ногами
# встречается редко, а в галерее он сближает бренд с зеркальными/симметричными
# знаками.
ROTATION_ANGLES: tuple[float, ...] = (0, 15, -15, 30, -30, 90, -90, 45, -45)
ROTATION_JITTER = 3.0
# Выключатель для замеров «с поворотами / без»: в сервисе всегда включён.
ROTATION_ENABLED = True

DATA_DIR = Path(__file__).resolve().parents[3] / "data"

# Фоны по сюжетам: витрины, вывески, упаковка, одежда, техника. Логотип на них
# оказывается в том окружении, где он встречается в работе, а не на пейзаже.
CONTEXT_BACKGROUNDS_DIR = DATA_DIR / "backgrounds_context"

# Нейтральные пейзажи. Используются, когда сюжетных фонов нет, и остаются
# основой контрольной выборки: на них заведомо нет чужих логотипов, которые
# в измерениях превратили бы верную детекцию в ложную.
BACKGROUNDS_DIR = DATA_DIR / "backgrounds"

# Размеры подбираются не случайно из одного диапазона, а по ступеням, и каждая
# получает свою долю вариантов. Основание — измерения: точность сопоставления
# падает с 0,834 на объектах выше 96 пикселей до 0,378 на объектах ниже 32, и
# именно мелкие составляют 28 % реальной выборки. Случайный разброс из широкого
# диапазона давал бы мелких вариантов слишком мало — ровно ту же ошибку, из-за
# которой провалилось дообучение детектора на стороннем наборе.
SCALE_STEPS: tuple[tuple[str, tuple[float, float], float], ...] = (
    ("мелкий", (0.06, 0.12), 0.35),
    ("средний", (0.12, 0.25), 0.35),
    ("крупный", (0.25, 0.45), 0.30),
)

# Доля вариантов с потерей разрешения — для эталонов без прозрачности, где
# композиция недоступна и разнообразие приходится добирать искажениями.
RESOLUTION_LOSS_SHARE = 0.4

# Сколько заведомо деградированных записей эталона регистрируется на класс.
#
# Запись моделирует путь, которым мелкий логотип реально достигает второй
# ступени: уменьшение до реальной высоты объекта, сжатие с потерями на этой
# высоте, увеличение обратно (generator.apply_resolution_loss). Хранятся
# отдельно от обычной синтетики и подключаются к сопоставлению только для
# вырезанных областей высотой менее ClipGallery.degraded_max_height — иначе
# нарочно ухудшенное представление конкурировало бы с чистым эталоном там,
# где оно не нужно (см. embedder/clip_gallery.py, _class_similarities).
#
# Число — не выбор, а то, чем измерено. На 600 реальных кадрах при рабочей
# точке поставляемого режима «Баланс» (siglip, отрыв 0,10, логотипность
# 0,015, 40 фоновых прототипов): mAP@0.5 0,3541 → 0,3569, точность
# сопоставления на найденных объектах 0,8478 → 0,8687, точность 0,4564 →
# 0,4534 (в пределах случайной изменчивости измерения). Числа —
# data/results/summary_tta_base.json (без деградированных записей) и
# summary_degraded_on.json. Менять DEGRADED_PER_CLASS без повторного
# измерения — значит поставлять непроверенное число.
DEGRADED_PER_CLASS = 6

MIN_TRANSPARENT_SHARE = 0.05  # ниже этого альфа-канал считаем формальным

# Наименьший допустимый разброс яркости в варианте. Сочетание мелкого размера,
# полупрозрачного материала и подгонки цвета иногда даёт почти однородный
# фрагмент, в котором логотипа уже не видно. Такой вариант в галерее вреден: он
# близок к любому ровному участку фона и повышает оценку ложных срабатываний.
MIN_CONTRAST = 12.0
MAX_ATTEMPTS = 4


@dataclass
class VariantSet:
    images: list[Image.Image] = field(default_factory=list)
    method: str = "none"
    backgrounds_used: int = 0
    sizes: dict[str, int] = field(default_factory=dict)
    # Ступень размера для каждого варианта, в том же порядке, что images.
    # Нужна интерфейсу: без подписи разброс размеров на превью не читается,
    # поскольку все плитки показываются одинаковыми.
    labels: list[str] = field(default_factory=list)
    note: str = ""
    # Из какого эталона получен каждый вариант (индекс в списке эталонов).
    sources: list[int] = field(default_factory=list)
    # Почему выбран этот путь, если композиция недоступна: нужно, чтобы
    # пояснение оператору не выдавало слабый путь за обычный.
    reason: str = ""


def plan_sizes(count: int) -> list[tuple[str, tuple[float, float]]]:
    """Раскладывает запрошенное число вариантов по ступеням размера.

    Наибольший остаток отдаётся мелкой ступени: при малом числе вариантов
    потерять именно её опаснее всего, поскольку на мелких объектах качество
    распознавания и так самое низкое.
    """
    plan: list[tuple[str, tuple[float, float]]] = []

    # Если вариантов хватает на все ступени, каждая получает хотя бы один:
    # пропущенная ступень означает, что целого режима съёмки галерея не видела.
    if count >= len(SCALE_STEPS):
        plan.extend((label, scale_range) for label, scale_range, _ in SCALE_STEPS)

    remaining = count - len(plan)
    for label, scale_range, share in SCALE_STEPS:
        plan.extend([(label, scale_range)] * int(remaining * share))

    index = 0
    while len(plan) < count:
        label, scale_range, _ = SCALE_STEPS[index % len(SCALE_STEPS)]
        plan.append((label, scale_range))
        index += 1
    return plan[:count]


def plan_rotations(count: int, rng: random.Random) -> list[float]:
    """Угол поворота для каждого из count вариантов одного эталона: по кругу по
    ROTATION_ANGLES, первый вариант — всегда без поворота."""
    if not ROTATION_ENABLED:
        return [0.0] * count
    angles: list[float] = []
    for index in range(count):
        base = ROTATION_ANGLES[index % len(ROTATION_ANGLES)]
        angles.append(0.0 if index == 0 else base + rng.uniform(-ROTATION_JITTER, ROTATION_JITTER))
    return angles


def has_transparency(image: Image.Image) -> bool:
    """Есть ли у изображения значимая прозрачность.

    Проверяется не наличие альфа-канала, а его содержимое: сохранённый из
    редактора PNG часто имеет полностью непрозрачный альфа-канал, и композиция
    по нему дала бы логотип, вклеенный вместе с его прямоугольным фоном.
    """
    if image.mode not in ("RGBA", "LA", "P"):
        return False
    rgba = image.convert("RGBA")
    alpha = np.asarray(rgba.split()[3])
    return bool((alpha < 200).mean() >= MIN_TRANSPARENT_SHARE)


def load_backgrounds() -> tuple[list[Path], str]:
    """Фоны для композиции и пояснение, какие именно взяты.

    Сюжетные предпочитаются нейтральным: вариант эталона тем полезнее, чем ближе
    его окружение к тому, где логотип встретится на самом деле.
    """
    context = _image_files(CONTEXT_BACKGROUNDS_DIR)
    if context:
        return context, "сюжетные — витрины, вывески, упаковка, одежда, техника"

    neutral = _image_files(BACKGROUNDS_DIR)
    if neutral:
        return neutral, ("нейтральные пейзажи; сюжетные не загружены — python scripts/fetch_backgrounds.py")
    return [], "фонов нет"


def _image_files(directory: Path) -> list[Path]:
    """Файлы фонов в каталоге, расширение без учёта регистра.

    В наборе сюжетных фонов встречаются .JPG и .jpeg, а на Linux glob("*.jpg")
    регистрозависим: такие файлы иначе молча терялись бы.
    """
    if not directory.exists():
        return []
    return sorted(
        path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg")
    )


def prepare_for_composition(exemplars: list[Image.Image]) -> tuple[list[Image.Image], int]:
    """Эталоны, годные для compose(): с прозрачностью как есть, плюс те, из
    которых фон получилось вырезать автоматически (remove_background, по цвету
    углов кадра). Второе значение — сколько получены автоматическим вырезанием,
    для пояснения оператору в интерфейсе.
    """
    prepared: list[Image.Image] = []
    auto_cut = 0
    for image in exemplars:
        if has_transparency(image):
            prepared.append(image)
            continue
        cut = remove_background(image)
        if cut is not None:
            prepared.append(cut)
            auto_cut += 1
    return prepared, auto_cut


def generate_degraded(
    exemplars: list[Image.Image], rng: random.Random | None = None, count: int = DEGRADED_PER_CLASS
) -> list[Image.Image]:
    """Заведомо деградированные записи эталона для мелких областей.

    В отличие от generate(), путь единственный и не зависит от того, есть ли у
    эталона прозрачность: деградация (generator.apply_resolution_loss) строится
    непосредственно из самого эталона, а не из его композиции со сценой, и
    прозрачные поля закрываются средним цветом фрагмента тем же способом, что
    и в generator.augment_exemplar.

    Возвращает список изображений, а не VariantSet: эти записи не показываются
    оператору как обычные варианты (превью только вводит в заблуждение — их
    ценность не в правдоподобии, а в намеренном ухудшении) и передаются прямо
    в ClipGallery.register(degraded=...).
    """
    if count <= 0 or not exemplars:
        return []
    rng = rng or random.Random()
    flat = [flatten_on_neutral(image) for image in exemplars]
    return [augment_exemplar(flat[index % len(flat)], rng, resolution_loss=1.0) for index in range(count)]


def generate_per_exemplar(
    exemplars: list[Image.Image], count: int, rng: random.Random | None = None
) -> VariantSet:
    """count синтетических вариантов НА КАЖДЫЙ эталон — со своим набором
    поворотов и размеров у каждого.

    Раньше count делился между эталонами по кругу: при двух и при пяти эталонах
    бренд получал одно и то же общее число вариантов, и у каждого эталона их
    оставалось тем меньше, чем больше эталонов загружено. Варианты в результате
    чередуются по эталонам, чтобы превью (первые несколько штук) показывало все.
    """
    if count <= 0 or not exemplars:
        return VariantSet(note="Генерация не запрашивалась")
    rng = rng or random.Random()
    parts = [generate([exemplar], count, rng) for exemplar in exemplars]

    merged = VariantSet(method=parts[0].method, backgrounds_used=parts[0].backgrounds_used)
    sizes: Counter[str] = Counter()
    for position in range(count):
        for source, part in enumerate(parts):
            if position < len(part.images):
                merged.images.append(part.images[position])
                merged.labels.append(part.labels[position] if part.labels else "")
                merged.sources.append(source)
    for part in parts:
        sizes.update(part.sizes)
    merged.sizes = dict(sizes)
    methods = {part.method for part in parts}
    if len(methods) > 1:
        merged.method = "смешанный: " + ", ".join(sorted(methods))
    paths = []
    for index, part in enumerate(parts):
        detail = f"эталон {index + 1} — {part.method}"
        if part.reason:
            detail += f" ({part.reason})"
        paths.append(detail)
    # Сведения о фонах, размерах и углах берём из удачной части: если первый
    # эталон ушёл в слабый путь, его пояснение к остальным не относится.
    composed = next((part for part in parts if part.method == "композиция на фотографии"), None)
    tail = composed.note if composed is not None else parts[0].note
    merged.note = (
        f"По {count} вариантов на каждый из {len(exemplars)} эталонов, всего {len(merged.images)}; "
        "у каждого эталона свои размеры и углы поворота. "
        f"Путь: {'; '.join(paths)}. " + tail
    )
    return merged


def generate(exemplars: list[Image.Image], count: int, rng: random.Random | None = None) -> VariantSet:
    """Синтетические варианты для набора эталонов одного бренда.

    Варианты распределяются по эталонам по кругу: при пяти эталонах и восьми
    вариантах каждый эталон получает их примерно поровну.
    """
    if count <= 0 or not exemplars:
        return VariantSet(note="Генерация не запрашивалась")

    rng = rng or random.Random()
    transparent, auto_cut = prepare_for_composition(exemplars)
    backgrounds, backgrounds_kind = load_backgrounds()
    angles = plan_rotations(count, rng)

    variants: list[Image.Image] = []
    if transparent and backgrounds:
        labels: list[str] = []
        sizes: Counter[str] = Counter()
        retried = 0
        for index, (label, scale_range) in enumerate(plan_sizes(count)):
            logo = transparent[index % len(transparent)].convert("RGBA")
            best: Image.Image | None = None
            best_contrast = -1.0

            # Несколько попыток: из-за случайности материала и фона вариант может
            # выйти почти однородным. Оставляем лучший из полученных, а не первый.
            for _ in range(MAX_ATTEMPTS):
                background = Image.open(rng.choice(backgrounds))
                sample = compose(background, logo, "", rng, scale_range=scale_range, rotation=angles[index])
                x, y, w, h = sample.bbox
                crop = sample.image.crop((x, y, x + w, y + h))
                contrast = float(np.asarray(crop.convert("L"), dtype=np.float32).std())
                if contrast > best_contrast:
                    best, best_contrast = crop, contrast
                if contrast >= MIN_CONTRAST:
                    break
                retried += 1

            assert best is not None  # MAX_ATTEMPTS ≥ 1: хотя бы одна попытка была
            variants.append(best)
            labels.append(f"{label}, {angles[index]:+.0f}°")
            sizes[label] += 1

        breakdown = ", ".join(f"{label} — {sizes[label]}" for label, _, _ in SCALE_STEPS if sizes[label])
        return VariantSet(
            images=variants,
            method="композиция на фотографии",
            backgrounds_used=len(backgrounds),
            sizes=dict(sizes),
            labels=labels,
            note=f"Эталонов для вклейки: {len(transparent)} из {len(exemplars)}"
            + (f" (вырезано автоматически: {auto_cut})" if auto_cut else "")
            + ". "
            f"Фоны {backgrounds_kind} ({len(backgrounds)} шт.). "
            f"Размеры распределены: {breakdown} — мелкие нужны отдельно, "
            "на них качество распознавания падает вдвое. "
            "Углы поворота: "
            + ", ".join(f"{angle:+.0f}°" for angle in angles)
            + "."
            + (f" Пересоздано из-за низкого контраста: {retried}." if retried else ""),
        )

    flat = [flatten_on_neutral(image) for image in exemplars]
    variants = [
        augment_exemplar(
            flat[index % len(flat)], rng, resolution_loss=RESOLUTION_LOSS_SHARE, rotation=angles[index]
        )
        for index in range(count)
    ]
    reason = (
        "автоматическое вырезание фона не удалось (фон не однотонный)"
        if not transparent
        else "нет фоновых изображений в data/backgrounds"
    )
    return VariantSet(
        images=variants,
        labels=[f"{angle:+.0f}°" for angle in angles],
        method="искажение фрагмента",
        note=f"Композиция не применялась: {reason}. Прирост качества будет ниже; "
        "для лучшего результата загрузите фирменный PNG с прозрачным фоном.",
        reason=reason,
    )
