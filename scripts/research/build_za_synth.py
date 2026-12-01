"""Собирает синтетический набор логотипов ЮАР: логотип × уличный фон ЮАР.

Вход — два каталога, подготовленных harvest_za_logos.py и
harvest_za_backgrounds.py:

* ``data/raw/za_logos/`` — эталоны брендов (PNG/SVG-превью, обычно с альфой);
* ``data/raw/za_backgrounds/`` — снимки Google Street View по ЮАР.

Для каждого кадра ``compose()`` вклеивает логотип в сцену с четырьмя группами
искажений из ТЗ (ракурс, освещение, носитель, шум) и возвращает точную
разметку — bbox считается по непрозрачным пикселям, а не по холсту логотипа.
Ручная разметка не нужна: положение известно по построению.

Кадры пишутся в ``data/raw/za_synth/`` (в git не коммитится), манифест по
конвенции проекта — в ``data/manifests/logos/za_synth.json``: поле ``brands``
означает бренды **оценки** (как в manifest_osld), а не всё, что было в
каталоге.

    python scripts/research/build_za_synth.py --per-brand 8 --negatives 60
    python scripts/research/build_za_synth.py --per-brand 2 --dry-run

Ограничение набора: он синтетический. Он проверяет, узнаётся ли знак на
правдоподобной сцене, но не заменяет реальные юар-фотографии: распределение
ракурсов, перекрытий и качества съёмки в нём задано генератором.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402

from common import ROOT, now_iso, sha256_file, write_json  # noqa: E402

from logo_service.synth.generator import compose, load_rgba  # noqa: E402

LOGO_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".gif")
BG_SUFFIXES = (".jpg", ".jpeg", ".png")

SPLIT_SHARES = {"train": 0.25, "dev": 0.25, "test": 0.50}

CUT_CORNER_SHARE = 0.12
CUT_BORDER_UNIFORM = 0.55
CUT_BORDER_TOLERANCE = 40.0
CUT_MIN_DISTANCE = 28.0
CUT_MIN_SHARE = 0.03
CUT_MAX_SHARE = 0.97


def _corner_pixels(rgb: np.ndarray) -> np.ndarray:
    """Пиксели четырёх углов — кандидаты в подложку."""
    height, width = rgb.shape[:2]
    ch = max(1, int(height * CUT_CORNER_SHARE))
    cw = max(1, int(width * CUT_CORNER_SHARE))
    return np.concatenate(
        [
            rgb[:ch, :cw].reshape(-1, 3),
            rgb[:ch, -cw:].reshape(-1, 3),
            rgb[-ch:, :cw].reshape(-1, 3),
            rgb[-ch:, -cw:].reshape(-1, 3),
        ]
    )


def _background_from_edge(candidate: np.ndarray) -> np.ndarray:
    """Пиксели-кандидаты в подложку, связанные с краем кадра.

    Именно они и есть фон. Пиксели того же цвета внутри знака (белые буквы на
    красной плашке SUPERSPAR, надпись ShopRite) с краем не связаны и остаются
    частью логотипа — без этого различия буквы становились прозрачными, и в
    кадр вклеивалась плашка без надписи.

    scipy тянется транзитивно через scikit-learn из requirements; если его нет,
    работает заливка от края на чистом numpy — медленнее, но без зависимости.
    """
    try:
        from scipy import ndimage

        labels, _count = ndimage.label(candidate)
        edge_labels = np.unique(
            np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
        )
        edge_labels = edge_labels[edge_labels != 0]
        return np.isin(labels, edge_labels)
    except ImportError:
        pass

    reached = np.zeros_like(candidate, dtype=bool)
    reached[0], reached[-1], reached[:, 0], reached[:, -1] = (
        candidate[0],
        candidate[-1],
        candidate[:, 0],
        candidate[:, -1],
    )
    while True:
        grown = reached.copy()
        grown[1:] |= reached[:-1]
        grown[:-1] |= reached[1:]
        grown[:, 1:] |= reached[:, :-1]
        grown[:, :-1] |= reached[:, 1:]
        grown &= candidate
        if grown.sum() == reached.sum():
            return reached
        reached = grown


def cut_on_flat_background(image: Image.Image) -> Image.Image | None:
    """Альфа по цветовой дистанции от подложки — замена GrabCut для плоских подложек.

    Возвращает None, если подложка неоднородна или найденная доля объекта
    неправдоподобна: тогда логотип лучше пропустить, чем вклеить прямоугольник.
    """
    rgb = np.asarray(image.convert("RGB")).astype(np.float32)
    height, width = rgb.shape[:2]
    if min(height, width) < 24:
        return None

    corners = _corner_pixels(rgb)
    background = np.median(corners, axis=0)
    uniform = float(
        (np.linalg.norm(corners - background, axis=1) < CUT_BORDER_TOLERANCE).mean()
    )
    if uniform < CUT_BORDER_UNIFORM:
        return None

    distance = np.linalg.norm(rgb - background, axis=2)
    background_mask = _background_from_edge(distance < CUT_MIN_DISTANCE)
    foreground = ~background_mask
    share = float(foreground.mean())
    if share < CUT_MIN_SHARE or share > CUT_MAX_SHARE:
        return None

    softness = np.clip((distance - CUT_MIN_DISTANCE) / CUT_MIN_DISTANCE, 0.0, 1.0)
    alpha = np.where(background_mask, 0.0, np.maximum(softness, 1.0))
    mask = Image.fromarray((alpha * 255).astype(np.uint8), "L").filter(
        ImageFilter.GaussianBlur(0.8)
    )
    result = image.convert("RGBA")
    result.putalpha(mask)
    return result


def has_transparency(image: Image.Image) -> bool:
    if image.mode not in ("RGBA", "LA") and "transparency" not in image.info:
        return False
    alpha = image.convert("RGBA").split()[3]
    return alpha.getextrema()[0] < 250


def filter_backgrounds(paths: list[Path]) -> tuple[list[Path], list[tuple[str, str]]]:
    """Убирает кадры, на которых Street View не успел загрузиться.

    В наборе HF есть снимки, снятые до отрисовки панорамы: почти чёрное поле с
    логотипом Google и подписью «Loading Street View». Такой кадр как фон
    бесполезен — логотип на нём не виден, и метрика по нему ничего не измеряет.
    Признак — крайне низкая средняя яркость или почти полное отсутствие
    вариации: настоящая улица даёт и то, и другое с большим запасом.
    """
    kept: list[Path] = []
    broken: list[tuple[str, str]] = []
    for path in paths:
        try:
            with Image.open(path) as image:
                array = np.asarray(image.convert("RGB"), dtype=np.float32)
        except Exception as error:
            broken.append((path.name, f"не читается: {error}"))
            continue
        mean, deviation = float(array.mean()), float(array.std())
        if mean < 45.0:
            broken.append((path.name, f"тёмный кадр (средняя яркость {mean:.0f})"))
        elif deviation < 18.0:
            broken.append((path.name, f"нет деталей (разброс {deviation:.0f})"))
        else:
            kept.append(path)
    return kept, broken


def load_logos(logo_dir: Path) -> tuple[dict[str, Image.Image], list[dict]]:
    """Эталоны по брендам: сначала прозрачные, затем вырезанные из плоского фона."""
    logos: dict[str, Image.Image] = {}
    skipped: list[dict] = []
    for path in sorted(logo_dir.iterdir()):
        if path.suffix.lower() not in LOGO_SUFFIXES or path.name == "manifest.json":
            continue
        brand = path.stem
        try:
            image = Image.open(path)
            image.load()
        except Exception as error:
            skipped.append({"brand": brand, "file": path.name, "reason": f"не читается: {error}"})
            continue

        if has_transparency(image):
            logos[brand] = load_rgba(path)
            continue

        cut = cut_on_flat_background(image)
        if cut is None:
            skipped.append(
                {"brand": brand, "file": path.name, "reason": "нет альфы и подложка не плоская"}
            )
            continue
        logos[brand] = cut
    return logos, skipped


def assign_split(index: int, seed: int) -> str:
    """Разбиение кадра по хэшу «бренд-индекс», а не по порядку обхода."""
    bucket = int(hashlib.md5(f"{seed}:{index}".encode()).hexdigest()[:8], 16) % 100
    train_edge = int(SPLIT_SHARES["train"] * 100)
    dev_edge = train_edge + int(SPLIT_SHARES["dev"] * 100)
    if bucket < train_edge:
        return "train"
    if bucket < dev_edge:
        return "dev"
    return "test"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--per-brand", type=int, default=8, help="кадров на бренд")
    parser.add_argument("--negatives", type=int, default=60, help="чистых фонов без логотипа")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--limit-brands", type=int, default=0, help="взять первые N брендов")
    parser.add_argument("--dry-run", action="store_true", help="только план, без записи кадров")
    args = parser.parse_args()

    logo_dir = args.data_root / "za_logos"
    bg_dir = args.data_root / "za_backgrounds"
    out_dir = args.data_root / "za_synth"
    images_dir = out_dir / "images"
    negatives_dir = out_dir / "negatives"

    if not logo_dir.exists():
        raise SystemExit(f"Нет каталога логотипов {logo_dir}. Сначала harvest_za_logos.py")
    if not bg_dir.exists():
        raise SystemExit(f"Нет каталога фонов {bg_dir}. Сначала harvest_za_backgrounds.py")

    logos, skipped_logos = load_logos(logo_dir)
    backgrounds = sorted(p for p in bg_dir.iterdir() if p.suffix.lower() in BG_SUFFIXES)
    if not backgrounds:
        raise SystemExit(f"В {bg_dir} нет фонов")
    if not logos:
        raise SystemExit(f"В {logo_dir} не нашлось ни одного логотипа с альфой или на плоском фоне")

    backgrounds, broken = filter_backgrounds(backgrounds)
    if broken:
        print(f"Отброшено незагруженных фонов: {len(broken)}")
        for name, reason in broken[:5]:
            print(f"  - {name:<50} {reason}")

    brands = sorted(logos)
    if args.limit_brands:
        brands = brands[: args.limit_brands]

    print(f"Логотипов пригодно: {len(logos)} (пропущено {len(skipped_logos)})")
    print(f"Брендов в сборке: {len(brands)}, фонов: {len(backgrounds)}")
    print(f"Кадров: ~{len(brands) * args.per_brand}, негативов: {args.negatives}")

    if args.dry_run:
        for brand in brands[:10]:
            print(f"    {brand:<34} {logos[brand].size}")
        if len(brands) > 10:
            print(f"    … ещё {len(brands) - 10}")
        return 0

    images_dir.mkdir(parents=True, exist_ok=True)
    negatives_dir.mkdir(parents=True, exist_ok=True)

    previous: dict[str, dict] = {}
    inventory_path = out_dir / "inventory.json"
    if inventory_path.exists():
        previous = {
            item["file"]: item
            for item in json.loads(inventory_path.read_text(encoding="utf-8")).get("frames", [])
        }

    frames: list[dict] = []
    inventory: list[dict] = []

    for brand_index, brand in enumerate(brands):
        logo = logos[brand]
        for index in range(args.per_brand):
            name = f"{brand}__{index:03d}.jpg"
            target = images_dir / name
            split = assign_split(brand_index * args.per_brand + index, args.seed)
            if target.exists() and target.stat().st_size > 0 and name in previous:
                cached = previous[name]
                with Image.open(target) as probe:
                    width, height = probe.size
                frames.append(
                    {
                        "file": name,
                        "width": width,
                        "height": height,
                        "split": split,
                        "detections": cached["detections"],
                    }
                )
                inventory.append({**cached, "split": split})
                continue

            rng = random.Random(args.seed * 100003 + brand_index * 1009 + index)
            background_path = rng.choice(backgrounds)
            with Image.open(background_path) as background_image:
                background = background_image.convert("RGB")
                sample = compose(background, logo, brand, rng)

            sample.image.save(target, quality=92)
            bbox = sample.bbox
            width, height = sample.image.size
            detection = {
                "label": brand,
                "bbox_rel": [
                    round(bbox[0] / width, 6),
                    round(bbox[1] / height, 6),
                    round(bbox[2] / width, 6),
                    round(bbox[3] / height, 6),
                ],
            }
            frames.append(
                {"file": name, "width": width, "height": height, "split": split, "detections": [detection]}
            )
            inventory.append(
                {
                    "file": name,
                    "brand": brand,
                    "background": background_path.name,
                    "seed": args.seed * 100003 + brand_index * 1009 + index,
                    "split": split,
                    "detections": [detection],
                    "params": sample.params,
                }
            )
            write_json(
                inventory_path,
                {
                    "created_at": now_iso(),
                    "seed": args.seed,
                    "per_brand": args.per_brand,
                    "frames": inventory,
                    "negatives": [f"negative__{i:03d}.jpg" for i in range(args.negatives)],
                },
            )
            print(f"  + {name:<46} {sample.params}", flush=True)

    negative_names: list[str] = []
    for index in range(args.negatives):
        background_path = backgrounds[index % len(backgrounds)]
        name = f"negative__{index:03d}.jpg"
        target = negatives_dir / name
        if not (target.exists() and target.stat().st_size > 0):
            with Image.open(background_path) as background_image:
                background_image.convert("RGB").save(target, quality=92)
        negative_names.append(name)
        if index < 3:
            print(f"  ~ {name:<46} {background_path.name}", flush=True)

    test_frames = [f for f in frames if f["split"] == "test"]
    dev_frames = [f for f in frames if f["split"] == "dev"]
    train_frames = [f for f in frames if f["split"] == "train"]
    eval_brands = sorted({d["label"] for f in test_frames for d in f["detections"]})
    objects = sum(len(f["detections"]) for f in test_frames)

    manifest = {
        "dataset": "za_synth",
        "domain": "logos",
        "name": "Синтетика ЮАР: логотипы брендов на уличных фонах",
        "source": (
            "логотипы — Wikimedia Commons (Category:Logos of companies of South Africa); "
            "фоны — charlottev/google-streetview-images-by-country"
        ),
        "license": (
            "логотипы под своими лицензиями Commons, товарные знаки принадлежат владельцам; "
            "фоны — MIT / Google Street View; только некоммерческое исследование"
        ),
        "root_hint": "<data-root>/za_synth",
        "logo_hint": "<data-root>/za_logos",
        "background_hint": "<data-root>/za_backgrounds",
        "created_at": now_iso(),
        "generator": {
            "module": "logo_service.synth.generator",
            "function": "compose",
            "realistic": True,
            "scale_range": [0.10, 0.30],
            "seed": args.seed,
            "per_brand": args.per_brand,
        },
        "split": {
            "mode": "frame_hash",
            "seed": args.seed,
            "shares": SPLIT_SHARES,
            "test_images": len(test_frames),
            "test_objects": objects,
            "test_brands": len(eval_brands),
            "dev_images": len(dev_frames),
            "train_images": len(train_frames),
            "negatives": len(negative_names),
            "brands_available": len(logos),
            "brands_used": len(brands),
            "split_rule": (
                "md5(seed:индекс кадра)[:8] % 100 по долям train/dev/test; кадр целиком в одном разбиении"
            ),
            "negatives_rule": "уличные фоны без вклейки, по кругу; служат для FPR",
        },
        "brands": eval_brands,
        "brands_normalized": eval_brands,
        "frames": [
            {"file": f["file"], "sha256": sha256_file(images_dir / f["file"])} for f in test_frames
        ],
        "frames_digest": hashlib.sha256(
            "\n".join(sorted(sha256_file(images_dir / f["file"]) for f in test_frames)).encode("utf-8")
        ).hexdigest(),
        "dev_frames": [
            {"file": f["file"], "sha256": sha256_file(images_dir / f["file"])} for f in dev_frames
        ],
        "dev_frames_digest": hashlib.sha256(
            "\n".join(sorted(sha256_file(images_dir / f["file"]) for f in dev_frames)).encode("utf-8")
        ).hexdigest(),
        "negatives_list": [
            {"file": name, "sha256": sha256_file(negatives_dir / name)} for name in negative_names
        ],
        "detections": {f["file"]: f["detections"] for f in frames},
        "skipped_logos": skipped_logos,
        "limitations": (
            "синтетика: проверяет узнавание знака на правдоподобной сцене, но не заменяет "
            "реальные юар-фотографии — нужны 200–300 реальных кадров от партнёра"
        ),
        "constants": json.loads(
            (ROOT / "config" / "constants.json").read_text(encoding="utf-8")
        ),
    }
    manifest_path = write_json(ROOT / "data" / "manifests" / "logos" / "za_synth.json", manifest)
    write_json(
        inventory_path,
        {
            "created_at": now_iso(),
            "seed": args.seed,
            "per_brand": args.per_brand,
            "frames": inventory,
            "negatives": negative_names,
        },
    )

    print(f"\nКадров: {len(frames)} (train {len(train_frames)}, dev {len(dev_frames)}, test {len(test_frames)})")
    print(f"Брендов в оценке: {len(eval_brands)}, объектов: {objects}, негативов: {len(negative_names)}")
    print(f"Манифест: {manifest_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
