"""Дообучение кодировщика второй ступени (SigLIP) на логотипах **без брендов замера**.

    python scripts/finetune_encoder.py --samples data/raw/qmul_openlogo/samples.json \\
        --images data/raw/qmul_openlogo/JPEGImages --output work/siglip_ft_it --loss it

Вопрос (план исследования, п. 8): переносится ли
дообучение на **новые** бренды, если учить различать логотипы вообще, на
широком наборе брендов, а не на тех, что потом ищут. У Шульгина и Макарова
(IEEE Access 2023) дообучение на искомых брендах дало +26–28 % близости на
виденных и ±1 % на новых; постановку «широкий набор без искомых» не проверяли.

Данные — вырезы логотипов обучающей части QMUL; изображения с любым из брендов
замера (с учётом вариантов «heineken» / «heineken_text») исключаются целиком.
Часть брендов (по умолчанию 10 %) отложена: на них после каждой эпохи
меряется Recall@1 вырез → ближайший вырез (без самого себя) — перенос на
незнакомые бренды прямо в ходе обучения.

Функции потерь:
- ``it`` — как при предобучении SigLIP (Zhai и др., ICCV 2023): сигмоидная
  потеря по парам «вырез — текст „a logo of <бренд>“», положительные — все пары
  одного бренда в партии. Обучаются обе башни, общее пространство с текстом
  сохраняется — на нём держатся признаки логотипности и текстовый фильтр.
- ``it+ii`` — то же плюс сигмоидная потеря по парам «вырез — вырез» (одного
  бренда — положительные): прямо учит то, чем пользуется галерея.

Партии собираются как P брендов × K вырезов, чтобы в каждой были
положительные пары.

``--recipe clip`` — рецепт Shulgin & Makarov (IEEE Access 2023, раздел IV):
случайные партии по 100 вырезов, две кросс-энтропии (картинка → текст и
текст → картинка) по строкам партии, Adam без затухания весов. Вырезы одного
бренда в партии при этом считаются чужими — как в обычном обучении CLIP.
Нужен, чтобы проверить, не в рецепте ли причина расхождения с их выводом об
отсутствии переноса на новые бренды. Результат — каталог модели и процессора (save_pretrained):
его можно передать в run_experiment_real.py как ``--encoder <каталог>``. В имени
каталога должно быть «siglip» — по нему ClipGallery включает дополнение текста
до постоянной длины.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MANIFEST = ROOT / "data" / "raw" / "qmul_openlogo" / "subset_manifest.json"
BASE_MODEL = "google/siglip-base-patch16-224"
MIN_SIDE = 16
CROP_SIZE = 224


def base_brand(label: str) -> str:
    """Базовое имя бренда: варианты «heineken» / «heineken_text» и «adidas» /
    «adidas1» — один бренд. Цифровой хвост обнаружен в прежних замерах:
    класс «adidas1» в обучающей части QMUL проходил фильтр брендов замера
    (влияние на AP50 — 0,2 п.п.)."""
    return re.sub(r"\d+$", "", label.split("_")[0])


def brand_text(label: str) -> str:
    return f"a logo of {label.replace('_text', '').replace('_', ' ')}"


def collect_crops(samples_path: Path, images: Path, test_brands: set[str]) -> list[dict]:
    """Вырезы логотипов из изображений, где нет ни одного бренда замера."""
    samples = json.loads(samples_path.read_text(encoding="utf-8"))["samples"]
    crops = []
    for sample in samples:
        if sample.get("split") != "train":
            continue
        detections = (sample.get("ground_truth") or {}).get("detections", [])
        if not detections or any(base_brand(d["label"]) in test_brands for d in detections):
            continue
        name = Path(sample["filepath"]).name
        if not (images / name).exists():
            continue
        for det in detections:
            x, y, w, h = det["bounding_box"]
            box = [x * sample["width"], y * sample["height"], w * sample["width"], h * sample["height"]]
            if box[2] >= MIN_SIDE and box[3] >= MIN_SIDE:
                crops.append({"file": name, "bbox": box, "label": det["label"]})
    return crops


def split_brands(labels: list[str], share: float, seed: int) -> tuple[set[str], set[str]]:
    """Отложенные бренды — целиком (по базовому имени), чтобы проверка была на незнакомых."""
    bases = sorted({base_brand(label) for label in labels})
    rng = random.Random(seed)
    held = set(rng.sample(bases, max(1, round(len(bases) * share))))
    train = {label for label in labels if base_brand(label) not in held}
    val = {label for label in labels if base_brand(label) in held}
    return train, val


def limit_photos_per_brand(train: list[dict], max_photos: int, seed: int) -> list[dict]:
    """Оставляет не больше max_photos ФОТОГРАФИЙ на бренд — все их вырезы.

    Отличие от ограничения по вырезам: одно фото может дать несколько
    вырезов, если логотип повторяется в кадре (реклама по периметру
    стадиона, несколько банок на полке) — такое фото считается один раз.
    """
    by_label: dict[str, list[dict]] = defaultdict(list)
    for item in train:
        by_label[item["label"]].append(item)
    rng = random.Random(seed)
    limited = []
    for items in by_label.values():
        files = sorted({item["file"] for item in items})
        rng.shuffle(files)
        kept_files = set(files[:max_photos])
        limited += [item for item in items if item["file"] in kept_files]
    return limited


def pk_batches(
    items: list[dict], brands_per_batch: int, per_brand: int, rng: random.Random
) -> list[list[dict]]:
    """Партии из P брендов × K вырезов; бренды с одним вырезом не берутся (нет пары)."""
    by_brand: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        by_brand[item["label"]].append(item)
    pools = {b: rng.sample(v, len(v)) for b, v in by_brand.items() if len(v) >= 2}
    batches = []
    while len(pools) >= brands_per_batch:
        chosen = rng.sample(sorted(pools), brands_per_batch)
        batch = []
        for brand in chosen:
            pool = pools[brand]
            batch.extend(pool[:per_brand])
            del pool[:per_brand]
            if len(pool) < 2:
                del pools[brand]
        batches.append(batch)
    return batches


def random_batches(items: list[dict], size: int, rng: random.Random) -> list[list[dict]]:
    """Случайные партии без учёта брендов (рецепт CLIP); неполная последняя отбрасывается."""
    order = rng.sample(items, len(items))
    return [order[i : i + size] for i in range(0, len(order) - size + 1, size)]


def clip_loss(image_vec, text_vec, scale):
    """Две кросс-энтропии CLIP: правильная пара — только своя строка партии."""
    import torch
    import torch.nn.functional as F

    logits = image_vec @ text_vec.T * scale.exp()
    target = torch.arange(len(image_vec), device=image_vec.device)
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def sigmoid_pair_loss(a, b, same, scale, bias, mask=None):
    """Сигмоидная потеря SigLIP: каждая пара — отдельная бинарная задача «свои / чужие».

    mask — какие пары учитывать (для «вырез — вырез» исключается пара с самим собой).
    """
    import torch.nn.functional as F

    logits = a @ b.T * scale.exp() + bias
    labels = same.float() * 2 - 1
    terms = -F.logsigmoid(labels * logits)
    if mask is not None:
        terms = terms * mask
    return terms.sum() / a.shape[0]


def pad_square(image, size: int = CROP_SIZE):
    from PIL import Image

    width, height = image.size
    side = max(width, height)
    canvas = Image.new("RGB", (side, side), (128, 128, 128))
    canvas.paste(image, ((side - width) // 2, (side - height) // 2))
    return canvas.resize((size, size), Image.Resampling.BICUBIC)


def load_crop(item: dict, images: Path, cache: Path):
    from PIL import Image

    key = cache / f"{item['file']}_{'_'.join(str(round(v)) for v in item['bbox'])}.jpg"
    if key.exists():
        return Image.open(key).convert("RGB")
    x, y, w, h = item["bbox"]
    crop = pad_square(Image.open(images / item["file"]).convert("RGB").crop((x, y, x + w, y + h)))
    crop.save(key, quality=92)
    return crop


def features(output):
    import torch

    return output if isinstance(output, torch.Tensor) else output.pooler_output


def recall_at_1(model, processor, items: list[dict], images: Path, cache: Path, device: str) -> float:
    """Вырез → ближайший другой вырез: доля, где совпал бренд (на отложенных брендах)."""
    import torch

    if not items:
        return 0.0
    model.eval()
    vectors = []
    with torch.no_grad():
        for start in range(0, len(items), 128):
            chunk = [load_crop(item, images, cache) for item in items[start : start + 128]]
            pixels = processor(images=chunk, return_tensors="pt")["pixel_values"].to(device)
            with torch.autocast(device, enabled=device == "cuda"):
                vectors.append(
                    torch.nn.functional.normalize(
                        features(model.get_image_features(pixel_values=pixels)).float(), dim=-1
                    )
                )
    matrix = torch.cat(vectors)
    similarity = matrix @ matrix.T
    similarity.fill_diagonal_(-2)
    nearest = similarity.argmax(dim=1).tolist()
    labels = [item["label"] for item in items]
    model.train()
    return sum(labels[i] == labels[j] for i, j in enumerate(nearest)) / len(items)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="каталог модели (в имени — «siglip»)")
    parser.add_argument("--loss", choices=("it", "it+ii"), default="it")
    parser.add_argument(
        "--recipe",
        choices=("ours", "clip"),
        default="ours",
        help="clip — рецепт Shulgin & Makarov: случайные партии по --batch-size, "
        "кросс-энтропия, Adam без затухания весов (--loss и P×K не используются)",
    )
    parser.add_argument("--batch-size", type=int, default=100, help="размер партии для --recipe clip")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--brands-per-batch", type=int, default=32)
    parser.add_argument("--per-brand", type=int, default=4)
    parser.add_argument("--val-share", type=float, default=0.1)
    parser.add_argument("--limit-batches", type=int, default=0, help="для пробы: столько партий на эпоху")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--max-brands",
        type=int,
        default=0,
        help="обучать только на N случайных брендах (по базовому имени) — кривая по числу брендов; "
        "отложенные бренды для проверки те же",
    )
    parser.add_argument(
        "--min-steps",
        type=int,
        default=0,
        help="не меньше стольких шагов: эпохи повторяются (при малом числе брендов эпоха короткая)",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=7,
        help="сид отбора отложенных брендов — отдельно от --seed, чтобы в серии прогонов "
        "отложенные бренды были одни и те же",
    )
    parser.add_argument(
        "--include-test-brands",
        action="store_true",
        help="сценарий «знакомые бренды»: вырезы брендов замера (из обучающей части QMUL) тоже идут "
        "в обучение; изображения замера в обучение не попадают (они из тестовой части)",
    )
    parser.add_argument(
        "--max-photos-per-brand",
        type=int,
        default=0,
        help="ограничить обучение N фотографиями на бренд (не вырезами — одно фото может дать "
        "несколько вырезов, если логотип повторяется в кадре); 0 — не ограничивать",
    )
    parser.add_argument("--report", type=Path, default=None, help="JSON с ходом обучения")
    args = parser.parse_args()
    if "siglip" not in args.output.name:
        raise SystemExit("В имени каталога должно быть «siglip» (см. описание)")
    if args.recipe == "clip" and args.loss != "it":
        raise SystemExit("--recipe clip — только с --loss it")

    import torch
    from transformers import AutoModel, AutoProcessor

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    test_brands = {base_brand(d["label"]) for item in manifest["test"] for d in item["detections"]}
    crops = collect_crops(args.samples, args.images, set() if args.include_test_brands else test_brands)
    train_labels, val_labels = split_brands([c["label"] for c in crops], args.val_share, args.split_seed)
    if args.include_test_brands:
        moved = {label for label in val_labels if base_brand(label) in test_brands}
        val_labels -= moved
        train_labels |= moved
    if args.max_brands:
        bases = sorted({base_brand(label) for label in train_labels})
        kept = set(random.Random(args.seed).sample(bases, min(args.max_brands, len(bases))))
        train_labels = {label for label in train_labels if base_brand(label) in kept}
    train = [c for c in crops if c["label"] in train_labels]
    val = [c for c in crops if c["label"] in val_labels]
    photos_before = len({(c["label"], c["file"]) for c in train})
    if args.max_photos_per_brand:
        train = limit_photos_per_brand(train, args.max_photos_per_brand, args.seed)
    photos_after = len({(c["label"], c["file"]) for c in train})
    print(
        f"Вырезов {len(crops)}: обучение {len(train)} ({len(train_labels)} брендов, "
        f"{photos_after} фото{f' из {photos_before}' if args.max_photos_per_brand else ''}), "
        f"отложено {len(val)} ({len(val_labels)} брендов); бренды замера ({len(test_brands)}) "
        f"{'в обучении' if args.include_test_brands else 'исключены'}"
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(BASE_MODEL)
    model = AutoModel.from_pretrained(BASE_MODEL).to(device).train()
    pair_scale = torch.nn.Parameter(torch.tensor(2.3, device=device))
    pair_bias = torch.nn.Parameter(torch.tensor(-8.0, device=device))
    parameters = list(model.parameters()) + ([pair_scale, pair_bias] if args.loss == "it+ii" else [])
    if args.recipe == "clip":
        optimizer = torch.optim.Adam(parameters, lr=args.lr)
    else:
        optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    cache = args.output.parent / "encoder_crops"
    cache.mkdir(parents=True, exist_ok=True)

    history = [
        {
            "epoch": 0,
            "recall@1_heldout_brands": round(
                recall_at_1(model, processor, val, args.images, cache, device), 4
            ),
        }
    ]
    print(f"До обучения: Recall@1 на отложенных брендах {history[0]['recall@1_heldout_brands']}")
    rng = random.Random(args.seed)
    paired = sum(1 for label in train_labels if sum(c["label"] == label for c in train) >= 2)
    brands_per_batch = min(args.brands_per_batch, paired)
    steps_done, epoch = 0, 0
    while epoch < args.epochs or (steps_done < args.min_steps and epoch < 40):
        epoch += 1
        if args.recipe == "clip":
            batches = random_batches(train, args.batch_size, rng)
        else:
            batches = pk_batches(train, brands_per_batch, args.per_brand, rng)
        if args.limit_batches:
            batches = batches[: args.limit_batches]
        started, total = time.time(), 0.0
        for step, batch in enumerate(batches, start=1):
            images = [load_crop(item, args.images, cache) for item in batch]
            labels = [item["label"] for item in batch]
            texts = labels if args.recipe == "clip" else sorted(set(labels))
            pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
            tokens = processor(
                text=[brand_text(t) for t in texts], return_tensors="pt", padding="max_length"
            ).to(device)
            index = torch.tensor([texts.index(label) for label in labels], device=device)
            with torch.autocast(device, enabled=device == "cuda"):
                image_vec = torch.nn.functional.normalize(
                    features(model.get_image_features(pixel_values=pixels)).float(), dim=-1
                )
                text_vec = torch.nn.functional.normalize(
                    features(model.get_text_features(**tokens)).float(), dim=-1
                )
                same_text = index[:, None] == torch.arange(len(texts), device=device)[None, :]
                if args.recipe == "clip":
                    loss = clip_loss(image_vec, text_vec, model.logit_scale)
                else:
                    loss = sigmoid_pair_loss(
                        image_vec, text_vec, same_text, model.logit_scale, model.logit_bias
                    )
                if args.loss == "it+ii":
                    same_image = index[:, None] == index[None, :]
                    off_diagonal = ~torch.eye(len(batch), dtype=torch.bool, device=device)
                    loss = loss + sigmoid_pair_loss(
                        image_vec, image_vec, same_image, pair_scale, pair_bias, off_diagonal
                    )
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item()
            steps_done += 1
            if step % 50 == 0 or step == len(batches):
                print(
                    f"  эпоха {epoch}, шаг {step}/{len(batches)}, потери {total / step:.4f}, "
                    f"{time.time() - started:.0f} с",
                    flush=True,
                )
        recall = recall_at_1(model, processor, val, args.images, cache, device)
        history.append(
            {
                "epoch": epoch,
                "loss": round(total / max(1, len(batches)), 4),
                "recall@1_heldout_brands": round(recall, 4),
            }
        )
        print(f"Эпоха {epoch}: Recall@1 на отложенных брендах {recall:.4f}")

    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    processor.save_pretrained(args.output)
    report = {
        "loss": args.loss,
        "recipe": args.recipe,
        "epochs": epoch,
        "steps": steps_done,
        "brands_limit": args.max_brands,
        "photos_per_brand_limit": args.max_photos_per_brand,
        "train_photos": photos_after,
        "test_brands_in_training": args.include_test_brands,
        "lr": args.lr,
        "train_crops": len(train),
        "train_brands": len(train_labels),
        "val_crops": len(val),
        "val_brands": len(val_labels),
        "history": history,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Модель: {args.output}")


if __name__ == "__main__":
    main()
