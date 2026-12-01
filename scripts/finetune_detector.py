"""Fine-tune a class-agnostic Faster R-CNN region proposer on QMUL-OpenLogo.

Standalone, minimal re-implementation of the training loop this project's
stage-1 detector fine-tuning has used (torchvision Faster R-CNN v2,
ResNet50-FPN, SGD + OneCycleLR, 2 classes: background / logo). Reads the
samples.json produced by scripts/prepare_qmul_data.py.

    python scripts/finetune_detector.py --samples data/raw/qmul_openlogo/samples.json \\
        --images data/raw/qmul_openlogo/JPEGImages --epochs 3 --output work/stage1.pt
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.utils.data as tud
import torchvision
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from prepare_qmul_data import brand_base

NUM_CLASSES = 2
LEARNING_RATE = 5e-3
BATCH_SIZE = 4
NUM_WORKERS = 4
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "raw" / "qmul_openlogo" / "subset_manifest.json"


def load_records(
    samples_path: Path,
    images_dir: Path,
    split: str,
    exclude_bases: set[str] | None = None,
) -> tuple[list[dict], dict]:
    """Записи обучения.

    exclude_bases — базовые имена брендов, которых не должно быть в обучении.
    Кадр, где встречается такой бренд, выбрасывается целиком: оставить его
    нельзя, иначе детектор видел бы форму зачётного логотипа, и сценарий
    «новый бренд» перестал бы быть новым.
    """
    samples = json.loads(samples_path.read_text(encoding="utf-8"))["samples"]
    records = []
    dropped_images = 0
    dropped_objects = 0
    for sample in samples:
        if sample["split"] != split:
            continue
        image_path = images_dir / sample["filepath"]
        if not image_path.exists():
            continue
        detections = sample["ground_truth"]["detections"]
        if exclude_bases:
            bases = {brand_base(det["label"]) for det in detections}
            if bases & exclude_bases:
                dropped_images += 1
                dropped_objects += len(detections)
                continue
        boxes = []
        for det in detections:
            x, y, w, h = det["bounding_box"]
            boxes.append(
                [x * sample["width"], y * sample["height"], (x + w) * sample["width"], (y + h) * sample["height"]]
            )
        if boxes:
            records.append({"image": image_path, "boxes": boxes})
    return records, {
        "images_in_training": len(records),
        "dropped_images": dropped_images,
        "dropped_objects": dropped_objects,
    }


def eval_brand_bases(manifest_path: Path) -> set[str]:
    """Базовые имена брендов оценочной выборки — их не должно быть в обучении."""
    if not manifest_path.exists():
        raise SystemExit(
            f"Нет описи выборки {manifest_path}. Сначала scripts/prepare_qmul_data.py"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bases: set[str] = set()
    for item in manifest["test"]:
        for detection in item["detections"]:
            bases.add(brand_base(detection["label"]))
    return bases


class LogoDataset(tud.Dataset):
    def __init__(self, records: list[dict], train: bool) -> None:
        self.records = records
        self.train = train

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image = Image.open(record["image"]).convert("RGB")
        boxes = torch.tensor(record["boxes"], dtype=torch.float32)

        if self.train and random.random() < 0.5:
            image = TF.hflip(image)
            width = image.width
            boxes = boxes.clone()
            boxes[:, [0, 2]] = width - boxes[:, [2, 0]]

        boxes[:, 0::2] = boxes[:, 0::2].clamp(0, image.width)
        boxes[:, 1::2] = boxes[:, 1::2].clamp(0, image.height)
        keep = (boxes[:, 2] > boxes[:, 0] + 1) & (boxes[:, 3] > boxes[:, 1] + 1)
        boxes = boxes[keep]
        if boxes.numel() == 0:
            boxes = torch.tensor([[0.0, 0.0, 2.0, 2.0]])

        target = {
            "boxes": boxes,
            "labels": torch.ones((len(boxes),), dtype=torch.int64),
            "image_id": torch.tensor([index]),
        }
        return TF.to_tensor(image), target


def collate(batch):
    return tuple(zip(*batch))


def build_model() -> torch.nn.Module:
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init-from", type=Path, default=None, help="resume/warm-start checkpoint")
    parser.add_argument(
        "--exclude-test-brands",
        action="store_true",
        help="сценарий «новые бренды»: выбросить из обучения кадры с брендами оценочной выборки",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=MANIFEST,
        help="опись выборки: из неё берутся бренды, исключаемые из обучения",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="ограничить обучение случайной подвыборкой кадров (0 — все); "
        "подвыборка детерминирована --seed и записывается в train_stats",
    )
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    exclude_bases = eval_brand_bases(args.manifest) if args.exclude_test_brands else set()
    records, stats = load_records(args.samples, args.images, split="train", exclude_bases=exclude_bases)
    print(f"Train images: {len(records)}")
    if exclude_bases:
        print(
            f"Исключено брендов зачёта: {len(exclude_bases)}; "
            f"выброшено изображений: {stats['dropped_images']}, "
            f"объектов: {stats['dropped_objects']}"
        )
    if args.max_images and len(records) > args.max_images:
        records = random.Random(args.seed).sample(records, args.max_images)
        stats["images_available"] = stats["images_in_training"]
        stats["images_in_training"] = len(records)
        stats["max_images"] = args.max_images
        print(f"Подвыборка обучения: {len(records)} кадров (seed {args.seed})")
    loader = tud.DataLoader(
        LogoDataset(records, train=True), batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, collate_fn=collate, pin_memory=device == "cuda",
    )

    model = build_model()
    if args.init_from:
        model.load_state_dict(torch.load(args.init_from, map_location=device)["model"])
        print(f"Warm start: {args.init_from}")
    model = model.to(device)

    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(parameters, lr=LEARNING_RATE, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=LEARNING_RATE, total_steps=args.epochs * len(loader), pct_start=0.1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    print(f"Device: {device}, trainable params: {sum(p.numel() for p in parameters) / 1e6:.1f}M")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        started = time.time()
        total_loss = 0.0
        for step, (images, targets) in enumerate(loader, start=1):
            images = [image.to(device, non_blocking=True) for image in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            with torch.amp.autocast("cuda", enabled=device == "cuda"):
                losses = model(images, targets)
                loss = sum(losses.values())
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(parameters, 10.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += loss.item()
            if step % 100 == 0:
                print(f"  epoch {epoch + 1}/{args.epochs}, step {step}/{len(loader)}, loss {loss.item():.3f}")
        elapsed = time.time() - started
        print(f"Epoch {epoch + 1}/{args.epochs}: mean loss {total_loss / len(loader):.3f}, {elapsed / 60:.1f} min")
        torch.save(
            {
                "model": model.state_dict(),
                "epoch": epoch + 1,
                "architecture": "fasterrcnn",
                "train_stats": stats,
                "excluded_brands": len(exclude_bases),
                "seed": args.seed,
            },
            args.output,
        )
        print(f"  checkpoint saved: {args.output}")

    print("Done.")


if __name__ == "__main__":
    main()
