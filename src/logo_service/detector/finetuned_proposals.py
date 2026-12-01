"""Первая ступень на дообученном детекторе (обучение — scripts/finetune_detector.py).

Детектор обучен **класс-агностично**: все бренды обучающего набора сведены в один
класс «логотип». Это принципиально для сохранения открытой постановки. Различение
брендов остаётся за второй ступенью, поэтому регистрация нового бренда по-прежнему
сводится к добавлению эталонов в галерею и не требует переобучения — то есть
требование ТЗ по оперативности ввода класса не нарушается.

Причина появления: измерено, что OWL-ViT теряет объекты тем чаще, чем они мельче
(полнота 0,418 при высоте менее 32 пикселей против 0,874 на крупных). Причина —
разрешение: вход 768x768 при патче 32 даёт сетку 24x24, и мелкий логотип занимает
менее одного патча. Применяемые здесь архитектуры используют пирамиду признаков с
уровнями высокого разрешения, где это ограничение не возникает.

Лицензия torchvision — BSD-3-Clause, совместима с поставкой по схеме Enterprise.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torchvision
from PIL import Image
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF

from logo_service.detector.owlvit_proposals import (
    DEFAULT_MAX_AREA_FRACTION,
    DEFAULT_MIN_SIDE_FRACTION,
    Proposal,
    _non_max_suppression,
    _passes_size_filter,
)

NUM_CLASSES = 2
DEFAULT_WEIGHTS = Path(__file__).resolve().parents[3] / "models" / "stage1.pt"


def build_model(architecture: str) -> torch.nn.Module:
    """Архитектура без предобученных весов: они приходят из контрольной точки."""
    if architecture == "fasterrcnn":
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
        return model
    if architecture == "retinanet":
        return torchvision.models.detection.retinanet_resnet50_fpn_v2(
            weights=None, weights_backbone=None, num_classes=NUM_CLASSES
        )
    if architecture == "fcos":
        return torchvision.models.detection.fcos_resnet50_fpn(
            weights=None, weights_backbone=None, num_classes=NUM_CLASSES
        )
    raise ValueError(f"Неизвестная архитектура: {architecture}")


class FinetunedProposer:
    def __init__(
        self,
        weights: Path | str = DEFAULT_WEIGHTS,
        device: str | None = None,
        max_area_fraction: float = DEFAULT_MAX_AREA_FRACTION,
    ) -> None:
        path = Path(weights)
        if not path.exists():
            raise FileNotFoundError(
                f"Не найдены веса первой ступени: {path}\n"
                "Обучите их scripts/finetune_detector.py и положите "
                "полученный stage1.pt по этому пути (или задайте LOGO_STAGE1_WEIGHTS)."
            )
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.architecture = checkpoint.get("architecture", "fasterrcnn")
        self.epoch = checkpoint.get("epoch")
        self.model = build_model(self.architecture)
        self.model.load_state_dict(checkpoint["model"])
        self.model.to(self.device).eval()
        self.max_area_fraction = max_area_fraction

    @torch.no_grad()
    def propose(
        self,
        image: Image.Image,
        top_k: int = 12,
        prompts: tuple[str, ...] = (),
        min_side_fraction: float = DEFAULT_MIN_SIDE_FRACTION,
        max_area_fraction: float | None = None,
    ) -> list[Proposal]:
        max_area_fraction = self.max_area_fraction if max_area_fraction is None else max_area_fraction
        width, height = image.size
        tensor = TF.to_tensor(image.convert("RGB")).to(self.device)
        output = self.model([tensor])[0]

        candidates: list[Proposal] = []
        for score, box in zip(output["scores"].tolist(), output["boxes"].tolist(), strict=True):
            x0, y0, x1, y1 = box
            x0, y0 = max(0.0, x0), max(0.0, y0)
            x1, y1 = min(float(width), x1), min(float(height), y1)
            box_width, box_height = x1 - x0, y1 - y0
            if not _passes_size_filter(
                box_width, box_height, width, height, min_side_fraction, max_area_fraction
            ):
                continue
            candidates.append(Proposal((int(x0), int(y0), int(box_width), int(box_height)), float(score)))

        candidates.sort(key=lambda p: p.objectness, reverse=True)
        return _non_max_suppression(candidates, iou_threshold=0.55)[:top_k]
