"""Faster R-CNN с весами COCO и без дообучения на логотипах — контрольная строка.

Зачем нужна. В матрице есть дообученный Faster R-CNN, OWL-ViT/OWLv2 и сторонние
детекторы. Без этой строки нельзя ответить, что именно даёт дообучение на
QMUL: архитектура с объектностью COCO уже умеет предлагать «что-то объектное»,
и часть полноты может объясняться ею, а не обучением на логотипах.

Модель класс-агностична: рамки берутся по уверенности независимо от класса
COCO. Никакого отношения к брендам у неё нет, поэтому это честный ноль
обучения на логотипах.
"""

from __future__ import annotations

import torch
import torchvision
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights

from logo_service.detector.owlvit_proposals import Proposal, _non_max_suppression


class CocoFrcnnProposer:
    """Предложения из Faster R-CNN, обученного только на COCO."""

    def __init__(self, device: str | None = None) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        self.model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=weights)
        self.model = self.model.to(self.device).eval()

    @torch.no_grad()
    def propose(
        self,
        image: Image.Image,
        top_k: int = 12,
        prompts: tuple[str, ...] | None = None,
        min_side_fraction: float = 0.02,
        max_area_fraction: float = 0.6,
    ) -> list[Proposal]:
        tensor = TF.pil_to_tensor(image).float().div(255).to(self.device)
        outputs = self.model([tensor])[0]
        width, height = image.size
        candidates: list[Proposal] = []
        for score, box in zip(outputs["scores"].tolist(), outputs["boxes"].tolist(), strict=True):
            x0, y0, x1, y1 = box
            x0, y0 = max(0.0, x0), max(0.0, y0)
            x1, y1 = min(float(width), x1), min(float(height), y1)
            box_width, box_height = x1 - x0, y1 - y0
            if box_width <= 0 or box_height <= 0:
                continue
            if box_width < width * min_side_fraction or box_height < height * min_side_fraction:
                continue
            if (box_width * box_height) > (width * height * max_area_fraction):
                continue
            candidates.append(Proposal((int(x0), int(y0), int(box_width), int(box_height)), float(score)))
        candidates.sort(key=lambda p: p.objectness, reverse=True)
        return _non_max_suppression(candidates, iou_threshold=0.55)[:top_k]
