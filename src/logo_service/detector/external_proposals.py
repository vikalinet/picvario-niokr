"""Сторонние открытые детекторы: Grounding DINO и YOLO-World.

Нужны не как рабочая схема, а как внешняя точка сравнения: насколько
дообученный Faster R-CNN и OWLv2 отличаются от готовых решений, которые никто
не адаптировал под логотипы. Поэтому оба детектора получают один и тот же
текстовый запрос «logo» и отдают предложения в той же форме, что и остальные
первая ступени.

Обе модели работают по открытому словарю, то есть не требуют обучения на
брендах зачёта — это честное сравнение с нашим `detector_new`.

Лицензии: Grounding DINO — Apache-2.0; YOLO-World — AGPL-3.0 (проверить
совместимость с поставкой до включения в отчёт как рекомендации).
"""

from __future__ import annotations

import torch
from PIL import Image

from logo_service.detector.owlvit_proposals import Proposal, _non_max_suppression

GROUNDING_DINO_ID = "IDEA-Research/grounding-dino-tiny"
YOLO_WORLD_WEIGHTS = "yolov8s-worldv2.pt"
GROUNDING_PROMPT = "logo. brand logo. company emblem."
YOLO_CLASSES = ["logo"]


class GroundingDinoProposer:
    """Zero-shot детектор Grounding DINO через transformers."""

    def __init__(
        self,
        model_id: str = GROUNDING_DINO_ID,
        device: str | None = None,
        box_threshold: float = 0.15,
        text_threshold: float = 0.15,
    ) -> None:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(self.device).eval()  # type: ignore[arg-type]
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold

    @torch.no_grad()
    def propose(
        self,
        image: Image.Image,
        top_k: int = 12,
        prompts: tuple[str, ...] | None = None,
        min_side_fraction: float = 0.02,
        max_area_fraction: float = 0.6,
    ) -> list[Proposal]:
        text = GROUNDING_PROMPT if prompts is None else ". ".join(prompts) + "."
        inputs = self.processor(images=image, text=text, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        try:
            result = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=[image.size[::-1]],
            )[0]
        except TypeError:
            result = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=self.box_threshold,
                text_threshold=self.text_threshold,
                target_sizes=[image.size[::-1]],
            )[0]
        return _to_proposals(result, image, top_k, min_side_fraction, max_area_fraction)


class YoloWorldProposer:
    """Zero-shot детектор YOLO-World; требует пакет ultralytics."""

    def __init__(
        self,
        weights: str = YOLO_WORLD_WEIGHTS,
        device: str | None = None,
        conf: float = 0.01,
        imgsz: int = 1280,
    ) -> None:
        from ultralytics import YOLOWorld

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = YOLOWorld(weights)
        self.model.set_classes(YOLO_CLASSES)
        self.conf = conf
        self.imgsz = imgsz

    @torch.no_grad()
    def propose(
        self,
        image: Image.Image,
        top_k: int = 12,
        prompts: tuple[str, ...] | None = None,
        min_side_fraction: float = 0.02,
        max_area_fraction: float = 0.6,
    ) -> list[Proposal]:
        if prompts is not None:
            self.model.set_classes([phrase.rsplit(" ", 1)[-1] for phrase in prompts])
        predicted = self.model.predict(
            source=image, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False
        )[0]
        boxes = predicted.boxes
        if boxes is None or len(boxes) == 0:
            return []
        result = {
            "boxes": boxes.xyxy.cpu(),
            "scores": boxes.conf.cpu(),
        }
        return _to_proposals(result, image, top_k, min_side_fraction, max_area_fraction)


def _to_proposals(
    result: dict,
    image: Image.Image,
    top_k: int,
    min_side_fraction: float,
    max_area_fraction: float,
) -> list[Proposal]:
    """Приводит выход стороннего детектора к общей форме Proposal."""
    width, height = image.size
    candidates: list[Proposal] = []
    for score, box in zip(result["scores"].tolist(), result["boxes"].tolist(), strict=True):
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
