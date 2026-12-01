"""Class-agnostic предложения регионов на основе OWLv2 (альтернатива ступени 1).

Причина появления. Измерено, что основная потеря конвейера приходится на мелкие
логотипы: при высоте объекта менее 32 пикселей полнота предложений составляет
0,418 против 0,874 на крупных. Установленная причина — разрешение входа:
OWL-ViT base-patch32 приводит кадр к 768x768 при патче 32 пикселя, то есть сетка
24x24, и логотип высотой 24 пикселя занимает менее одного патча.

OWLv2 base-patch16 использует вход 960x960 при патче 16 — сетка 60x60. Тот же
логотип занимает около 1,6 патча, то есть ограничение ослабляется без обработки
кадра плитками, которая обошлась бы в девяти-шестнадцатикратное время.

Существенное отличие в обработке изображения: OWL-ViT растягивает кадр до
квадрата, OWLv2 дополняет его до квадрата, сохраняя пропорции. Поэтому координаты
предложений возвращаются в системе дополненного изображения, и их требуется
привести к исходному кадру — иначе разметка сместится.

Лицензия модели — Apache-2.0, совместима с поставкой по схеме Enterprise.
"""

from __future__ import annotations

import torch
from PIL import Image
from transformers import Owlv2ForObjectDetection, Owlv2Processor

from logo_service.detector.owlvit_proposals import (
    DEFAULT_MAX_AREA_FRACTION,
    DEFAULT_MIN_SIDE_FRACTION,
    DEFAULT_PROMPTS,
    Proposal,
    _non_max_suppression,
    _passes_size_filter,
)

MODEL_ID = "google/owlv2-base-patch16-ensemble"


class Owlv2Proposer:
    def __init__(
        self,
        model_id: str = MODEL_ID,
        device: str | None = None,
        max_area_fraction: float = DEFAULT_MAX_AREA_FRACTION,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to(self.device).eval()  # type: ignore[arg-type]
        self.max_area_fraction = max_area_fraction

    @torch.no_grad()
    def propose(
        self,
        image: Image.Image,
        top_k: int = 12,
        prompts: tuple[str, ...] = DEFAULT_PROMPTS,
        min_side_fraction: float = DEFAULT_MIN_SIDE_FRACTION,
        max_area_fraction: float | None = None,
    ) -> list[Proposal]:
        max_area_fraction = self.max_area_fraction if max_area_fraction is None else max_area_fraction
        width, height = image.size
        inputs = self.processor(text=[list(prompts)], images=image, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)

        padded_side = max(width, height)
        target_size = torch.tensor([[padded_side, padded_side]], device=self.device)
        post_process = getattr(self.processor, "post_process_object_detection", None)
        if post_process is None:
            post_process = self.processor.post_process_grounded_object_detection
        result = post_process(
            outputs=outputs,
            threshold=0.0,
            target_sizes=target_size,  # type: ignore[arg-type]
        )[0]

        candidates: list[Proposal] = []
        for score, box in zip(result["scores"].tolist(), result["boxes"].tolist(), strict=True):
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
