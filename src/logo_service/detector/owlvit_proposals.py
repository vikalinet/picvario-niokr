"""Class-agnostic предложения регионов логотипов на основе OWL-ViT (Направление A, ступень 1).

OWL-ViT используется в text-prompted режиме с обобщённым запросом («a logo»):
он не знает конкретных брендов, а лишь предлагает участки кадра, похожие на
логотип. Экспериментально установлено, что абсолютные оценки модели на таком
запросе крайне малы (порядка 1e-3) и непригодны как порог уверенности, тогда
как ранжирование регионов корректно. Поэтому берём top-K предложений, а
решение о классе и итоговую оценку принимает ступень 2 (сопоставление с
галереей эталонов).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from PIL import Image
from transformers import OwlViTForObjectDetection, OwlViTProcessor

MODEL_ID = "google/owlvit-base-patch32"

DEFAULT_PROMPTS = LEGACY_PROMPTS = ("a logo", "a brand logo", "a company emblem")

WIDE_PROMPTS = (
    "a logo",
    "a brand logo",
    "a company emblem",
    "a trademark",
    "a photo of a logo",
    "a photo of a brand logo",
    "a close-up photo of a logo",
    "a cropped photo of a logo",
    "a logo on a product",
    "a logo on a sign",
    "a blurry photo of a logo",
    "a small logo in the corner",
)

ENSEMBLE_PROMPTS = False

# Верхний предел площади предложения относительно кадра и нижний предел стороны.
# Общие для всех детекторов первой ступени: сравнение детекторов должно
# отличаться детектором, а не фильтром размера. 0,6 — прежняя инженерная
# отсечка; поставляемая конфигурация задаёт 0,9 (см. config/presets.json).
DEFAULT_MAX_AREA_FRACTION = 0.6
DEFAULT_MIN_SIDE_FRACTION = 0.02


@dataclass
class Proposal:
    bbox: tuple[int, int, int, int]
    objectness: float


def _passes_size_filter(
    box_width: float,
    box_height: float,
    width: float,
    height: float,
    min_side_fraction: float,
    max_area_fraction: float,
) -> bool:
    """Отсекаем вырожденные и «рамки во весь кадр» — не меньше информации.

    Общая логика для всех детекторов первой ступени: чтобы сравнение между ними
    оставалось сравнением при прочих равных, а не различалось ещё и фильтром.
    """
    if box_width <= 0 or box_height <= 0:
        return False
    if box_width < width * min_side_fraction or box_height < height * min_side_fraction:
        return False
    return not (box_width * box_height) > (width * height * max_area_fraction)


class OwlVitProposer:
    def __init__(
        self,
        model_id: str = MODEL_ID,
        device: str | None = None,
        max_area_fraction: float = DEFAULT_MAX_AREA_FRACTION,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = OwlViTProcessor.from_pretrained(model_id)
        self.model = OwlViTForObjectDetection.from_pretrained(model_id).to(self.device).eval()  # type: ignore[arg-type]
        self.max_area_fraction = max_area_fraction

    @torch.no_grad()
    def _forward_ensembled(self, inputs) -> object:
        """Прогон с усреднением текстовых вложений в один запрос.

        Повторяет собственный проход модели с единственной заменой: вместо N
        независимых запросов подаётся один — среднее нормированных вложений,
        нормированное снова. Нормировка до усреднения обязательна, иначе
        формулировка с большей длиной вектора перевесила бы прочие, и
        усреднение выродилось бы в выбор одной из них.
        """
        query_embeds, feature_map, _ = self.model.image_text_embedder(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            attention_mask=inputs["attention_mask"],
        )
        batch, patches_h, patches_w, hidden = feature_map.shape
        image_feats = feature_map.reshape(batch, patches_h * patches_w, hidden)

        query_dim = query_embeds.shape[-1]
        normed = torch.nn.functional.normalize(query_embeds, dim=-1)
        ensemble = torch.nn.functional.normalize(normed.mean(dim=0), dim=-1)
        ensemble = ensemble.reshape(batch, 1, query_dim)

        logits, _ = self.model.class_predictor(image_feats, ensemble, None)
        boxes = self.model.box_predictor(image_feats, feature_map)

        from transformers.models.owlvit.modeling_owlvit import OwlViTObjectDetectionOutput

        return OwlViTObjectDetectionOutput(logits=logits, pred_boxes=boxes, image_embeds=feature_map)

    @torch.no_grad()
    def propose(
        self,
        image: Image.Image,
        top_k: int = 12,
        prompts: tuple[str, ...] = DEFAULT_PROMPTS,
        min_side_fraction: float = DEFAULT_MIN_SIDE_FRACTION,
        max_area_fraction: float | None = None,
        ensemble: bool | None = None,
    ) -> list[Proposal]:
        max_area_fraction = self.max_area_fraction if max_area_fraction is None else max_area_fraction
        inputs = self.processor(text=[list(prompts)], images=image, return_tensors="pt").to(self.device)
        use_ensemble = ENSEMBLE_PROMPTS if ensemble is None else ensemble
        outputs = self._forward_ensembled(inputs) if use_ensemble else self.model(**inputs)
        target_size = torch.tensor([image.size[::-1]], device=self.device)
        post_process = getattr(self.processor, "post_process_object_detection", None)
        if post_process is None:
            post_process = self.processor.post_process_grounded_object_detection
        result = post_process(
            outputs=outputs,  # type: ignore[arg-type]
            threshold=0.0,
            target_sizes=target_size,  # type: ignore[arg-type]
        )[0]

        width, height = image.size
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


def iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    ax1, ay1 = ax0 + aw, ay0 + ah
    bx1, by1 = bx0 + bw, by0 + bh
    inter_x0, inter_y0 = max(ax0, bx0), max(ay0, by0)
    inter_x1, inter_y1 = min(ax1, bx1), min(ay1, by1)
    inter_w, inter_h = max(0, inter_x1 - inter_x0), max(0, inter_y1 - inter_y0)
    intersection = inter_w * inter_h
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0


def _non_max_suppression(proposals: list[Proposal], iou_threshold: float) -> list[Proposal]:
    kept: list[Proposal] = []
    for proposal in proposals:
        if all(iou(proposal.bbox, other.bbox) < iou_threshold for other in kept):
            kept.append(proposal)
    return kept
