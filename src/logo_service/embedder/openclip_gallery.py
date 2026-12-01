"""Кодировщики через библиотеку open_clip: OpenCLIP и MobileCLIP.

Зачем отдельный адаптер. CLIP и SigLIP грузятся через transformers, а модели
OpenCLIP и MobileCLIP живут в open_clip и имеют другой интерфейс
(`encode_image` / `encode_text` вместо `get_image_features`). Галерея и логика
сопоставления у нас общие, поэтому адаптер наследует `ClipGallery` и меняет
только загрузку и кодирование.

Строка модели: `openclip:<model>:<pretrained>` или
`mobileclip:<model>:<pretrained>`, например
`openclip:ViT-L-14:laion2b_s32b_b82k`, `mobileclip:MobileCLIP-S1:datacompdr`.
"""

from __future__ import annotations

import torch
from PIL import Image

from logo_service.embedder.clip_gallery import DEGRADED_MAX_HEIGHT, ClipGallery


class OpenClipGallery(ClipGallery):
    """Галерея на open_clip; интерфейс совпадает с ClipGallery."""

    def __init__(self, spec: str, device: str | None = None, pad_to_square: bool = False) -> None:
        import open_clip

        kind, _, rest = spec.partition(":")
        model_name, _, pretrained = rest.partition(":")
        if not model_name:
            raise ValueError(f"ожидалось openclip:<model>:<pretrained>, получено {spec!r}")

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_id = spec
        self.pads_text_to_max = False
        self.pad_to_square = pad_to_square
        self.image_only = False
        self.degraded_max_height = DEGRADED_MAX_HEIGHT
        self.entries = {}
        self._logo_direction = None
        self._background_bank = None
        self.text_prototypes = {}
        self.text_weight = 0.0
        self.kind = kind

        self.model = None
        self.preprocess = None
        self.tokenizer = None
        try:
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                model_name, pretrained=pretrained
            )
            self.tokenizer = open_clip.get_tokenizer(model_name)
        except Exception:
            if kind != "mobileclip":
                raise
            for candidate_name, candidate_pretrained in open_clip.list_pretrained():
                if not candidate_name.startswith("MobileCLIP"):
                    continue
                try:
                    self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                        candidate_name, pretrained=candidate_pretrained
                    )
                    self.tokenizer = open_clip.get_tokenizer(candidate_name)
                    print(
                        f"[openclip] {model_name}/{pretrained} недоступен, "
                        f"взят {candidate_name}/{candidate_pretrained}"
                    )
                    break
                except Exception:
                    continue
            if self.model is None:
                raise
        self.model = self.model.to(self.device).eval()

    @torch.no_grad()
    def embed(self, images: list[Image.Image]) -> torch.Tensor:
        from logo_service.embedder.clip_gallery import EMBED_BATCH

        chunks = []
        for start in range(0, len(images), EMBED_BATCH):
            batch = images[start : start + EMBED_BATCH]
            tensors = torch.stack([self.preprocess(image.convert("RGB")) for image in batch]).to(self.device)
            features = self.model.encode_image(tensors)
            chunks.append(torch.nn.functional.normalize(features, dim=-1))
        if not chunks:
            return torch.zeros((0, 1), device=self.device)
        return torch.cat(chunks)

    @torch.no_grad()
    def embed_text(self, texts: list[str]) -> torch.Tensor:
        tokens = self.tokenizer(texts).to(self.device)
        features = self.model.encode_text(tokens)
        return torch.nn.functional.normalize(features, dim=-1)


__all__ = ["OpenClipGallery"]
