"""Паспорт моделей для истории проверок: какой моделью что считалось, версия
весов и на чём они дообучены.

Снимок пишется вместе с загрузкой (check_batches.models) и потом не
пересчитывается: веса заменят, а история должна помнить, с чем получены её
результаты. Версию и «дообучено на» берём из models/registry.json по имени
файла весов; хеш файла — чтобы отличить две разные версии под одним именем.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from logo_service import pipeline as pipeline_module
from logo_service.detector.owlv2_proposals import MODEL_ID as OWLV2_MODEL_ID
from logo_service.detector.owlvit_proposals import MODEL_ID as OWLVIT_MODEL_ID
from logo_service.embedder.clip_gallery import ENCODERS

if TYPE_CHECKING:
    from logo_service.pipeline import LogoPipeline

REGISTRY_PATH = Path(__file__).resolve().parents[2] / "models" / "registry.json"

# Базовые модели, которые не дообучались: HuggingFace-идентификатор — и есть версия.
_BASE_MODELS = {
    "owlvit": ("OWL-ViT", OWLVIT_MODEL_ID),
    "owlv2": ("OWLv2", OWLV2_MODEL_ID),
}


def _registry() -> dict[str, Any]:
    try:
        return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def _short_hash(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()[:12]


_hash_cache: dict[tuple[str, float], str | None] = {}


def _cached_hash(path: Path) -> str | None:
    # Веса — сотни мегабайт: хеш считаем один раз на версию файла (путь + время).
    try:
        key = (str(path), path.stat().st_mtime)
    except OSError:
        return None
    if key not in _hash_cache:
        _hash_cache[key] = _short_hash(path)
    return _hash_cache[key]


def _finetuned_component(weights: Path, registry: dict[str, Any]) -> dict[str, Any]:
    passport = registry.get(weights.name, {})
    return {
        "name": "Faster R-CNN (дообученный)",
        "model": passport.get("архитектура", "Faster R-CNN"),
        "version": passport.get("версия", weights.name),
        "trained_on": passport.get("дообучено_на", "не указано в models/registry.json"),
        "file": weights.name,
        "sha256": _cached_hash(weights),
        "file_date": (
            datetime.fromtimestamp(weights.stat().st_mtime, UTC).date().isoformat()
            if weights.is_file()
            else None
        ),
    }


def _base_component(key: str) -> dict[str, Any]:
    name, model_id = _BASE_MODELS[key]
    return {
        "name": name,
        "model": model_id,
        "version": model_id,
        "trained_on": "не дообучался (предобучен Google, поиск по тексту)",
    }


def _stage1(detector: str, registry: dict[str, Any]) -> list[dict[str, Any]]:
    if detector in _BASE_MODELS:
        return [_base_component(detector)]
    finetuned = _finetuned_component(pipeline_module.STAGE1_WEIGHTS, registry)
    if detector == "finetuned":
        return [finetuned]
    if detector == "ensemble":
        return [_base_component("owlvit"), finetuned]
    return [{"name": detector, "model": detector, "version": detector, "trained_on": "не указано"}]


def _stage2(encoder: str, registry: dict[str, Any]) -> dict[str, Any]:
    known = pipeline_module.ENCODER_INFO.get(encoder)
    if known is not None:
        model_id = ENCODERS.get(encoder, encoder)
        return {
            "name": known["название"],
            "model": model_id,
            "version": model_id,
            "trained_on": "не дообучался (предобучен, сравнение вырезов с эталонами галереи)",
        }
    # Кодировщик задан путём к своим весам (LOGO_ENCODER) — паспорт по имени папки.
    path = Path(encoder)
    passport = registry.get(path.name, {})
    return {
        "name": "SigLIP (дообученный)" if "siglip" in encoder.lower() else path.name,
        "model": passport.get("архитектура", encoder),
        "version": passport.get("версия", path.name),
        "trained_on": passport.get("дообучено_на", "не указано в models/registry.json"),
        "file": path.name,
    }


def describe_models(pipeline: LogoPipeline) -> dict[str, Any]:
    """Что сейчас считает: первая ступень (поиск областей), вторая (сравнение с
    эталонами) и режим порогов."""
    registry = _registry()
    config = getattr(pipeline, "config", None) or {}
    preset = config.get("presets", {}).get(pipeline.preset_name, {})
    return {
        "stage1": _stage1(pipeline.detector_name, registry),
        "stage2": _stage2(pipeline.encoder_name, registry),
        "preset": {"key": pipeline.preset_name, "name": preset.get("название", pipeline.preset_name)},
    }
