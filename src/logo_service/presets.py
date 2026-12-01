"""Чтение и разбор пресетов порогов — поставляемого артефакта конфигурации.

Вынесено отдельно от pipeline намеренно: тот тянет за собой torch и веса
моделей, а разбор конфигурации нужен и сборке отчёта, и проверкам, где
полуторагигабайтные зависимости ни к чему.
"""

from __future__ import annotations

import json
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "presets.json"

FALLBACK = {
    "encoder": "clip",
    "default": "balanced",
    "presets": {
        "balanced": {"score_threshold": 0.80, "margin_threshold": 0.0, "top_k": 10},
    },
}


def load_presets() -> dict:
    """Пресеты порогов — поставляемый артефакт конфигурации (требование ТЗ, стр. 17)."""
    if not CONFIG_PATH.exists():
        return FALLBACK
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def resolve_preset(preset: dict, encoder: str) -> dict:
    """Пресет для выбранного кодировщика: общие поля плюс его пороги.

    Пороги хранятся по кодировщику, потому что величина отрыва — внутренняя
    настройка, и у разных моделей близости распределены по-разному: при отрыве
    0,05 CLIP даёт точность 42,7 %, а SigLIP 31,9 %. Общий набор порогов означал
    бы, что смена кодировщика молча сдвигает рабочую точку — отказа не будет,
    просто сервис станет работать не там, где его измеряли.

    Отсутствие порогов для кодировщика — ошибка, а не повод взять чужие: молча
    применённые настройки от другой модели и есть то, что этот механизм
    предотвращает.
    """
    by_encoder = preset.get("by_encoder")
    if by_encoder is None:
        return preset
    if encoder not in by_encoder:
        raise KeyError(
            f"Для кодировщика '{encoder}' пороги в пресете не заданы. "
            f"Есть: {', '.join(by_encoder)}. Пороги одной модели к другой не переносятся."
        )
    resolved = {key: value for key, value in preset.items() if key != "by_encoder"}
    resolved.update(by_encoder[encoder])
    return resolved
