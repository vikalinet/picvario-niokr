"""Правило оценки прежнего проекта: близость + уверенность, текст ≥ 0,06."""

from __future__ import annotations

TEXT_THRESHOLD = 0.06
OBJECTNESS_WEIGHT = 1.0


def apply_rule(predictions: list[dict], text_threshold: float = TEXT_THRESHOLD) -> list[dict]:
    return [
        {**p, "score": p["score"] + OBJECTNESS_WEIGHT * p["objectness"]}
        for p in predictions
        if p.get("text_score", 0.0) >= text_threshold
    ]
