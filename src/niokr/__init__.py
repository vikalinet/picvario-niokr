"""Общие утилиты НИОКР: домены, статистика, форматирование чисел."""

from __future__ import annotations

from .domains import DOMAINS, Domain, all_domains, detect, from_experiment, get, known_metric

__all__ = [
    "DOMAINS",
    "Domain",
    "all_domains",
    "detect",
    "from_experiment",
    "get",
    "known_metric",
]
