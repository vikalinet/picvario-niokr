"""Чистые помощники L11: разбор имён OSLD, отбор брендов и bootstrap разницы mAP.

Вынесены отдельно от `eval_gallery_scale.py`, чтобы проверяться без torch.
"""

from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from pathlib import Path

from logo_service.metrics import mean_ap


def parse_logo_brand(filename: str) -> str:
    """`adidas-3.jpg` -> `adidas`: имя бренда может содержать дефисы, режем последний."""
    return Path(filename).stem.rsplit("-", 1)[0]


def select_distractor_brands(all_brands: list[str], exclude: set[str], count: int, seed: int) -> list[str]:
    """Детерминированная вложенная подвыборка: при росте count состав не меняется."""
    pool = [brand for brand in all_brands if brand not in exclude]
    pool.sort(key=lambda brand: hashlib.md5(f"{seed}:{brand}".encode("utf-8")).hexdigest())
    return pool[:count]


def bootstrap_difference(
    first: list[dict],
    second: list[dict],
    truth: dict[str, list[dict]],
    samples: int = 1000,
    seed: int = 7,
) -> dict:
    """Интервал разницы mAP (второй минус первый) с ресэмплингом кадров."""
    by_file_first: dict[str, list[dict]] = defaultdict(list)
    by_file_second: dict[str, list[dict]] = defaultdict(list)
    for row in first:
        by_file_first[row["file"]].append(row)
    for row in second:
        by_file_second[row["file"]].append(row)
    names = sorted(truth)
    generator = random.Random(seed)
    deltas = []
    for _ in range(samples):
        chosen = [generator.choice(names) for _ in names]
        truth_sample: dict[str, list[dict]] = {}
        rows_first: list[dict] = []
        rows_second: list[dict] = []
        for index, name in enumerate(chosen):
            alias = f"{name}#{index}"
            truth_sample[alias] = truth[name]
            rows_first.extend({**row, "file": alias} for row in by_file_first[name])
            rows_second.extend({**row, "file": alias} for row in by_file_second[name])
        deltas.append(
            mean_ap(rows_second, truth_sample, 0.5, "voc") - mean_ap(rows_first, truth_sample, 0.5, "voc")
        )
    deltas.sort()
    return {
        "samples": samples,
        "mean": round(sum(deltas) / len(deltas), 4),
        "p2_5": round(deltas[int(0.025 * len(deltas))], 4),
        "p97_5": round(deltas[int(0.975 * len(deltas))], 4),
        "share_better": round(sum(1 for value in deltas if value > 0) / len(deltas), 3),
    }
