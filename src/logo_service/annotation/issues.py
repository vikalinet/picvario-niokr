"""Актуальные проблемы набора: что не так, что делать, пример кадра.

Звено «анализ ошибок» самообучающейся системы (дорожная карта, А3) в виде,
понятном разметчику и руководителю: не таблица долей, а короткий список — по
каждой проблеме объяснение, конкретное действие и кадр, на котором её видно.
Пример нужен потому, что «пропускаются логотипы высотой до 2,5 % кадра»
понятно аналитику, а разметчику понятно, когда он видит такой логотип.

Проблемы и пороги — те же, что в отчёте для аналитика (report.py); здесь они
дополнены примером и упорядочены по важности.
"""

from __future__ import annotations

from collections import Counter

from logo_service.annotation.corrections import KIND_NAMES
from logo_service.annotation.dataset import Dataset
from logo_service.annotation.priority import next_to_annotate
from logo_service.annotation.report import (
    MIN_BIN_BOXES,
    MIN_EXAMPLES,
    MIN_FRAMES_FOR_CONCLUSIONS,
    MISSED_RATE_ALERT,
    SPURIOUS_PER_FRAME_ALERT,
    build_report,
    discrepancy_rows,
    percent,
    size_bin,
)

# Важность — для порядка в списке: что сильнее всего мешает модели, выше.
IMPORTANCE = {"missed_size": 5, "confusion": 4, "spurious": 3, "few_examples": 2, "rare_size": 1}


def _bbox(text: str) -> list[int]:
    return [int(v) for v in text.split()]


def _example(dataset: Dataset, key: str, bbox: list[int], caption: str) -> dict:
    return {"key": key, "имя": dataset.sources[key]["имя"], "bbox": bbox, "подпись": caption}


def _missed(dataset: Dataset, report: dict, rows: list[dict]) -> list[dict]:
    found = []
    for row in report["по_размеру"]:
        rate = row["доля_пропусков"]
        if rate is None or rate < MISSED_RATE_ALERT or row["рамок_в_разметке"] < MIN_BIN_BOXES:
            continue
        sample = next(
            (r for r in rows if r["род"] == KIND_NAMES["missed"] and r["размер"] == row["ступень"]), None
        )
        found.append(
            {
                "код": "missed_size",
                "проблема": f"Подсказки пропускают логотипы высотой {row['ступень']} кадра — "
                f"в {percent(rate)} случаев их дорисовывает разметчик.",
                "что_делать": "Добрать кадров с логотипами такого размера. При разметке увеличивать кадр "
                "(колесо мыши) и проверять углы и фон. Подсказки — в режиме «Полнота».",
                "сколько": row["по_роду"].get(KIND_NAMES["missed"], 0),
                "пример": _example(
                    dataset, sample["кадр"], _bbox(sample["рамка"]), "логотип, который пропустили"
                )
                if sample and sample["кадр"] in dataset.sources
                else None,
            }
        )
    return found


def _confusion(dataset: Dataset, report: dict, rows: list[dict]) -> list[dict]:
    found = []
    for pair in report["путаница"][:3]:
        sample = next(
            (
                r
                for r in rows
                if r["род"] == KIND_NAMES["mislabelled"]
                and r["бренд"] == pair["бренд"]
                and r["назван_как"] == pair["назван_как"]
            ),
            None,
        )
        found.append(
            {
                "код": "confusion",
                "проблема": f"«{pair['бренд']}» подсказка называет «{pair['назван_как']}».",
                "что_делать": "Добавить кадры обоих брендов, особенно где их легко спутать. "
                "Проверить в разделе «Названия», что каждый бренд подписан везде одинаково.",
                "сколько": pair["раз"],
                "пример": _example(
                    dataset, sample["кадр"], _bbox(sample["рамка"]), f"разметчик: {pair['бренд']}"
                )
                if sample and sample["кадр"] in dataset.sources
                else None,
            }
        )
    return found


def _spurious(dataset: Dataset, report: dict) -> list[dict]:
    noisy = [row for row in report["по_настройке"] if row["лишних_на_кадр"] >= SPURIOUS_PER_FRAME_ALERT]
    if not noisy:
        return []
    per_frame: Counter = Counter()
    sample: dict[str, list[int]] = {}
    for record in dataset.corrections.records:
        for item in record.get("discrepancies", []):
            if item["kind"] == "spurious" and record["key"] in dataset.sources:
                per_frame[record["key"]] += 1
                sample.setdefault(record["key"], item["bbox"])
    key = per_frame.most_common(1)[0][0] if per_frame else None
    worst = max(noisy, key=lambda row: row["лишних_на_кадр"])
    return [
        {
            "код": "spurious",
            "проблема": f"Много лишних подсказок: {str(worst['лишних_на_кадр']).replace('.', ',')} на кадр "
            f"({worst['детектор']}, режим «{worst['режим']}»).",
            "что_делать": "Удалять лишние рамки — каждая удалённая область пополняет трудные негативы, и "
            "лишнего станет меньше. Для кадров с крупными логотипами — режим подсказок «Точность».",
            "сколько": sum(per_frame.values()),
            "пример": _example(dataset, key, sample[key], f"лишних рамок на этом кадре: {per_frame[key]}")
            if key
            else None,
        }
    ]


def _few_examples(dataset: Dataset, report: dict) -> list[dict]:
    found = []
    for row in sorted((r for r in report["по_бренду"] if r["мало_примеров"]), key=lambda r: r["рамок"])[:3]:
        example = None
        for key in dataset.live():
            record = dataset.annotations.get(key)
            box = next((b for b in (record.boxes if record else []) if b.class_name == row["бренд"]), None)
            if box is not None and record is not None:
                example = _example(
                    dataset, key, [int(v) for v in box.envelope(record.width, record.height)], "уже размечено"
                )
                break
        found.append(
            {
                "код": "few_examples",
                "проблема": f"У бренда «{row['бренд']}» мало рамок: {row['рамок']} — "
                "по ним модель узнаёт его плохо.",
                "что_делать": f"Добрать кадров с «{row['бренд']}» до {MIN_EXAMPLES} рамок и больше — "
                "в разных условиях съёмки: крупно и мелко, на свету и в тени.",
                "сколько": row["рамок"],
                "пример": example,
            }
        )
    return found


def _rare_size(dataset: Dataset, report: dict) -> list[dict]:
    if not any(row["рамок_в_разметке"] for row in report["по_размеру"]):
        return []  # разметки ещё нет — «мало» сравнивать не с чем
    rare = [row for row in report["по_размеру"] if row["доля_в_наборе"] < row["доля_в_контрольной"] / 2]
    if not rare:
        return []
    labels = {row["ступень"] for row in rare}
    queue = next_to_annotate(dataset, limit=100)["кадры"]
    example = None
    for item in queue:
        sorting = dataset.autosort().get(item["key"], {})
        height = dataset.sources[item["key"]]["высота"]
        for area in sorting.get("области", []):
            if size_bin(area["bbox"][3] / height) in labels:
                example = _example(dataset, item["key"], area["bbox"], "похожая область нужного размера")
                break
        if example:
            break
    shares = "; ".join(
        f"{row['ступень']}: {percent(row['доля_в_наборе'])} против {percent(row['доля_в_контрольной'])}"
        for row in rare
    )
    return [
        {
            "код": "rare_size",
            "проблема": f"В наборе мало логотипов некоторых размеров ({shares} в реальной съёмке) — "
            "модель будет хуже работать на них.",
            "что_делать": "Разметить кадры из очереди «Что размечать следующим» — они уже отобраны с "
            "логотипами этих размеров — и добрать похожие при следующей загрузке.",
            "сколько": len(rare),
            "пример": example,
        }
    ]


def current_issues(dataset: Dataset) -> dict:
    """Актуальные проблемы по важности; у каждой — действие и пример кадра (если нашёлся)."""
    report = build_report(dataset)
    rows = discrepancy_rows(dataset)
    found = (
        _missed(dataset, report, rows)
        + _confusion(dataset, report, rows)
        + _spurious(dataset, report)
        + _few_examples(dataset, report)
        + _rare_size(dataset, report)
    )
    found.sort(key=lambda item: -IMPORTANCE[item["код"]])
    frames = report["итог"]["кадров"]
    return {
        "кадров_в_журнале": frames,
        "предварительно": frames < MIN_FRAMES_FOR_CONCLUSIONS,
        "проблемы": found,
    }


__all__ = ["IMPORTANCE", "current_issues"]
