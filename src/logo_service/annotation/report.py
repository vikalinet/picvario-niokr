"""Отчёт для аналитика по журналу правок: где конвейер ошибается и каких кадров добрать.

Журнал правок (corrections.py) копит расхождения между подсказкой и тем, что
оставил разметчик. Сам по себе он — список событий; аналитику нужен ответ на
вопрос «что мешает модели и что с этим делать». Отчёт сводит журнал и разметку
по трём осям, по которым ошибки чинятся по-разному:

- **размер логотипа** — мелкие пропускаются чаще; лечится кадрами с мелкими
  логотипами, а не эталонами;
- **бренд** — мало примеров или путаница с похожим брендом; лечится кадрами и
  эталонами именно этого бренда;
- **настройка конвейера** (детектор, режим) — какая связка экономит больше
  ручного труда.

Рекомендации строятся правилами по этим сводкам, а не моделью: правило можно
проверить и оспорить, а рекомендация без объяснения аналитику бесполезна.
"""

from __future__ import annotations

import csv
import io
from collections import Counter, defaultdict

from logo_service.annotation.corrections import KIND_NAMES, KINDS
from logo_service.annotation.dataset import GENERIC_CLASS, HEIGHT_BINS, REFERENCE, Dataset

# Меньше стольких рамок у бренда — второй ступени не на чем учиться. Порог
# ориентировочный: от 10 примеров на класс начинают отсчёт малопримерные работы.
MIN_EXAMPLES = 10
# Ступень размера считается проблемной от такой доли пропусков…
MISSED_RATE_ALERT = 0.3
# …если в ней хватает рамок, чтобы доля что-то значила.
MIN_BIN_BOXES = 5
# Лишних рамок на кадр, после которых стоит смотреть режим «Точность».
SPURIOUS_PER_FRAME_ALERT = 2.0
HARDEST_FRAMES = 10
# Меньше стольких кадров в журнале — доли случайны, выводы предварительные.
MIN_FRAMES_FOR_CONCLUSIONS = 30


def percent(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.0f} %"


def decimal(value: float) -> str:
    return f"{value:g}".replace(".", ",")


def size_bin(height_share: float) -> str:
    for low, high, label in HEIGHT_BINS:
        if low <= height_share < high:
            return label
    return HEIGHT_BINS[-1][2]


def _annotated_boxes(dataset: Dataset) -> list[tuple[str, str, str]]:
    """Все рамки итоговой разметки: (кадр, бренд, ступень размера)."""
    boxes = []
    for key in dataset.live():
        record = dataset.annotations.get(key)
        if record is None or record.status != "annotated":
            continue
        for box in record.boxes:
            height = box.envelope(record.width, record.height)[3] / record.height
            boxes.append((key, box.class_name, size_bin(height)))
    return boxes


def discrepancy_rows(dataset: Dataset) -> list[dict]:
    """Расхождения журнала по одному на строку — для таблицы и выгрузки в CSV."""
    rows = []
    for record in dataset.corrections.records:
        setup = record.get("setup", {})
        for item in record.get("discrepancies", []):
            bbox = item.get("bbox") or [0, 0, 0, 0]
            rows.append(
                {
                    "кадр": record["key"],
                    "время": record["at"],
                    "род": KIND_NAMES.get(item["kind"], item["kind"]),
                    "бренд": item.get("class_name", ""),
                    "назван_как": item.get("predicted", ""),
                    "размер": size_bin(bbox[3] / record["height"]) if record.get("height") else "",
                    "доля_высоты": round(bbox[3] / record["height"], 4) if record.get("height") else None,
                    "перекрытие_или_отрыв": item.get("iou"),
                    "уверенность_подсказки": item.get("objectness"),
                    "рамка": " ".join(str(v) for v in bbox),
                    "детектор": setup.get("detector", ""),
                    "режим": setup.get("preset", ""),
                }
            )
    return rows


def _by_size(rows: list[dict], boxes: list[tuple[str, str, str]]) -> list[dict]:
    totals = Counter(size for _, _, size in boxes)
    kinds: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        kinds[row["размер"]][row["род"]] += 1
    our_shares = [totals[label] / len(boxes) if boxes else 0.0 for _, _, label in HEIGHT_BINS]
    reference_shares: list[float] = list(REFERENCE["доли"])  # type: ignore[call-overload]
    result = []
    for (_, _, label), ours, reference in zip(HEIGHT_BINS, our_shares, reference_shares, strict=True):
        missed = kinds[label][KIND_NAMES["missed"]]
        result.append(
            {
                "ступень": label,
                "рамок_в_разметке": totals[label],
                "доля_в_наборе": round(ours, 3),
                "доля_в_контрольной": reference,
                "по_роду": dict(kinds[label]),
                "доля_пропусков": round(missed / totals[label], 3) if totals[label] else None,
            }
        )
    return result


def _by_brand(rows: list[dict], boxes: list[tuple[str, str, str]]) -> list[dict]:
    totals = Counter(brand for _, brand, _ in boxes if brand and brand != GENERIC_CLASS)
    errors: dict[str, Counter] = defaultdict(Counter)
    for row in rows:
        if row["бренд"]:
            errors[row["бренд"]][row["род"]] += 1
    result: list[dict] = []
    for brand in sorted(set(totals) | set(errors)):
        count = totals[brand]
        wrong = sum(errors[brand].values())
        result.append(
            {
                "бренд": brand,
                "рамок": count,
                "ошибок": wrong,
                "по_роду": dict(errors[brand]),
                "доля_ошибок": round(wrong / count, 3) if count else None,
                "мало_примеров": count < MIN_EXAMPLES,
            }
        )
    result.sort(key=lambda item: (-(item["доля_ошибок"] or 0), item["рамок"]))
    return result


def _by_setup(records: list[dict]) -> list[dict]:
    groups: dict[tuple[str, str], dict] = {}
    for record in records:
        setup = record.get("setup", {})
        key = (setup.get("detector", "?"), setup.get("preset", "?"))
        group = groups.setdefault(key, {"кадров": 0, "подсказано": 0, "итог": 0, "принято": 0, "лишних": 0})
        counts = record.get("counts", {})
        group["кадров"] += 1
        group["подсказано"] += record.get("suggested", 0)
        group["итог"] += record.get("confirmed", 0)
        group["принято"] += max(
            0, record.get("confirmed", 0) - counts.get("missed", 0) - counts.get("imprecise", 0)
        )
        group["лишних"] += counts.get("spurious", 0)
    return [
        {
            "детектор": detector,
            "режим": preset,
            **group,
            "доля_без_правки": round(group["принято"] / group["итог"], 3) if group["итог"] else None,
            "лишних_на_кадр": round(group["лишних"] / group["кадров"], 2),
        }
        for (detector, preset), group in sorted(groups.items())
    ]


def _hardest(records: list[dict]) -> list[dict]:
    """Кадры с наибольшим числом расхождений. Повторные заходы суммируются:
    возвращение к кадру само говорит о его трудности (см. CorrectionLog)."""
    errors: Counter = Counter()
    visits: Counter = Counter()
    for record in records:
        errors[record["key"]] += sum(record.get("counts", {}).values())
        visits[record["key"]] += 1
    return [
        {"кадр": key, "расхождений": count, "заходов": visits[key]}
        for key, count in errors.most_common(HARDEST_FRAMES)
        if count
    ]


def _size_advice(rows: list[dict]) -> list[str]:
    advice = []
    for row in rows:
        rate = row["доля_пропусков"]
        if rate is not None and rate >= MISSED_RATE_ALERT and row["рамок_в_разметке"] >= MIN_BIN_BOXES:
            advice.append(
                f"Логотипы высотой {row['ступень']} кадра пропускаются в {percent(rate)} случаев — "
                "добрать кадров с логотипами такого размера."
            )
        if row["доля_в_наборе"] < row["доля_в_контрольной"] / 2:
            advice.append(
                f"Логотипов высотой {row['ступень']} в наборе {percent(row['доля_в_наборе'])} против "
                f"{percent(row['доля_в_контрольной'])} в контрольной выборке — набор смещён, добрать такие."
            )
    return advice


def _brand_advice(report: dict) -> list[str]:
    advice = []
    few = sorted((row for row in report["по_бренду"] if row["мало_примеров"]), key=lambda r: r["рамок"])
    if few:
        names = ", ".join(f"{row['бренд']} ({row['рамок']})" for row in few)
        advice.append(f"Меньше {MIN_EXAMPLES} рамок у брендов: {names} — добрать кадров с ними.")
    for pair in report["путаница"][:3]:
        advice.append(
            f"«{pair['бренд']}» называется «{pair['назван_как']}» ({pair['раз']} раз) — добавить эталоны "
            "обоих брендов и кадры, где они различимы."
        )
    return advice


def _setup_advice(rows: list[dict]) -> list[str]:
    return [
        f"{row['детектор']}, режим «{row['режим']}»: {decimal(row['лишних_на_кадр'])} лишних рамок "
        "на кадр — отвергнутые области пополняют трудные негативы; для разметки можно попробовать «Точность»."
        for row in rows
        if row["лишних_на_кадр"] >= SPURIOUS_PER_FRAME_ALERT
    ]


def _recommendations(report: dict) -> list[str]:
    frames = report["итог"]["кадров"]
    if not frames:
        return ["Журнал пуст: размечайте с подсказками — без них сравнивать не с чем."]
    issues = (
        _size_advice(report["по_размеру"]) + _brand_advice(report) + _setup_advice(report["по_настройке"])
    )
    if not issues:
        issues = ["Явных перекосов нет — продолжать разметку и повторить отчёт после следующей партии."]
    if frames < MIN_FRAMES_FOR_CONCLUSIONS:
        issues.insert(
            0,
            f"В журнале {frames} кадров — доли ниже предварительные, "
            f"надёжнее после {MIN_FRAMES_FOR_CONCLUSIONS}.",
        )
    return issues


def build_report(dataset: Dataset) -> dict:
    records = dataset.corrections.records
    rows = discrepancy_rows(dataset)
    boxes = _annotated_boxes(dataset)
    confusions = Counter(
        (row["бренд"], row["назван_как"]) for row in rows if row["род"] == KIND_NAMES["mislabelled"]
    )
    report = {
        "итог": {
            **dataset.automation(),
            "по_роду": {KIND_NAMES[k]: 0 for k in KINDS} | dict(Counter(row["род"] for row in rows)),
        },
        "по_размеру": _by_size(rows, boxes),
        "по_бренду": _by_brand(rows, boxes),
        "путаница": [
            {"бренд": brand, "назван_как": predicted, "раз": count}
            for (brand, predicted), count in confusions.most_common()
        ],
        "по_настройке": _by_setup(records),
        "трудные_кадры": _hardest(records),
    }
    report["рекомендации"] = _recommendations(report)
    return report


def to_csv(rows: list[dict]) -> str:
    buffer = io.StringIO()
    if rows:
        writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    # BOM — чтобы Excel открыл кириллицу без мастера импорта.
    return "﻿" + buffer.getvalue()


def to_markdown(report: dict) -> str:
    total = report["итог"]
    lines = [
        "# Отчёт по журналу правок",
        "",
        f"Кадров с подсказкой: {total['кадров']}; подсказано областей: {total['подсказано']}; "
        f"в итоговой разметке: {total['в_итоговой_разметке']}; "
        f"принято без правки: {percent(total['доля_без_правки'])}.",
        "",
        "## Рекомендации",
        "",
        *[f"- {item}" for item in report["рекомендации"]],
        "",
        "## Ошибки по роду",
        "",
        *[f"- {kind}: {count}" for kind, count in total["по_роду"].items()],
        "",
        "## По размеру логотипа (доля высоты кадра)",
        "",
        "| Ступень | Рамок | Доля в наборе | В контрольной | Доля пропусков |",
        "|---|---|---|---|---|",
        *[
            f"| {r['ступень']} | {r['рамок_в_разметке']} | {percent(r['доля_в_наборе'])} | "
            f"{percent(r['доля_в_контрольной'])} | {percent(r['доля_пропусков'])} |"
            for r in report["по_размеру"]
        ],
        "",
        "## По бренду",
        "",
        "| Бренд | Рамок | Ошибок | Доля ошибок | Мало примеров |",
        "|---|---|---|---|---|",
        *[
            f"| {r['бренд']} | {r['рамок']} | {r['ошибок']} | {percent(r['доля_ошибок'])} | "
            f"{'да' if r['мало_примеров'] else ''} |"
            for r in report["по_бренду"]
        ],
        "",
        "## По настройке конвейера",
        "",
        "| Детектор | Режим | Кадров | Без правки | Лишних на кадр |",
        "|---|---|---|---|---|",
        *[
            f"| {r['детектор']} | {r['режим']} | {r['кадров']} | {percent(r['доля_без_правки'])} | "
            f"{decimal(r['лишних_на_кадр'])} |"
            for r in report["по_настройке"]
        ],
        "",
        "## Трудные кадры",
        "",
        *[
            f"- {r['кадр']}: расхождений {r['расхождений']}, заходов {r['заходов']}"
            for r in report["трудные_кадры"]
        ],
        "",
    ]
    return "\n".join(lines)


__all__ = ["build_report", "discrepancy_rows", "to_csv", "to_markdown"]
