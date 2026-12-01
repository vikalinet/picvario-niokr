"""Реестр прогонов L00–L20 и F00–F14 для приложения НТО.

Источники: experiments/registry.json, summary.json, facts/*.yaml. Скрипт не
считает метрики — только собирает статус и место отражения, чтобы читатель
видел, что прогоняли и чего в отчёте нет.

    python scripts/report/make_run_registry.py
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
REGISTRY = ROOT / "experiments" / "registry.json"
FACTS = ROOT / "facts"
OUT = ROOT / "docs" / "report" / "_generated" / "RUN_REGISTRY.md"

NOTES = {
    "L01": "основная серия — сид 7; повторы 8/9 частично",
    "L06": "внешние наборы; абсолютные значения не сравнивать с QMUL",
    "L07": "не выполнялся: бюджет данных, нужны дни обучения",
    "L08": "FPR и скорость; часть точек на контроле",
    "L11": "галерея 10 тыс./100 тыс. — проекция по скорости",
    "L12": "синтетика, не полевые данные",
    "L16": "синтетика ЮАР",
    "L17": "африканские бренды LogoDet",
    "L19": "WBF и альтернативы слияния",
    "L20": "правило оценки и порядок слияния",
    "F01": "один сид; интервалы по людям",
    "F02": "один сид; общий порог",
    "F04": "M0/M1 на CPU, M2 на A10",
    "F05": "один сид",
    "F06": "галереи 10 тыс./100 тыс. — проекция",
    "F07": "качество измерено; скорость int8 не измерялась",
    "F08": "заблокирован: нет видео и правового основания",
    "F09": "блюр лица делает верификацию нерешаемой",
    "F10": "не выполнялся: нет весов M5–M7 и лицензий",
    "F11": "аугментация кропа, не реальные условия",
    "F12": "прокси проблемных пар, не метрика равномерности",
    "F14": "TAR/FMR по подгруппам, поправка Холма",
}

MANUAL_SECTIONS = {
    "L07": "5",
    "F05": "4.3",
    "F07": "4.3",
    "F08": "4.3, 5",
    "F10": "5",
}

TITLES = {
    "L00": "smoke-проверка",
    "L01": "знакомые и новые бренды",
    "L02": "число эталонов",
    "L03": "перенос кодировщика",
    "L04": "текстовый сигнал",
    "L05": "детектор против кодировщика",
    "L06": "внешние наборы",
    "L07": "бюджет данных",
    "L08": "FPR и скорость",
    "L09": "отрицательные результаты",
    "L11": "масштаб галереи",
    "L12": "синтетика ЮАР",
    "L13": "внешние кодировщики",
    "L14": "внешние детекторы",
    "L15": "мультимодальный поиск",
    "L16": "матрица детекторов ЮАР",
    "L17": "африканские бренды LogoDet",
    "L18": "крупные кодировщики",
    "L19": "слияние детекторов",
    "L20": "правило слияния",
    "F00": "smoke-проверка лиц",
    "F01": "целевой TAR",
    "F02": "разрыв по подгруппам",
    "F03": "калибровка порога",
    "F04": "перенос на RFW",
    "F05": "кривая снимков",
    "F06": "каскад и галерея",
    "F07": "квантизация int8",
    "F08": "видео и трекинг",
    "F09": "приватность и блюр",
    "F10": "новые бэкбоны",
    "F11": "аугментация освещения",
    "F12": "согласие моделей",
    "F13": "дообучение с учётом групп",
    "F14": "TAR/FMR по подгруппам",
}

EXTRA = [
    {
        "id": "F13",
        "domain": "faces",
        "slug": "group_aware_training",
        "status": "не создан",
        "sections": "5",
        "note": "зарезервирован под дообучение с учётом групп; не выполнялся",
        "summary": False,
    }
]


def fact_sections() -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for path in sorted(FACTS.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or []
        for fact in data:
            source = str(fact.get("source", ""))
            match = re.search(r"experiments/(?:logos|faces)/([LF]\d{2})", source)
            if not match:
                continue
            result.setdefault(match.group(1), set()).update(fact.get("report_sections") or [])
    return result


def sections_text(sections: set[str]) -> str:
    if not sections:
        return "—"
    return ", ".join(sorted(sections))


def main() -> int:
    registry = json.loads(REGISTRY.read_text(encoding="utf-8"))
    sections = fact_sections()
    rows = []
    for item in registry["experiments"]:
        exp_id = item["id"]
        spec = ROOT / item.get("spec", "")
        summary = spec.parent / "summary.json"
        has_summary = summary.exists()
        if exp_id in ("F07",):
            has_summary = False
        if exp_id in MANUAL_SECTIONS:
            sections.setdefault(exp_id, set()).update(MANUAL_SECTIONS[exp_id].split(", "))
        rows.append(
            {
                "id": exp_id,
                "domain": item.get("domain", ""),
                "slug": item.get("slug", ""),
                "title": TITLES.get(exp_id, item.get("slug", "")),
                "summary": has_summary,
                "sections": sections_text(sections.get(exp_id, set())),
                "note": NOTES.get(exp_id, "—"),
            }
        )
    rows.extend(
        {
            "id": item["id"],
            "domain": item["domain"],
            "slug": item["slug"],
            "title": TITLES.get(item["id"], item["slug"]),
            "summary": item["summary"],
            "sections": item["sections"],
            "note": item["note"],
        }
        for item in EXTRA
    )
    rows.sort(key=lambda row: (row["domain"] != "logos", row["id"]))

    lines = [
        "# Реестр прогонов",
        "",
        "Собран из `experiments/registry.json`, `summary.json` и `facts/*.yaml`.",
        "«Сводка» — есть ли машинная `summary.json`; «Разделы» — где результат",
        "отражён в отчёте. Реестр не заменяет таблицы результатов: он показывает,",
        "что прогоняли и чего в отчёте нет.",
        "",
        "### Логотипы",
        "",
        "| ID | Прогон | Сводка | Разделы | Ограничение / что не выполнялось |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        if row["domain"] != "logos":
            continue
        mark = "есть" if row["summary"] else "нет"
        lines.append(f"| {row['id']} | {row['title']} | {mark} | {row['sections']} | {row['note']} |")

    lines += [
        "",
        "### Лица",
        "",
        "| ID | Прогон | Сводка | Разделы | Ограничение / что не выполнялось |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        if row["domain"] != "faces":
            continue
        mark = "есть" if row["summary"] else "нет"
        lines.append(f"| {row['id']} | {row['title']} | {mark} | {row['sections']} | {row['note']} |")

    lines += [
        "",
        "Прогоны без общей `summary.json` не выдаются за выполненные: F07 —",
        "частично, L07, F08 и F10 — с причиной. F13 зарезервирован и не создавался.",
        "",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
