"""Общая логика карты отчёта: разбор разделов и сборка `report_map.yaml`.

Модуль не зависит от `sync.py`: его используют и `sync.py` (для проверки
актуальности карты), и `make_report_map.py` (для генерации).
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
FACTS_DIR = ROOT / "facts"
REPORT_DIR = ROOT / "docs" / "report"
MAP_PATH = REPORT_DIR / "report_map.yaml"

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)\.?\s")
SPECIAL_SECTIONS = {"Весь отчёт"}
SECTION_PREFIXES = (
    ("ПМИ", "PROGRAM_AND_METHOD.md"),
    ("Протокол", "PROTOCOL_TESTS.md"),
    ("Акт", "ACT_TESTS.md"),
)
DOCUMENT_ORDER = (
    "NTO.md",
    "PROGRAM_AND_METHOD.md",
    "PROTOCOL_TESTS.md",
    "ACT_TESTS.md",
)
WIDTH = 110


def split_section(section: str) -> tuple[str, str]:
    """Возвращает (документ, раздел) для записи report_sections."""
    section = str(section).strip()
    for prefix, document in SECTION_PREFIXES:
        if section.startswith(prefix + " "):
            return document, section[len(prefix) + 1 :].strip()
    return "NTO.md", section


def document_sections(path: Path) -> set[str]:
    """Номера и названия разделов документа по заголовкам Markdown."""
    sections: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        match = HEADING.match(line)
        if not match:
            continue
        title = match.group(2).strip()
        numbered = NUMBERED.match(title)
        sections.add(numbered.group(1) if numbered else title)
    return sections


def natural_key(fact_id: str) -> list:
    """Сортировка ID с числами по величине: LOG-MET-020 раньше LOG-MET-100."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", fact_id)]


def section_order(path: Path) -> dict[str, int]:
    """Позиция раздела в документе по его заголовкам."""
    order: dict[str, int] = {}
    if not path.exists():
        return order
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        match = HEADING.match(line)
        if not match:
            continue
        title = match.group(2).strip()
        numbered = NUMBERED.match(title)
        name = numbered.group(1) if numbered else title
        order.setdefault(name, index)
    return order


def collect_map(facts_dir: Path = FACTS_DIR) -> dict[str, list[tuple[str, list[str]]]]:
    """Собирает карту: документ → [(раздел, [факты])] в порядке заголовков."""
    grouped: dict[str, dict[str, list[str]]] = {}
    for path in sorted(facts_dir.glob("*.yaml")):
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or []
        if not isinstance(data, list):
            raise ValueError(f"{path}: ожидался список фактов")
        for fact in data:
            fact_id = fact.get("id")
            if not fact_id:
                continue
            for section in fact.get("report_sections") or []:
                document, name = split_section(section)
                grouped.setdefault(document, {}).setdefault(name, []).append(fact_id)

    ordered_documents = list(DOCUMENT_ORDER) + sorted(
        document for document in grouped if document not in DOCUMENT_ORDER
    )
    result: dict[str, list[tuple[str, list[str]]]] = {}
    for document in ordered_documents:
        if document not in grouped:
            continue
        order = section_order(REPORT_DIR / document)
        sections = grouped[document]
        names = sorted(sections, key=lambda name: (order.get(name, 10**6), name))
        result[document] = [
            (name, sorted(set(sections[name]), key=natural_key)) for name in names
        ]
    return result


def wrap_facts(fact_ids: list[str], width: int = WIDTH) -> list[str]:
    """Строки `facts: [...]` с переносом длинного списка."""
    prefix = "      facts: ["
    continuation = "              "
    lines: list[str] = []
    current = prefix
    for index, fact_id in enumerate(fact_ids):
        piece = fact_id + (", " if index < len(fact_ids) - 1 else "]")
        if current != prefix and len(current) + len(piece) > width:
            lines.append(current.rstrip())
            current = continuation + piece
        else:
            current += piece
    lines.append(current)
    return lines


def render_map(documents: dict[str, list[tuple[str, list[str]]]]) -> str:
    lines = [
        "# Карта единого отчёта: раздел → факты.",
        "# Сгенерировано scripts/report/make_report_map.py из facts/*.yaml.",
        "# Править вручную нельзя: правки потеряются при следующей генерации.",
        "# sync.py проверяет, что факты существуют, разделы есть в документах,",
        "# а у каждого раздела есть факты.",
        "",
        "documents:",
    ]
    for document, sections in documents.items():
        lines.append(f"  {document}:")
        for name, fact_ids in sections:
            lines.append(f'    - section: "{name}"')
            lines.extend(wrap_facts(fact_ids))
    return "\n".join(lines) + "\n"
