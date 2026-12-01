"""Состав документов отчёта: что рендерится, что собирается в DOCX и под каким именем.

Один список нужен трём шагам: render.py подставляет числа во все Markdown-
источники, assemble_docx.py собирает сдаваемые документы, check_report.py
сверяет, что каждому документу назначено имя и имена не совпадают.
"""

from __future__ import annotations

SOURCES = (
    "NTO.md",
    "EXECUTIVE_SUMMARY.md",
    "PROGRAM_AND_METHOD.md",
    "PROTOCOL_TESTS.md",
    "ACT_TESTS.md",
)

OUTPUT_NAMES = {
    "NTO": "NTO",
    "NTO_template": "НТО_этап1",
    "PROGRAM_AND_METHOD": "ПМИ",
    "PROTOCOL_TESTS": "Протокол_тестирования",
    "ACT_TESTS": "Акт_тестирования",
    "PROTOCOL_ACT": "Протокол_и_акт_тестирования",
}

DOCX_SOURCES = (
    "NTO.md",
    "PROGRAM_AND_METHOD.md",
    "PROTOCOL_TESTS.md",
    "ACT_TESTS.md",
)

EXTRA_DOCX = ("NTO_template.md", "PROTOCOL_ACT.md")
