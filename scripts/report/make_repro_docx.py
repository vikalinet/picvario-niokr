"""Собирает DOCX с таблицей параметров воспроизведения.

    python scripts/report/make_repro_docx.py

Источник — docs/reproducibility/REPRO_PROTOCOL.md.
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "docs" / "reproducibility" / "REPRO_PROTOCOL.md"
TARGET = ROOT / "docs" / "report" / "_docx" / "Параметры_воспроизведения.docx"
FONT = "Times New Roman"


def set_run(run, size=10, bold=False):
    run.font.name = FONT
    run.font.size = Pt(size)
    run.font.bold = bold


def add_text(paragraph, text, size=10, bold=False):
    parts = text.split("**")
    for index, part in enumerate(parts):
        if part:
            set_run(paragraph.add_run(part), size, bold=bold or index % 2 == 1)


def add_table(document, header, rows):
    table = document.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    lengths = []
    for index in range(len(header)):
        values = [len(header[index])] + [len(row[index]) for row in rows if index < len(row)]
        lengths.append(min(max(values), 60))
    total_cm = 26.7
    weights = [max(value, 5) for value in lengths]
    widths = [Cm((total_cm - 0.8 * len(header)) * weight / sum(weights) + 0.8) for weight in weights]

    for index, title in enumerate(header):
        cell = table.rows[0].cells[index]
        cell.text = ""
        cell.width = widths[index]
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        paragraph = cell.paragraphs[0]
        paragraph.paragraph_format.first_line_indent = Cm(0)
        paragraph.paragraph_format.line_spacing = 1.0
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_text(paragraph, title, 8, bold=True)

    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row[: len(header)]):
            cell = cells[index]
            cell.text = ""
            cell.width = widths[index]
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.first_line_indent = Cm(0)
            paragraph.paragraph_format.line_spacing = 1.0
            add_text(paragraph, value, 8)

    for row in table.rows:
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
    header_row = table.rows[0]._tr.get_or_add_trPr()
    header_row.append(OxmlElement("w:tblHeader"))
    document.add_paragraph()


def add_page_numbers(document):
    footer = document.sections[0].footer
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.append(begin)
    run._r.append(instr)
    run._r.append(end)
    set_run(run, 10)


def main() -> None:
    document = Document()
    section = document.sections[0]
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = Cm(29.7), Cm(21.0)
    section.left_margin = Cm(1.5)
    section.right_margin = Cm(1.5)
    section.top_margin = Cm(1.5)
    section.bottom_margin = Cm(1.5)

    style = document.styles["Normal"]
    style.font.name = FONT
    style.font.size = Pt(10)

    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped:
            index += 1
            continue
        if stripped.startswith("# "):
            paragraph = document.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_text(paragraph, stripped[2:], 14, bold=True)
            index += 1
            continue
        if stripped.startswith("## "):
            paragraph = document.add_paragraph()
            paragraph.paragraph_format.space_before = Pt(8)
            add_text(paragraph, stripped[3:], 11, bold=True)
            index += 1
            continue
        if stripped.startswith("|"):
            block = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                block.append(lines[index].strip())
                index += 1
            if len(block) >= 2:
                header = [cell.strip() for cell in block[0].strip("|").split("|")]
                rows = [[cell.strip() for cell in row.strip("|").split("|")] for row in block[2:]]
                add_table(document, header, rows)
            continue
        paragraph = document.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Cm(1.0)
        paragraph.paragraph_format.line_spacing = 1.15
        text_parts = [stripped]
        index += 1
        while index < len(lines):
            candidate = lines[index].strip()
            if not candidate:
                break
            if candidate.startswith(("#", "|")):
                break
            if candidate.startswith(("- ", "* ")) or re.match(r"^\d+\.\s+", candidate):
                break
            text_parts.append(candidate)
            index += 1
        add_text(paragraph, " ".join(text_parts), 10)

    add_page_numbers(document)
    settings = document.settings.element
    if settings.find(qn("w:updateFields")) is None:
        update = OxmlElement("w:updateFields")
        update.set(qn("w:val"), "true")
        settings.append(update)
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    document.save(TARGET)
    print("собрано:", TARGET)


if __name__ == "__main__":
    main()
