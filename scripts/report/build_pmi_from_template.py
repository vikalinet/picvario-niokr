from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "docs" / "report" / "templates" / "PMI_template.docx"
SOURCE = ROOT / "docs" / "report" / "PMI_TEMPLATE.md"
TARGET = ROOT / "docs" / "report" / "_docx" / "ПМИ.docx"

FONT = "Times New Roman"
TEXT_WIDTH = Cm(16.5)
HEADING_INDENT_TWIPS = 709


def remove_element(element) -> None:
    parent = element.getparent()
    if parent is not None:
        parent.remove(element)


def clean_header_footer(document) -> None:
    """Удалить водяные знаки Aspose и служебные подписи из колонтитулов."""
    for part in document.part.package.iter_parts():
        name = str(part.partname)
        if "/header" not in name and "/footer" not in name:
            continue
        root = getattr(part, "element", None)
        if root is None:
            continue
        for tag in ("w:drawing", "w:pict"):
            for shape in list(root.iter(qn(tag))):
                remove_element(shape)
        for paragraph in list(root.findall(qn("w:p"))):
            text = "".join(paragraph.itertext())
            if (
                "Aspose" in text
                or "Evaluation Only" in text
                or "Created with an evaluation copy" in text
            ):
                remove_element(paragraph)


def reset_story(part) -> None:
    """Оставить в колонтитуле один пустой абзац."""
    root = getattr(part, "_element", None)
    if root is None:
        root = part.element
    paragraphs = root.findall(qn("w:p"))
    for paragraph in paragraphs[1:]:
        remove_element(paragraph)
    if not paragraphs:
        return
    paragraph = paragraphs[0]
    for child in list(paragraph):
        if child.tag != qn("w:pPr"):
            remove_element(child)
    p_pr = paragraph.find(qn("w:pPr"))
    if p_pr is not None:
        for child in list(p_pr):
            if child.tag != qn("w:jc"):
                remove_element(child)


def fix_heading_numbering(document) -> None:
    """В шаблоне Heading 1 имеет левый отступ 2,5 см; вернуть абзацный отступ."""
    numbering = document.part.numbering_part.element
    for level in numbering.iter(qn("w:lvl")):
        style = level.find(qn("w:pStyle"))
        if style is None or style.get(qn("w:val")) != "Heading1":
            continue
        p_pr = level.find(qn("w:pPr"))
        if p_pr is None:
            p_pr = OxmlElement("w:pPr")
            level.append(p_pr)
        ind = p_pr.find(qn("w:ind"))
        if ind is None:
            ind = OxmlElement("w:ind")
            p_pr.append(ind)
        ind.set(qn("w:left"), str(HEADING_INDENT_TWIPS))
        ind.set(qn("w:firstLine"), "0")


def set_run(run, size=14, bold=None):
    run.font.name = FONT
    run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold


def add_text(paragraph, text, size=14, bold=False):
    parts = text.split("**")
    for index, part in enumerate(parts):
        if part:
            set_run(paragraph.add_run(part), size, bold=True if index % 2 else bold)


def body_paragraph(document, text, style="Body Text"):
    p = document.add_paragraph(style=style)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Cm(1.25)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(0)
    add_text(p, text, 14)
    return p


def bullet_paragraph(document, text):
    p = document.add_paragraph(style="Body Text")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Cm(1.25)
    p.paragraph_format.first_line_indent = Cm(-0.5)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(0)
    add_text(p, "— " + text, 14)
    return p


def numbered_paragraph(document, text):
    p = document.add_paragraph(style="Body Text")
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Cm(1.25)
    p.paragraph_format.first_line_indent = Cm(-0.5)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(0)
    add_text(p, text, 14)
    return p


def heading_paragraph(document, text, level=2):
    p = document.add_paragraph(style="Body Text")
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.left_indent = Cm(0)
    p.paragraph_format.first_line_indent = Cm(1.25)
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.keep_with_next = True
    set_run(p.add_run(text), 14, bold=True)
    return p


def format_table_gost(table, header, rows) -> None:
    """Ширина по тексту, фиксированная сетка, повтор шапки, запрет разрывов строк."""
    columns = len(header)
    font_size = 12
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    max_lengths = []
    for index in range(columns):
        lengths = [len(header[index])]
        lengths.extend(len(row[index]) for row in rows if index < len(row))
        max_lengths.append(max(lengths))

    minimum_cm = 1.15
    total_cm = TEXT_WIDTH.cm
    free_cm = total_cm - minimum_cm * columns
    weights = [min(max(length, 5), 45) for length in max_lengths]
    width_cm = [
        minimum_cm + free_cm * weight / sum(weights) for weight in weights
    ]
    width_cm[-1] = total_cm - sum(width_cm[:-1])
    widths = [Cm(value) for value in width_cm]

    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:type"), "dxa")
    tbl_w.set(qn("w:w"), str(int(TEXT_WIDTH.twips)))
    layout = tbl_pr.find(qn("w:tblLayout"))
    if layout is None:
        layout = OxmlElement("w:tblLayout")
        tbl_pr.append(layout)
    layout.set(qn("w:type"), "fixed")

    for index, width in enumerate(widths):
        table.columns[index].width = width
        for cell in table.columns[index].cells:
            cell.width = width
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tc_pr = cell._tc.get_or_add_tcPr()
            tc_mar = tc_pr.find(qn("w:tcMar"))
            if tc_mar is None:
                tc_mar = OxmlElement("w:tcMar")
                tc_pr.append(tc_mar)
            for side, value in (("left", 85), ("right", 85), ("top", 28), ("bottom", 28)):
                node = tc_mar.find(qn(f"w:{side}"))
                if node is None:
                    node = OxmlElement(f"w:{side}")
                    tc_mar.append(node)
                node.set(qn("w:w"), str(value))
                node.set(qn("w:type"), "dxa")

    keep_together = len(table.rows) <= 12
    for row_index, row in enumerate(table.rows):
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        if row_index == 0:
            tr_pr.append(OxmlElement("w:tblHeader"))
        for cell_index, cell in enumerate(row.cells):
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.first_line_indent = Cm(0)
                paragraph.paragraph_format.left_indent = Cm(0)
                paragraph.paragraph_format.space_before = Pt(0)
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.paragraph_format.line_spacing = 1.0
                paragraph.alignment = (
                    WD_ALIGN_PARAGRAPH.CENTER
                    if row_index == 0 or max_lengths[cell_index] <= 8
                    else WD_ALIGN_PARAGRAPH.LEFT
                )
                if row_index == 0 or (keep_together and row_index < len(table.rows) - 1):
                    paragraph.paragraph_format.keep_with_next = True
                for run in paragraph.runs:
                    set_run(run, font_size, bold=(row_index == 0))


def table_caption(document, number: int, title: str):
    p = document.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.left_indent = Cm(0)
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.keep_with_next = True
    set_run(p.add_run(f"Таблица {number} — {title}"), 12)
    return p


def table_paragraph(document, header, rows):
    table = document.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    for idx, cell_text in enumerate(header):
        cell = table.rows[0].cells[idx]
        cell.text = ""
        p = cell.paragraphs[0]
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.0
        set_run(p.add_run(cell_text), 10, bold=True)
    for row in rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row[: len(header)]):
            cells[idx].text = ""
            p = cells[idx].paragraphs[0]
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.0
            set_run(p.add_run(value), 10)
    format_table_gost(table, header, rows)
    return table


def parse_markdown(text: str):
    sections: dict[str, list[tuple]] = {}
    current = None
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("## "):
            current = line[3:].strip()
            sections[current] = []
            i += 1
            continue
        if current is None:
            i += 1
            continue
        if line.startswith("### "):
            sections[current].append(("h2", line[4:].strip()))
            i += 1
            continue
        if line.strip().startswith("|"):
            block = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                block.append(lines[i].strip())
                i += 1
            if len(block) >= 2:
                header = [c.strip() for c in block[0].strip("|").split("|")]
                rows = [[c.strip() for c in row.strip("|").split("|")] for row in block[2:]]
                sections[current].append(("table", header, rows))
            continue
        if line.strip().startswith("- "):
            text = line.strip()[2:].strip()
            i += 1
            while (
                i < len(lines)
                and lines[i].strip()
                and lines[i].startswith(("  ", "\t"))
                and not lines[i].strip().startswith(("- ", "#", "|"))
                and not re.match(r"^\d+\.\s", lines[i].strip())
            ):
                text += " " + lines[i].strip()
                i += 1
            sections[current].append(("bullet", text))
            continue
        if re.match(r"^\d+\.\s", line.strip()):
            text = line.strip()
            i += 1
            while (
                i < len(lines)
                and lines[i].strip()
                and lines[i].startswith(("  ", "\t"))
                and not lines[i].strip().startswith(("- ", "#", "|"))
                and not re.match(r"^\d+\.\s", lines[i].strip())
            ):
                text += " " + lines[i].strip()
                i += 1
            sections[current].append(("num", text))
            continue
        if not line.strip():
            i += 1
            continue
        paragraph = [line.strip()]
        i += 1
        while (
            i < len(lines)
            and lines[i].strip()
            and not lines[i].startswith(("#", "|", "- "))
            and not re.match(r"^\d+\.\s", lines[i].strip())
        ):
            paragraph.append(lines[i].strip())
            i += 1
        sections[current].append(("p", " ".join(paragraph)))
    return sections


def toc_field(document, entries: list[str]):
    p = document.add_paragraph(style="toc 1")
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.line_spacing = 1.0

    def field(kind: str, dirty=False):
        run = p.add_run()
        el = OxmlElement("w:fldChar")
        el.set(qn("w:fldCharType"), kind)
        if dirty:
            el.set(qn("w:dirty"), "true")
        run._r.append(el)

    field("begin", dirty=True)
    run = p.add_run()
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = 'TOC \\o "1-1" \\h \\z \\u'
    run._r.append(instr)
    field("separate")
    for pos, entry in enumerate(entries):
        run = p.add_run()
        if pos:
            run.add_break()
        run.add_text(entry)
        set_run(run, 12)
    field("end")
    return p


def page_numbers(document):
    for part in document.part.package.iter_parts():
        name = str(part.partname)
        if "/header" in name or "/footer" in name:
            reset_story(part)
    for section in document.sections:
        footer = section.footer
        p = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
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
        set_run(run, 12)


def format_annotation(document) -> None:
    """Выровнять текст аннотации: 14 pt, Times New Roman, 1,5 интервала."""
    paragraphs = document.paragraphs
    start = next((i for i, p in enumerate(paragraphs) if p.text.strip() == "АННОТАЦИЯ"), None)
    if start is None:
        return
    for p in paragraphs[start + 1:]:
        if p.text.strip() == "СОДЕРЖАНИЕ":
            break
        if not p.text.strip():
            continue
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.first_line_indent = Cm(1.25)
        p.paragraph_format.left_indent = Cm(0)
        p.paragraph_format.line_spacing = 1.5
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        for run in p.runs:
            set_run(run, 14)


def remove_paragraph(p):
    p._element.getparent().remove(p._element)


def main():
    document = Document(TEMPLATE)
    clean_header_footer(document)
    fix_heading_numbering(document)
    section = document.sections[0]
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(1.5)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)

    for p in list(document.paragraphs):
        if p.text.startswith("Created with an evaluation copy"):
            remove_paragraph(p)

    paragraphs = document.paragraphs
    start = next(i for i, p in enumerate(paragraphs) if p.text.strip() == "Листов ___")
    end = next(i for i, p in enumerate(paragraphs) if p.text.strip().startswith("Москва 2026"))
    empties = [p for p in paragraphs[start + 1 : end] if not p.text.strip()]
    for p in empties[8:]:
        remove_paragraph(p)

    for p in document.paragraphs:
        if p.text.strip().startswith("Москва 2026"):
            p.text = "Москва 2026"
            break
    annotation_heading = document.add_paragraph(style="Body Text")
    annotation_heading.paragraph_format.page_break_before = True
    annotation_heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    annotation_heading.paragraph_format.first_line_indent = Cm(0)
    annotation_heading.paragraph_format.left_indent = Cm(0)
    annotation_heading.paragraph_format.line_spacing = 1.5
    annotation_heading.paragraph_format.space_before = Pt(0)
    annotation_heading.paragraph_format.space_after = Pt(12)
    annotation_heading.paragraph_format.keep_with_next = True
    set_run(annotation_heading.add_run("АННОТАЦИЯ"), 14, bold=True)
    for p in document.paragraphs:
        if p.text.strip() == "Москва 2026":
            p._p.addnext(annotation_heading._p)
            break

    for p in document.paragraphs:
        if p.text.startswith("Настоящая Программа и методика испытаний предназначена для"):
            p.text = (
                "Настоящая Программа и методика испытаний распространяется на "
                "программный комплекс интеллектуальной обработки медиаданных "
                "(ИИ-модуль DAM-платформы Picvario) и устанавливает объект, цель, "
                "требования, состав, порядок и методы испытаний этапа 1."
            )
            break

    format_annotation(document)

    for p in list(document.paragraphs):
        if p.style.name == "Комментарии":
            remove_paragraph(p)

    for p in list(document.paragraphs):
        if p.style.name == "toc 1":
            remove_paragraph(p)
    toc_heading = next(p for p in document.paragraphs if p.text.strip() == "СОДЕРЖАНИЕ")
    entries = [
        "1 ОБЪЕКТ ИСПЫТАНИЙ",
        "2 ЦЕЛЬ ИСПЫТАНИЙ",
        "3 ТРЕБОВАНИЯ К ПРОГРАММЕ",
        "4 ТРЕБОВАНИЯ К ПРОГРАММНОЙ ДОКУМЕНТАЦИИ",
        "5 СОСТАВ И ПОРЯДОК ИСПЫТАНИЙ",
        "6 МЕТОДЫ ИСПЫТАНИЙ",
        "ПРИЛОЖЕНИЕ А",
    ]
    toc = toc_field(document, entries)
    toc_heading._p.addnext(toc._p)

    sections = parse_markdown(SOURCE.read_text(encoding="utf-8"))

    headings = {
        p.text.strip(): p
        for p in document.paragraphs
        if p.style.name in {"Heading 1", "ЗАГОЛОВОК ПРИЛОЖЕНИЯ"}
    }
    order = [
        "ОБЪЕКТ ИСПЫТАНИЙ",
        "ЦЕЛЬ ИСПЫТАНИЙ",
        "ТРЕБОВАНИЯ К ПРОГРАММЕ",
        "ТРЕБОВАНИЯ К ПРОГРАММНОЙ ДОКУМЕНТАЦИИ",
        "СОСТАВ И ПОРЯДОК ИСПЫТАНИЙ",
        "МЕТОДЫ ИСПЫТАНИЙ",
        "ПРИЛОЖЕНИЕ А",
    ]
    table_number = 0
    for idx, name in enumerate(order):
        if name not in headings:
            raise SystemExit(f"нет заголовка шаблона: {name}")
        next_heading = headings[order[idx + 1]] if idx + 1 < len(order) else None
        heading = headings[name]
        heading.paragraph_format.page_break_before = True
        current_heading = ""
        for block in sections.get(name, []):
            kind = block[0]
            if kind == "h2":
                current_heading = block[1]
                p = heading_paragraph(document, block[1], 2)
            elif kind == "bullet":
                p = bullet_paragraph(document, block[1])
            elif kind == "num":
                p = numbered_paragraph(document, block[1])
            elif kind == "table":
                table_number += 1
                title = re.sub(r"^\d+(?:\.\d+)*\s+", "", current_heading).strip()
                caption = table_caption(document, table_number, title or "Результаты")
                table = table_paragraph(document, block[1], block[2])
                blank = document.add_paragraph()
                blank.paragraph_format.first_line_indent = Cm(0)
                blank.paragraph_format.line_spacing = 1.0
                blank.paragraph_format.space_before = Pt(0)
                blank.paragraph_format.space_after = Pt(8)
                if next_heading is not None:
                    next_heading._p.addprevious(caption._p)
                    next_heading._p.addprevious(table._tbl)
                    next_heading._p.addprevious(blank._p)
                else:
                    table._tbl.addprevious(caption._p)
                continue
            else:
                p = body_paragraph(document, block[1])
            if next_heading is not None:
                next_heading._p.addprevious(p._p)

    page_numbers(document)
    section = document.sections[0]
    section.different_first_page_header_footer = True
    for part in (section.first_page_footer, section.first_page_header):
        for p in part.paragraphs:
            for run in list(p.runs):
                run._r.getparent().remove(run._r)

    for section in document.sections:
        section.left_margin = Cm(3.0)
        section.right_margin = Cm(1.5)
        section.top_margin = Cm(2.0)
        section.bottom_margin = Cm(2.0)

    settings = document.settings.element
    if settings.find(qn("w:updateFields")) is None:
        update = OxmlElement("w:updateFields")
        update.set(qn("w:val"), "true")
        settings.append(update)

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    try:
        document.save(TARGET)
        print("собрано:", TARGET)
    except PermissionError:
        fallback = TARGET.with_name(f"{TARGET.stem}_обновлённая{TARGET.suffix}")
        document.save(fallback)
        print(f"файл занят: {TARGET}")
        print("собрано:", fallback)


if __name__ == "__main__":
    main()
