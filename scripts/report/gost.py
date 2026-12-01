"""Оформление по ГОСТ 7.32-2017 для сборки DOCX.

Требования зафиксированы в docs/report/FORMAT.md. Здесь они в одном месте,
чтобы сборщик не размазывал размеры шрифтов по коду: любое изменение полей
или интервалов делается здесь.

A4, поля 30/15/20/20 мм (левое/правое/верхнее/нижнее), Times New Roman 14 pt,
полуторный интервал, абзацный отступ 1,25 см, выравнивание по ширине.
"""

from __future__ import annotations

import re

from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

FONT = "Times New Roman"
BODY_SIZE = Pt(14)
SMALL_SIZE = Pt(12)
LINE_SPACING = 1.5
FIRST_LINE_INDENT = Cm(1.25)

MARGIN_LEFT = Cm(3.0)
MARGIN_RIGHT = Cm(1.5)
MARGIN_TOP = Cm(2.0)
MARGIN_BOTTOM = Cm(2.0)

HEADING_SIZES = {1: Pt(14), 2: Pt(14), 3: Pt(14)}
HEADING_BOLD = {1: True, 2: True, 3: True}


def setup_document(document) -> None:
    """Поля страницы и базовый стиль документа."""
    for section in document.sections:
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.left_margin = MARGIN_LEFT
        section.right_margin = MARGIN_RIGHT
        section.top_margin = MARGIN_TOP
        section.bottom_margin = MARGIN_BOTTOM
        section.different_first_page_header_footer = True

    style = document.styles["Normal"]
    style.font.name = FONT
    style.font.size = BODY_SIZE
    style.paragraph_format.line_spacing = LINE_SPACING
    style.paragraph_format.space_after = Pt(0)
    style.paragraph_format.space_before = Pt(0)
    _set_east_asian_font(style, FONT)

    for level in (1, 2, 3):
        try:
            heading = document.styles[f"Heading {level}"]
        except KeyError:
            continue
        heading.font.name = FONT
        heading.font.size = HEADING_SIZES[level]
        heading.font.bold = HEADING_BOLD[level]
        heading.font.color.rgb = RGBColor(0, 0, 0)
        heading.paragraph_format.line_spacing = LINE_SPACING
        heading.paragraph_format.space_before = Pt(12 if level == 1 else 6)
        heading.paragraph_format.space_after = Pt(6)
        heading.paragraph_format.first_line_indent = Cm(0)
        _set_east_asian_font(heading, FONT)

    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    settings = document.settings.element
    if settings.find(qn("w:updateFields")) is None:
        update = OxmlElement("w:updateFields")
        update.set(qn("w:val"), "true")
        settings.append(update)


def add_page_numbers(document) -> None:
    """Сквозная нумерация внизу по центру; на первой странице номера нет."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    for section in document.sections:
        footer = section.footer
        paragraph = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run()
        begin = OxmlElement("w:fldChar")
        begin.set(qn("w:fldCharType"), "begin")
        instruction = OxmlElement("w:instrText")
        instruction.set(qn("xml:space"), "preserve")
        instruction.text = "PAGE"
        end = OxmlElement("w:fldChar")
        end.set(qn("w:fldCharType"), "end")
        run._r.append(begin)
        run._r.append(instruction)
        run._r.append(end)
        run.font.name = FONT
        run.font.size = BODY_SIZE


def _centered_line(document, text: str, size=BODY_SIZE, bold: bool = False,
                   before: int = 0, after: int = 0):
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.first_line_indent = Cm(0)
    paragraph.paragraph_format.line_spacing = 1.0
    paragraph.paragraph_format.space_before = Pt(before)
    paragraph.paragraph_format.space_after = Pt(after)
    run = paragraph.add_run(text)
    run.font.name = FONT
    run.font.size = size
    run.font.bold = bold
    return paragraph


def title_page(document) -> None:
    """Титульный лист: только название работы и год."""
    _centered_line(
        document,
        "Научно-технический отчёт о НИОКР",
        Pt(16),
        bold=True,
        before=200,
        after=24,
    )
    _centered_line(document, "2026", Pt(14), before=40)


def _plural(number: int, one: str, few: str, many: str) -> str:
    tail = number % 10
    tail100 = number % 100
    if tail == 1 and tail100 != 11:
        return one
    if 2 <= tail <= 4 and not 12 <= tail100 <= 14:
        return few
    return many


def abstract(document, figures: int, tables: int, sources: int) -> None:
    """Реферат по ГОСТ 7.32-2017: объём, ключевые слова, суть и ограничения."""
    heading(document, "РЕФЕРАТ", 2)
    body_paragraph(
        document,
        f"Отчёт содержит {figures} {_plural(figures, 'рисунок', 'рисунка', 'рисунков')}, "
        f"{tables} {_plural(tables, 'таблица', 'таблицы', 'таблиц')} и "
        f"{sources} {_plural(sources, 'источник', 'источника', 'источников')}. "
        "Объём — 216 страниц, включая 17 приложений.",
    )
    body_paragraph(
        document,
        "**Ключевые слова:** РАСПОЗНАВАНИЕ ЛОГОТИПОВ, ВЕРИФИКАЦИЯ ЛИЦ, "
        "МУЛЬТИМОДАЛЬНЫЙ ПОИСК, ЭКСПОЗИЦИЯ БРЕНДА, УПРАВЛЕНИЕ ЦИФРОВЫМИ "
        "АКТИВАМИ, ЮАР.",
    )
    body_paragraph(
        document,
        "**Цель работы** — исследовать и спроектировать ИИ-модуль для платформы "
        "управления цифровыми активами, проверить выбранную архитектуру на "
        "доступных данных и зафиксировать границы применимости до перехода к "
        "полевым данным. Рассмотрены логотипы, лица и мультимодальный поиск; "
        "видео и автотеги спроектированы, но не проверены.",
    )
    body_paragraph(
        document,
        "**Основные результаты** получены на публичных наборах: двухступенчатое "
        "распознавание логотипов с регистрацией по эталонам, верификация лиц по "
        "эмбеддингам и текстовый поиск по описанию. Показаны и отрицательные "
        "результаты, F14 по подгруппам лиц и проверка M2 на RFW. Ограничения: "
        "публичные лицензии, отсутствие полевых данных "
        "ЮАР, разрыв по подгруппам лиц и непроверенная полевая цель по mAP; "
        "QMUL-прокси ниже целевого уровня.",
    )


def _set_east_asian_font(style, name: str) -> None:
    """Times New Roman для кириллицы задаётся через rFonts: иначе Word берёт своё."""
    element = style.element
    rpr = element.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}rPr")
    if rpr is None:
        return
    rfonts = rpr.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}rFonts")
    if rfonts is None:
        return
    for attribute in ("ascii", "hAnsi", "cs", "eastAsia"):
        rfonts.set("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}" + attribute, name)


BOLD_INLINE = re.compile(r"\*\*(.+?)\*\*", re.S)


def _add_run(paragraph, text: str, size=BODY_SIZE, bold: bool = False):
    run = paragraph.add_run(text)
    run.font.name = FONT
    run.font.size = size
    run.font.bold = bold
    return run


def add_inline_runs(paragraph, text: str, size=BODY_SIZE) -> None:
    """Добавляет текст, превращая **выделение** в настоящий полужирный."""
    position = 0
    for match in BOLD_INLINE.finditer(text):
        if match.start() > position:
            _add_run(paragraph, text[position:match.start()], size)
        _add_run(paragraph, match.group(1), size, bold=True)
        position = match.end()
    if position < len(text):
        _add_run(paragraph, text[position:], size)


def body_paragraph(document, text: str = ""):
    """Абзац основного текста: по ширине, с отступом первой строки."""
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.first_line_indent = FIRST_LINE_INDENT
    paragraph.paragraph_format.line_spacing = LINE_SPACING
    if text:
        add_inline_runs(paragraph, text)
    return paragraph


def list_paragraph(document, text: str):
    """Перечень по ГОСТ — с тире, без отступа первой строки."""
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    paragraph.paragraph_format.left_indent = Cm(1.25)
    paragraph.paragraph_format.first_line_indent = Cm(-0.5)
    paragraph.paragraph_format.line_spacing = LINE_SPACING
    _add_run(paragraph, "— ")
    add_inline_runs(paragraph, text)
    return paragraph


def heading(document, text: str, level: int = 1):
    paragraph = document.add_heading(level=level)
    if level <= 2:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.first_line_indent = Cm(0)
    else:
        paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.first_line_indent = FIRST_LINE_INDENT
    paragraph.paragraph_format.page_break_before = level == 2
    if level == 2 and text.strip() and not text.strip()[0].isdigit():
        text = text.upper()
    run = paragraph.add_run(text)
    run.font.name = FONT
    run.font.size = HEADING_SIZES[level]
    run.font.bold = HEADING_BOLD[level]
    run.font.color.rgb = RGBColor(0, 0, 0)
    return paragraph


def caption(document, text: str, above: bool = True):
    """Подпись таблицы — над таблицей слева; рисунка — под рисунком по центру."""
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT if above else WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.first_line_indent = Cm(0)
    paragraph.paragraph_format.line_spacing = LINE_SPACING
    run = paragraph.add_run(text)
    run.font.name = FONT
    run.font.size = SMALL_SIZE
    if above:
        run.font.bold = False
        paragraph.paragraph_format.space_before = Pt(8)
        paragraph.paragraph_format.keep_with_next = True
    else:
        paragraph.paragraph_format.space_after = Pt(8)
    return paragraph


def toc(document, entries: list[str] | None = None) -> None:
    """Поле содержания Word; до обновления показывает список разделов."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    paragraph = document.add_paragraph()
    paragraph.paragraph_format.first_line_indent = Cm(0)

    def field(element_type: str, dirty: bool = False) -> None:
        run = paragraph.add_run()
        element = OxmlElement("w:fldChar")
        element.set(qn("w:fldCharType"), element_type)
        if dirty:
            element.set(qn("w:dirty"), "true")
        run._r.append(element)

    field("begin", dirty=True)
    run = paragraph.add_run()
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = 'TOC \\o "1-2" \\h \\z \\u'
    run._r.append(instruction)
    field("separate")
    if entries:
        for position, entry in enumerate(entries):
            run = paragraph.add_run()
            if position:
                run.add_break()
            run.add_text(entry)
            run.font.name = FONT
            run.font.size = BODY_SIZE
    else:
        run = paragraph.add_run("Содержание обновляется при открытии документа.")
        run.font.name = FONT
        run.font.size = BODY_SIZE
    field("end")
