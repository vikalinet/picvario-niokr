"""Сборка DOCX из Markdown отчёта по ГОСТ 7.32-2017.

Источник истины — Markdown; DOCX собирается этим скриптом, править DOCX руками
нельзя. Числа перед сборкой подставляет scripts/report/render.py: сборщик
работает с _generated/, чтобы в DOCX не попали маркеры.

Поддерживается: заголовки, абзацы, перечни, таблицы, рисунки с подписями,
цитаты. Формулы и сноски — нет: их нужно переписать текстом.

    python scripts/report/render.py
    python scripts/report/assemble_docx.py
    python scripts/report/assemble_docx.py --source docs/report/NTO.md --strict
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.shared import Cm, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))

import documents  # noqa: E402
import gost  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "docs" / "report"
GENERATED_DIR = REPORT_DIR / "_generated"
FIGURES_DIR = REPORT_DIR / "figures"
OUTPUT_DIR = REPORT_DIR / "_docx"
OUTPUT_NAMES = documents.OUTPUT_NAMES
DOCX_SOURCES = documents.DOCX_SOURCES

IMAGE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<path>[^)]+)\)")
MARKER = re.compile(r"\{\{\s*summary:")
GAP = re.compile(r"\{\{\s*gap:")
TABLE_SEPARATOR = re.compile(r"^\|?[\s:|-]+\|[\s:|-]*$")
LIST_MARKER = re.compile(r"^(?P<marker>[-*—]|\d+\.)\s+")


def starts_list(text: str, previous: str) -> bool:
    """Начинает ли строка перечень.

    Тире — маркер списка только в начале блока: в переносе строки оно может
    стоять первым символом продолжения абзаца, и тогда это не список.
    """
    match = LIST_MARKER.match(text)
    if not match:
        return False
    if match.group("marker") != "—":
        return True
    return not previous or bool(LIST_MARKER.match(previous))


def strip_inline(text: str) -> str:
    """Убирает разметку внутри строки: **жирный**, `код`, [ссылка](url)."""
    text = re.sub(r"\*\*(?P<t>[^*]+)\*\*", r"\1", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(?P<t>[^*]+)\*", r"\1", text)
    text = re.sub(r"`(?P<t>[^`]+)`", r"\1", text)
    text = re.sub(r"\[(?P<t>[^\]]+)\]\((?P<u>[^)]+)\)", r"\1", text)
    return text.strip()


def strip_inline_keep_bold(text: str) -> str:
    """Убирает разметку, но сохраняет **выделение** для сборки полужирным."""
    text = re.sub(r"(?<!\*)\*(?!\*)(?P<t>[^*]+)\*", r"\1", text)
    text = re.sub(r"`(?P<t>[^`]+)`", r"\1", text)
    text = re.sub(r"\[(?P<t>[^\]]+)\]\((?P<u>[^)]+)\)", r"\1", text)
    return text.strip()


def count_figures(lines: list[str]) -> int:
    return sum(1 for line in lines if IMAGE.match(line.strip()))


def count_tables(lines: list[str]) -> int:
    total = 0
    index = 0
    while index + 1 < len(lines):
        if lines[index].strip().startswith("|") and TABLE_SEPARATOR.match(lines[index + 1].strip()):
            total += 1
            while index < len(lines) and lines[index].strip().startswith("|"):
                index += 1
        else:
            index += 1
    return total


def count_sources(lines: list[str]) -> int:
    total = 0
    in_sources = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("## ") and "источник" in stripped.lower():
            in_sources = True
            continue
        if in_sources and stripped.startswith("## "):
            break
        if in_sources and re.match(r"^\d+\.\s+", stripped):
            total += 1
    return total


def read_table(lines: list[str]) -> tuple[list[str], list[list[str]]]:
    header = [cell.strip() for cell in lines[0].strip().strip("|").split("|")]
    rows = []
    for line in lines[2:]:
        if not line.strip().startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return header, rows


def build_caption(kind: str, number: int | str, text: str | None) -> str:
    """Подпись по ГОСТ: «Таблица N — …», «Таблица А.1 — …»."""
    if not text:
        return f"{kind} {number}"
    cleaned = re.sub(rf"^{kind}\s*[\dА-ЯA-Z.]+\s*[—–-]?\s*", "", text).strip()
    return f"{kind} {number} — {cleaned}" if cleaned else f"{kind} {number}"


def add_table(document, header: list[str], rows: list[list[str]], caption_text: str | None, number: int | str) -> None:
    gost.caption(document, build_caption("Таблица", number, caption_text), above=True)
    table = document.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    for index, title in enumerate(header):
        cell = table.rows[0].cells[index]
        cell.text = ""
        paragraph = cell.paragraphs[0]
        paragraph.paragraph_format.first_line_indent = Cm(0)
        paragraph.paragraph_format.line_spacing = 1.0
        run = paragraph.add_run(strip_inline(title))
        run.font.name = gost.FONT
        run.font.size = gost.SMALL_SIZE
        run.font.bold = True
    for row in rows:
        cells = table.add_row().cells
        for index, value in enumerate(row[: len(header)]):
            cells[index].text = ""
            paragraph = cells[index].paragraphs[0]
            paragraph.paragraph_format.first_line_indent = Cm(0)
            paragraph.paragraph_format.line_spacing = 1.0
            run = paragraph.add_run(strip_inline(value))
            run.font.name = gost.FONT
            run.font.size = gost.SMALL_SIZE

    keep_together = len(table.rows) <= 13
    for row_index, row in enumerate(table.rows):
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        if row_index == 0:
            tr_pr.append(OxmlElement("w:tblHeader"))
        if keep_together and row_index < len(table.rows) - 1:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.keep_with_next = True

    blank = document.add_paragraph()
    blank.paragraph_format.space_after = Pt(8)


def add_image(document, path: Path, alt: str, caption_text: str | None, number: int | str) -> bool:
    if not path.exists():
        print(f"  нет рисунка: {path}", file=sys.stderr)
        return False
    document.add_picture(str(path), width=Cm(15.5))
    document.paragraphs[-1].alignment = 1
    gost.caption(document, build_caption("Рисунок", number, caption_text), above=False)
    return True


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def convert(markdown: str, document, figures: list[dict], counters: dict[str, int]) -> None:
    lines = markdown.splitlines()
    index = 0
    pending_caption: str | None = None
    in_sources = False
    current_appendix: str | None = None

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if not stripped:
            index += 1
            continue
        if stripped.startswith("[[CAPTION:"):
            pending_caption = stripped[len("[[CAPTION:") :].rstrip("]").strip()
            index += 1
            continue
        if stripped == "[[TITLE_PAGE]]":
            gost.title_page(document)
            index += 1
            continue
        if stripped == "[[ABSTRACT]]":
            gost.abstract(
                document,
                count_figures(lines),
                count_tables(lines),
                count_sources(lines),
            )
            index += 1
            continue
        if stripped == "[[TOC]]":
            entries = []
            for candidate in lines:
                item = candidate.strip()
                if item.startswith("## ") and not item.startswith("### "):
                    title = strip_inline(item[3:].strip())
                    if title.upper() not in {"СОДЕРЖАНИЕ", "РЕФЕРАТ"}:
                        entries.append(title)
            gost.toc(document, entries)
            index += 1
            continue

        if stripped.startswith("<!--"):
            while index < len(lines) and "-->" not in lines[index]:
                index += 1
            index += 1
            continue


        if stripped in {"---", "***", "___"}:
            document.add_page_break()
            index += 1
            continue

        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            text = strip_inline(stripped.lstrip("#").strip())
            if text.startswith("Приложение ") and level in (2, 3):
                current_appendix = text[len("Приложение ") :].split(".", 1)[0].strip()
                counters[f"table_{current_appendix}"] = 0
                counters[f"figure_{current_appendix}"] = 0
            elif level <= 2:
                current_appendix = None
            if level <= 2:
                in_sources = "источник" in text.lower()
            gost.heading(document, text, min(level, 3))
            index += 1
            continue

        if stripped.startswith("|") and index + 1 < len(lines) and TABLE_SEPARATOR.match(lines[index + 1].strip()):
            block = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                block.append(lines[index])
                index += 1
            header, rows = read_table(block)
            if current_appendix:
                key = f"table_{current_appendix}"
                counters[key] = counters.get(key, 0) + 1
                number: int | str = f"{current_appendix}.{counters[key]}"
            else:
                counters["table"] += 1
                number = counters["table"]
            add_table(document, header, rows, pending_caption, number)
            pending_caption = None
            continue

        image_match = IMAGE.match(stripped)
        if image_match:
            relative = image_match.group("path").strip()
            path = (REPORT_DIR / relative).resolve()
            caption_text = pending_caption or strip_inline(image_match.group("alt"))
            if current_appendix:
                key = f"figure_{current_appendix}"
                counters[key] = counters.get(key, 0) + 1
                number: int | str = f"{current_appendix}.{counters[key]}"
            else:
                counters["figure"] += 1
                number = counters["figure"]
            if add_image(document, path, image_match.group("alt"), caption_text, number):
                figures.append({"path": str(path.relative_to(ROOT)), "sha256": sha256(path)})
            pending_caption = None
            index += 1
            continue

        if stripped.startswith(">"):
            text = strip_inline(stripped.lstrip(">").strip())
            paragraph = gost.body_paragraph(document, text)
            paragraph.paragraph_format.left_indent = Cm(1.25)
            index += 1
            continue

        if starts_list(stripped, lines[index - 1].strip() if index else ""):
            is_source_entry = bool(in_sources and re.match(r"^\d+\.\s+", stripped))
            item_text = stripped if is_source_entry else re.sub(r"^([-*—]|\d+\.)\s+", "", stripped)
            index += 1
            while index < len(lines):
                following = lines[index]
                next_text = following.strip()
                if not next_text or not following.startswith((" ", "\t")):
                    break
                if re.match(r"^\s*([-*—]|\d+\.)\s+", following):
                    break
                if next_text.startswith(("#", "|", ">", "![")):
                    break
                item_text += " " + next_text
                index += 1
            if is_source_entry:
                gost.body_paragraph(document, strip_inline(item_text))
            else:
                gost.list_paragraph(document, strip_inline_keep_bold(item_text))
            continue

        paragraph_lines = [stripped]
        index += 1
        while index < len(lines):
            candidate = lines[index].strip()
            if not candidate:
                break
            if candidate.startswith(("#", "|", ">", "![")):
                break
            if re.match(r"^([-*]|\d+\.)\s+", candidate):
                break
            paragraph_lines.append(candidate)
            index += 1
        text = strip_inline_keep_bold(" ".join(paragraph_lines))
        lookahead = index
        while lookahead < len(lines) and not lines[lookahead].strip():
            lookahead += 1
        if (
            lookahead < len(lines)
            and IMAGE.match(lines[lookahead].strip())
            and text.lower().startswith(("рисунок", "рис."))
        ):
            pending_caption = strip_inline(text)
            index = lookahead
            continue
        if (
            lookahead < len(lines)
            and lines[lookahead].strip().startswith("|")
            and text.lower().startswith(("таблица", "табл."))
        ):
            pending_caption = strip_inline(text)
            index = lookahead
            continue
        gost.body_paragraph(document, text)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=None, help="один Markdown-файл вместо всех")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="куда сохранить DOCX")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="падать, если в тексте остались неподставленные маркеры",
    )
    args = parser.parse_args()

    sources = [args.source] if args.source else [
        GENERATED_DIR / name for name in DOCX_SOURCES
    ]
    existing = [path for path in sources if path and Path(path).exists()]
    if not existing:
        print("Нет источников: сначала запустите scripts/report/render.py", file=sys.stderr)
        return 2

    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    failed = False

    for source in existing:
        markdown = Path(source).read_text(encoding="utf-8")
        markdown = re.sub(r"<!--.*?-->", "", markdown, flags=re.S)
        if (MARKER.search(markdown) or GAP.search(markdown)) and args.strict:
            print(
                f"{source}: остались маркеры или явные пробелы — сборка отменена (--strict)",
                file=sys.stderr,
            )
            failed = True
            continue

        document = Document()
        gost.setup_document(document)
        gost.add_page_numbers(document)
        figures: list[dict] = []
        counters = {"table": 0, "figure": 0}
        convert(markdown, document, figures, counters)

        target = output_dir / (OUTPUT_NAMES.get(Path(source).stem, Path(source).stem) + ".docx")
        document.save(target)
        print(f"собрано: {target.relative_to(ROOT)}  (рисунков: {len(figures)})")
        for figure in figures:
            print(f"  рисунок {figure['path']} sha256={figure['sha256'][:16]}…")

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
