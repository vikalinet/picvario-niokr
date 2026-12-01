"""Перенос DOCX в Markdown для дальнейшей ручной/AI-правки.

Зачем: текущий `НТО_1_этап.docx` содержит больше текста и решений, чем
Markdown-каркас. Этот скрипт вытаскивает заголовки, абзацы, таблицы и
комментарии, чтобы не набирать их руками. Он **не** пытается сохранить
оформление ГОСТ: это исходник для редактора, а не готовая вёрстка.

    python scripts/report/import_docx.py "НТО_1_этап.docx" work/NTO_1_этап.md
    python scripts/report/import_docx.py old.docx new.md --force
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _text(node, comments: dict[str, tuple[str, str]], out: list[str], *, in_comment: bool = False) -> None:
    for child in node:
        tag = child.tag
        if tag == W + "t":
            out.append(child.text or "")
        elif tag == W + "tab":
            out.append("\t")
        elif tag == W + "br":
            out.append("\n")
        elif tag == W + "del":
            inner: list[str] = []
            _text(child, comments, inner, in_comment=in_comment)
            if inner:
                out.append(f"[удалено: {''.join(inner)}]")
        elif tag == W + "ins":
            inner = []
            _text(child, comments, inner, in_comment=in_comment)
            if inner:
                out.append(f"[вставлено: {''.join(inner)}]")
        elif tag == W + "commentRangeStart" and not in_comment:
            cid = child.get(W + "id")
            author, body = comments.get(cid, ("?", "?"))
            out.append(f"\n\n> **Комментарий {cid} ({author}).** {body}\n\n")
        elif tag == W + "commentRangeEnd" and not in_comment:
            continue
        elif tag == W + "commentReference" and not in_comment:
            continue
        else:
            _text(child, comments, out, in_comment=in_comment)


def _paragraph_text(paragraph, comments) -> str:
    out: list[str] = []
    _text(paragraph, comments, out)
    return "".join(out)


def _style(paragraph) -> str:
    ppr = paragraph.find(W + "pPr")
    if ppr is None:
        return ""
    style = ppr.find(W + "pStyle")
    return style.get(W + "val") if style is not None else ""


def _is_list(paragraph) -> bool:
    ppr = paragraph.find(W + "pPr")
    return ppr is not None and ppr.find(W + "numPr") is not None


def _heading_level(style: str) -> int | None:
    low = style.lower()
    for prefix in ("heading", "заголовок"):
        if low.startswith(prefix):
            digits = "".join(ch for ch in style if ch.isdigit())
            if digits:
                return min(int(digits), 6)
    return None


def _cell_text(cell, comments) -> str:
    parts = [_paragraph_text(p, comments) for p in cell.findall(W + "p")]
    return " ".join(part.strip() for part in parts if part.strip()).replace("|", "\\|")


def _table_markdown(table, comments) -> str:
    rows = []
    for tr in table.findall(W + "tr"):
        rows.append([_cell_text(tc, comments) for tc in tr.findall(W + "tc")])
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    header = rows[0]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * width]
    for row in rows[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def convert(source: Path) -> str:
    with zipfile.ZipFile(source) as archive:
        names = set(archive.namelist())
        comments: dict[str, tuple[str, str]] = {}
        if "word/comments.xml" in names:
            root = ET.fromstring(archive.read("word/comments.xml"))
            for comment in root.findall(W + "comment"):
                author = comment.get(W + "author") or "?"
                date = comment.get(W + "date") or ""
                body: list[str] = []
                _text(comment, {}, body, in_comment=True)
                comments[comment.get(W + "id")] = (
                    f"{author} {date}".strip(),
                    " ".join("".join(body).split()),
                )
        document = ET.fromstring(archive.read("word/document.xml"))

    body = document.find(W + "body")
    blocks: list[str] = []
    for child in body:
        if child.tag == W + "p":
            text = _paragraph_text(child, comments).strip()
            if not text:
                continue
            style = _style(child)
            level = _heading_level(style)
            if level:
                blocks.append(f"{'#' * level} {text}")
            elif _is_list(child):
                blocks.append(f"- {text}")
            else:
                blocks.append(text)
        elif child.tag == W + "tbl":
            table = _table_markdown(child, comments)
            if table:
                blocks.append(table)
    return "\n\n".join(blocks) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="входной DOCX")
    parser.add_argument("target", type=Path, help="выходной Markdown")
    parser.add_argument("--force", action="store_true", help="перезаписать существующий файл")
    args = parser.parse_args()

    if not args.source.exists():
        print(f"нет файла: {args.source}", file=sys.stderr)
        return 2
    if args.target.exists() and not args.force:
        print(f"файл уже есть: {args.target} (--force для перезаписи)", file=sys.stderr)
        return 2

    args.target.parent.mkdir(parents=True, exist_ok=True)
    args.target.write_text(convert(args.source), encoding="utf-8")
    print(f"записан: {args.target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
