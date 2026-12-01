"""Показательная версия отчёта: без служебных пометок, пробелов и вставок.

Берёт уже отрендеренный `_generated/NTO.md` (числа подставлены), убирает
`<!-- facts: ... -->`, блоки `{{ gap: ... }}`, посторонние `{{ ... }}`,
пометки «(перенесённые)» и разделы, которые после этого остались пустыми.
Результат — `_generated/NTO_show.md`, из него собирается отдельный DOCX.

    python scripts/report/render.py
    python scripts/report/make_show.py
    python scripts/report/assemble_docx.py --source docs/report/_generated/NTO_show.md \
        --output-dir docs/report/_docx
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GENERATED = ROOT / "docs" / "report" / "_generated"


def drop_empty_sections(lines: list[str]) -> list[str]:
    """Убирает заголовки, под которыми не осталось ни одной строки текста."""
    changed = True
    while changed:
        changed = False
        result: list[str] = []
        index = 0
        while index < len(lines):
            line = lines[index]
            if line.startswith("#"):
                level = len(line) - len(line.lstrip("#"))
                end = index + 1
                while end < len(lines):
                    other = lines[end]
                    if other.startswith("#") and (len(other) - len(other.lstrip("#"))) <= level:
                        break
                    end += 1
                body = [
                    item
                    for item in lines[index + 1 : end]
                    if item.strip() and not item.startswith("#")
                ]
                if not body:
                    changed = True
                    index = end
                    continue
            result.append(line)
            index += 1
        lines = result
    return lines


def main() -> int:
    source = GENERATED / "NTO.md"
    if not source.exists():
        print("Нет _generated/NTO.md — сначала scripts/report/render.py")
        return 2
    text = source.read_text(encoding="utf-8")
    gaps = text.count("{{ gap")
    comments = len(re.findall(r"<!--.*?-->", text, flags=re.S))

    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"\{\{\s*gap:.*?\}\}", "", text, flags=re.S)
    text = re.sub(r"\{\{.*?\}\}", "", text, flags=re.S)
    text = re.sub(r"\s*\((?:перенесённ|перенесенн)\w*\)", "", text)

    lines = drop_empty_sections(text.splitlines())
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip() + "\n"
    target = GENERATED / "NTO_show.md"
    target.write_text(cleaned, encoding="utf-8")
    print(
        f"показательная версия: {target.relative_to(ROOT)} "
        f"(убрано пробелов: {gaps}, служебных комментариев: {comments})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
