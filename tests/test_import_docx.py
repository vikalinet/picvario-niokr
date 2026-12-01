"""Тесты переноса DOCX → Markdown: заголовки, таблицы, комментарии-заглушки."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "report"))

import import_docx  # noqa: E402


class ConvertTest(unittest.TestCase):
    def test_heading_paragraph_and_table(self):
        from docx import Document

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "in.docx"
            document = Document()
            document.add_heading("Раздел 1", level=1)
            document.add_paragraph("Обычный абзац.")
            table = document.add_table(rows=2, cols=2)
            table.cell(0, 0).text = "Показатель"
            table.cell(0, 1).text = "Значение"
            table.cell(1, 0).text = "mAP"
            table.cell(1, 1).text = "0,436"
            document.save(source)

            markdown = import_docx.convert(source)

        self.assertIn("# Раздел 1", markdown)
        self.assertIn("Обычный абзац.", markdown)
        self.assertIn("| Показатель | Значение |", markdown)
        self.assertIn("| mAP | 0,436 |", markdown)


if __name__ == "__main__":
    unittest.main()
