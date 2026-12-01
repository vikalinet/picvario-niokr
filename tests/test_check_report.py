"""Тесты эвристики проверки отчёта.

Проверка отчёта, которая всегда молчит, бесполезна. Эти тесты фиксируют, что
она ловит дописанное руками измерение и не срабатывает на номерах разделов,
целевых порогах и именах метрик.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "report"))

import check_report  # noqa: E402


class LooksLikeMeasurementTest(unittest.TestCase):
    def test_catches_plain_percent(self):
        self.assertEqual(check_report.looks_like_measurement("mAP составил 61,47% на отложенных"), "61,47%")

    def test_catches_decimal(self):
        self.assertIsNotNone(check_report.looks_like_measurement("разрыв равен 18,0 между группами"))

    def test_ignores_section_numbers(self):
        self.assertIsNone(check_report.looks_like_measurement("см. раздел 6.6 и пункт 1.2"))

    def test_ignores_table_row_numbers(self):
        self.assertIsNone(check_report.looks_like_measurement("| 1 | Логотипы | mAP |"))

    def test_ignores_contract_and_date(self):
        self.assertIsNone(check_report.looks_like_measurement("Договор Zaf-547564 от 24.08.2025"))

    def test_ignores_metric_names(self):
        self.assertIsNone(
            check_report.looks_like_measurement("mAP@0,5 (VOC) и AP@0,75, IoU не ниже 0,5, Recall@5")
        )

    def test_ignores_confidence_level(self):
        self.assertIsNone(check_report.looks_like_measurement("интервал — кластерный bootstrap, 95 %"))

    def test_ignores_full_share(self):
        self.assertIsNone(check_report.looks_like_measurement("доля составила 100 % случаев"))


class CheckRenderedTest(unittest.TestCase):
    def _check(self, text: str, name: str = "NTO_faces.md") -> list[str]:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            path.write_text(text, encoding="utf-8")
            return check_report.check_rendered(path)

    def test_flags_hand_typed_number(self):
        problems = self._check("TAR@FAR=10⁻³ составил 89,8% по модели.\n")
        self.assertTrue(problems)

    def test_allows_marker(self):
        problems = self._check("TAR@FAR=10⁻³: {{ summary: F01.by_run.tar.mean }}.\n")
        self.assertEqual(problems, [])

    def test_allows_target_threshold(self):
        problems = self._check("Критерий: показатель не ниже 0,78 на знакомых брендах.\n")
        self.assertEqual(problems, [])

    def test_allows_ge_sign(self):
        problems = self._check("TAR@FAR=10⁻³ ≥ 0,90 — требование ТЗ.\n")
        self.assertEqual(problems, [])

    def test_ignores_headings(self):
        problems = self._check("### 6.6 Обработка биометрических данных\n")
        self.assertEqual(problems, [])

    def test_flags_foreign_domain_metric(self):
        problems = self._check("На отложенных брендах QMUL получено значение.\n")
        self.assertTrue(any("чужого домена" in problem for problem in problems))


class CheckLegacyTest(unittest.TestCase):
    def _check(self, text: str) -> list[str]:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "NTO_logos.md"
            path.write_text(text, encoding="utf-8")
            return check_report.check_legacy(path)

    def test_requires_declaration(self):
        self.assertTrue(self._check("# Отчёт\n\nЧисла приведены как есть.\n"))

    def test_accepts_declaration(self):
        self.assertEqual(self._check("Числа приведены как предварительные.\n"), [])


if __name__ == "__main__":
    unittest.main()
