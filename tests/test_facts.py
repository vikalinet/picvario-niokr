"""Тесты реестра фактов и подстановки `{{ fact: ... }}`.

Реестр нужен не сам по себе: он должен ловить факт без источника, blocked-факт
в готовом тексте и число, которое пытаются вставить мимо summary.json.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "report"))

import render  # noqa: E402
import sync  # noqa: E402


class FormatValueTest(unittest.TestCase):
    def test_percent(self):
        self.assertEqual(render.format_value(0.2058, "pct"), "20,58 %")

    def test_percent_one_digit(self):
        self.assertEqual(render.format_value(0.2058, "pct1"), "20,6 %")

    def test_confidence_interval(self):
        value = {"ci_low": 0.1424, "ci_high": 0.3286}
        self.assertEqual(render.format_value(value, "ci"), "[0,1424; 0,3286]")

    def test_interval_in_percent(self):
        value = {"ci_low": 0.1424, "ci_high": 0.3286}
        self.assertEqual(render.format_value(value, "ci_pct"), "[14,24; 32,86] %")

    def test_raw_integral_float(self):
        self.assertEqual(render.format_value(2677.0, "raw"), "2677")


class FactMarkerTest(unittest.TestCase):
    def _facts(self, **overrides):
        fact = {
            "id": "LOG-MET-001",
            "status": "confirmed",
            "resolved_value": 0.2058,
            "format": "p4",
        }
        fact.update(overrides)
        return {fact["id"]: fact}

    def test_substitutes_fact(self):
        text, problems = render.render_text("mAP: {{ fact: LOG-MET-001 }}.", {}, self._facts())
        self.assertEqual(problems, [])
        self.assertIn("0,2058", text)

    def test_marker_format_overrides_fact(self):
        text, problems = render.render_text("mAP: {{ fact: LOG-MET-001 | pct }}.", {}, self._facts())
        self.assertEqual(problems, [])
        self.assertIn("20,58 %", text)

    def test_marker_with_escaped_pipe_in_table(self):
        """В таблице Markdown черта экранируется; маркер обязан подставиться."""
        text, problems = render.render_text(
            "| Показатель | {{ fact: LOG-MET-001 \\| pct }} |", {}, self._facts()
        )
        self.assertEqual(problems, [])
        self.assertIn("20,58 %", text)
        self.assertNotIn("{{", text)

    def test_blocked_fact_is_not_substituted(self):
        facts = self._facts(status="blocked", resolved_value=None)
        text, problems = render.render_text("{{ fact: LOG-MET-001 }}", {}, facts)
        self.assertIn("{{ fact: LOG-MET-001 }}", text)
        self.assertTrue(any("заблокирован" in problem for problem in problems))

    def test_missing_fact_is_reported(self):
        text, problems = render.render_text("{{ fact: NOPE }}", {}, {})
        self.assertIn("{{ fact: NOPE }}", text)
        self.assertTrue(any("нет факта" in problem for problem in problems))


class RegistryTest(unittest.TestCase):
    def test_repository_registry_is_valid(self):
        facts = sync.load_registry()
        self.assertGreater(len(facts), 0)
        self.assertEqual(sync.validate_registry(facts), [])

    def test_payload_resolves_all_measurements(self):
        payload, errors, _gaps = sync.build_payload(sync.load_registry())
        self.assertEqual(errors, [])
        self.assertTrue(payload["facts"]["LOG-MET-001"]["resolved"])
        self.assertAlmostEqual(payload["facts"]["LOG-MET-001"]["resolved_value"], 0.2058)
        self.assertTrue(payload["facts"]["FAC-MET-001"]["resolved"])
        self.assertGreater(len(payload["summary_hashes"]), 0)

    def test_duplicate_id_is_error(self):
        facts = [
            {"id": "X-1", "kind": "status", "statement": "a", "source": "s", "status": "confirmed", "report_sections": ["1"]},
            {"id": "X-1", "kind": "status", "statement": "b", "source": "s", "status": "confirmed", "report_sections": ["1"]},
        ]
        self.assertTrue(any("повтор id" in error for error in sync.validate_registry(facts)))

    def test_blocked_fact_cannot_have_value(self):
        facts = [
            {
                "id": "X-1",
                "kind": "status",
                "statement": "a",
                "source": "s",
                "status": "blocked",
                "report_sections": ["1"],
                "value": 1,
            }
        ]
        self.assertTrue(any("blocked" in error for error in sync.validate_registry(facts)))

    def test_map_unknown_fact_is_error(self):
        payload = {"facts": {"A": {}}}
        report_map = {"documents": {"NTO.md": [{"section": "1", "facts": ["B"]}]}}
        errors, _gaps = sync.check_map(payload, report_map)
        self.assertTrue(any("неизвестный факт B" in item["detail"] for item in errors))


if __name__ == "__main__":
    unittest.main()
