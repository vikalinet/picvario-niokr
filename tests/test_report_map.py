"""Тесты карты отчёта, свежести снимка и следов `<!-- facts: ... -->`.

Карта собрана из `facts/*.yaml`, поэтому тесты проверяют и согласованность
репозитория: устаревшая карта или устаревший снимок не должны проходить.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "report"))

import check_report  # noqa: E402
import documents  # noqa: E402
import render  # noqa: E402
import report_map  # noqa: E402
import sync  # noqa: E402


class SplitSectionTest(unittest.TestCase):
    def test_plain_section_belongs_to_nto(self):
        self.assertEqual(report_map.split_section("4.2"), ("NTO.md", "4.2"))

    def test_pmi_prefix(self):
        self.assertEqual(report_map.split_section("ПМИ 6.1"), ("PROGRAM_AND_METHOD.md", "6.1"))

    def test_protocol_prefix(self):
        self.assertEqual(report_map.split_section("Протокол 7.3"), ("PROTOCOL_TESTS.md", "7.3"))


class DocumentSectionsTest(unittest.TestCase):
    def test_numbers_and_titles(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "doc.md"
            path.write_text(
                "# Титул\n\n## 1. Раздел\n\n### 1.1. Подраздел\n\n#### 1.1.1. Глубокий\n\n## Приложения\n",
                encoding="utf-8",
            )
            self.assertEqual(
                report_map.document_sections(path),
                {"Титул", "1", "1.1", "1.1.1", "Приложения"},
            )


class CollectMapTest(unittest.TestCase):
    def test_repository_map_is_up_to_date(self):
        rendered = report_map.render_map(report_map.collect_map())
        current = report_map.MAP_PATH.read_text(encoding="utf-8")
        self.assertEqual(
            current,
            rendered,
            "report_map.yaml устарел: запустите scripts/report/make_report_map.py",
        )

    def test_sections_follow_document_order(self):
        documents = report_map.collect_map()
        names = [name for name, _facts in documents["NTO.md"]]
        numbers = [name for name in names if name[0].isdigit()]
        self.assertEqual(numbers, sorted(numbers, key=lambda item: [int(p) for p in item.split(".")]))

    def test_natural_order_of_fact_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            facts_dir = Path(tmp)
            (facts_dir / "a.yaml").write_text(
                "\n".join(
                    [
                        "- id: LOG-MET-100",
                        "  report_sections: ['4.2']",
                        "- id: LOG-MET-020",
                        "  report_sections: ['4.2']",
                    ]
                ),
                encoding="utf-8",
            )
            documents = report_map.collect_map(facts_dir)
            self.assertEqual(documents["NTO.md"][0][1], ["LOG-MET-020", "LOG-MET-100"])


class MapSectionTest(unittest.TestCase):
    def test_unknown_section_is_error(self):
        payload = {"facts": {"A": {}}}
        map_data = {"documents": {"NTO.md": [{"section": "99.99", "facts": ["A"]}]}}
        errors, _gaps = sync.check_map(payload, map_data)
        self.assertTrue(any(item["reason"] == "map_section" for item in errors))

    def test_known_section_passes(self):
        payload = {"facts": {"A": {}}}
        map_data = {"documents": {"NTO.md": [{"section": "4.2", "facts": ["A"]}]}}
        errors, _gaps = sync.check_map(payload, map_data)
        self.assertEqual([item for item in errors if item["reason"] == "map_section"], [])

    def test_special_section_passes(self):
        payload = {"facts": {"A": {}}}
        map_data = {"documents": {"NTO.md": [{"section": "Весь отчёт", "facts": ["A"]}]}}
        errors, _gaps = sync.check_map(payload, map_data)
        self.assertEqual([item for item in errors if item["reason"] == "map_section"], [])


class FreshnessTest(unittest.TestCase):
    def test_registry_hash_is_stable_hex(self):
        digest = render.registry_sha256()
        self.assertEqual(len(digest), 64)
        self.assertEqual(digest, render.registry_sha256())

    def test_stale_registry_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "facts.json"
            path.write_text(
                json.dumps({"registry_sha256": "0" * 64, "facts": {}}),
                encoding="utf-8",
            )
            problems = render.check_freshness(path)
            self.assertTrue(any("устарел" in problem for problem in problems))

    def test_changed_summary_is_reported(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            summary = Path(tmp) / "summary.json"
            summary.write_text("{}", encoding="utf-8")
            relative = summary.relative_to(ROOT).as_posix()
            payload = {
                "registry_sha256": render.registry_sha256(),
                "facts": {
                    "A-1": {"source_path": relative, "source_sha256": "0" * 64},
                },
            }
            path = Path(tmp) / "facts.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            problems = render.check_freshness(path)
            self.assertTrue(any("изменился" in problem for problem in problems))


class FactCommentTest(unittest.TestCase):
    def _check(self, text: str, facts: dict[str, dict]) -> list[str]:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "NTO.md"
            path.write_text(text, encoding="utf-8")
            return check_report.check_fact_comments(path, facts)

    def test_unknown_fact_in_comment(self):
        problems = self._check("<!-- facts: NOPE -->\nТекст\n", {})
        self.assertTrue(any("неизвестный факт NOPE" in problem for problem in problems))

    def test_blocked_fact_in_comment(self):
        facts = {"A-1": {"status": "blocked", "statement": "нет договора"}}
        problems = self._check("<!-- facts: A-1 -->\nТекст\n", facts)
        self.assertTrue(any("заблокированный факт A-1" in problem for problem in problems))

    def test_live_fact_passes(self):
        facts = {"A-1": {"status": "confirmed"}}
        self.assertEqual(self._check("<!-- facts: A-1, A-2 -->\n", {"A-1": {"status": "confirmed"}, "A-2": {"status": "migrated"}}), [])


class UnusedFactTest(unittest.TestCase):
    def test_confirmed_but_unused(self):
        facts = {"A-1": {"status": "confirmed"}}
        warnings = check_report.check_unused(facts, {})
        self.assertTrue(any("A-1" in warning for warning in warnings))

    def test_blocked_fact_is_not_warned(self):
        facts = {"A-1": {"status": "blocked"}}
        self.assertEqual(check_report.check_unused(facts, {}), [])

    def test_used_fact_is_not_warned(self):
        facts = {"A-1": {"status": "confirmed"}}
        self.assertEqual(check_report.check_unused(facts, {"A-1": {"NTO.md"}}), [])


class DuplicateStatementTest(unittest.TestCase):
    def test_same_statement_is_warned(self):
        facts = {
            "A-1": {"statement": "mAP@0,5 у OWLv2"},
            "A-2": {"statement": "mAP@0,5  у OWLv2 "},
        }
        warnings = check_report.check_duplicate_statements(facts)
        self.assertTrue(any("A-1, A-2" in warning for warning in warnings))

    def test_refined_statement_passes(self):
        facts = {
            "A-1": {"statement": "mAP@0,5 у OWLv2 по вариантам"},
            "A-2": {"statement": "mAP@0,5 у OWLv2 по брендам"},
        }
        self.assertEqual(check_report.check_duplicate_statements(facts), [])

    def test_repository_registry_has_no_duplicates(self):
        self.assertEqual(check_report.check_duplicate_statements(render.load_facts()), [])


class DocumentsTest(unittest.TestCase):
    def test_output_names_cover_docx_sources(self):
        stems = {Path(name).stem for name in documents.DOCX_SOURCES}
        self.assertEqual(stems - set(documents.OUTPUT_NAMES), set())

    def test_output_names_are_unique(self):
        targets = list(documents.OUTPUT_NAMES.values())
        self.assertEqual(len(targets), len(set(targets)))

    def test_repository_documents_are_consistent(self):
        self.assertEqual(check_report.check_documents(), [])


class StrictGapTest(unittest.TestCase):
    def test_gap_is_detected(self):
        import assemble_docx

        self.assertTrue(assemble_docx.GAP.search("{{ gap: нет данных }}"))
        self.assertFalse(assemble_docx.MARKER.search("{{ gap: нет данных }}"))


if __name__ == "__main__":
    unittest.main()
