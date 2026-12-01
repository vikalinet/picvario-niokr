"""Тесты оркестратора полного перепрогона: порядок, сиды и блокировки."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "research"))

import run_all  # noqa: E402


class RunAllTest(unittest.TestCase):
    def test_registry_order_starts_with_smoke_and_l01(self):
        registry = run_all.load_registry()
        entries = run_all.select_entries(registry, [], None)
        ids = [entry["id"] for entry in entries]
        self.assertEqual(ids[:2], ["L00", "L01"])
        self.assertIn("F01", ids)
        self.assertLess(ids.index("L01"), ids.index("L02"))
        self.assertLess(ids.index("F01"), ids.index("F02"))

    def test_only_and_domain_filters(self):
        registry = run_all.load_registry()
        only = run_all.select_entries(registry, ["L01", "F01"], None)
        self.assertEqual([entry["id"] for entry in only], ["L01", "F01"])
        faces = run_all.select_entries(registry, [], "faces")
        self.assertTrue(all(entry["domain"] == "faces" for entry in faces))

    def test_blocked_experiments_are_reported(self):
        registry = run_all.load_registry()
        by_id = {entry["id"]: entry for entry in registry["experiments"]}
        self.assertTrue(run_all.prerequisites(by_id["F08"]))
        self.assertIn("F08", run_all.BLOCKED)


if __name__ == "__main__":
    unittest.main()
