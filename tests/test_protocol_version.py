"""Согласованность protocol_version между источниками.

protocol_version обязан быть одинаковым в константах, реестре, реестре доменов
и каждой спеке. Если версия разъедётся, пересборка сводки по другой методике
пройдёт незамеченной: число останется тем же, но получит другой смысл.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from niokr.domains import get  # noqa: E402

EXPECTED_VERSION = "v1"


class ProtocolVersionTest(unittest.TestCase):
    def test_domain_registry_has_version(self):
        for name in ("logos", "faces"):
            self.assertEqual(get(name).protocol_version, EXPECTED_VERSION, name)

    def test_constants_have_version(self):
        for name in ("logos", "faces"):
            constants_path = ROOT / get(name).constants
            constants = json.loads(constants_path.read_text(encoding="utf-8"))
            self.assertEqual(constants.get("protocol_version"), EXPECTED_VERSION, name)

    def test_registry_domains_have_version(self):
        registry = json.loads((ROOT / "experiments" / "registry.json").read_text(encoding="utf-8"))
        for name in ("logos", "faces"):
            entry = registry.get("domains", {}).get(name, {})
            self.assertEqual(entry.get("protocol_version"), EXPECTED_VERSION, f"registry.{name}")

    def test_all_specs_have_version(self):
        for name in ("logos", "faces"):
            spec_dir = ROOT / "experiments" / name
            specs = sorted(spec_dir.glob("*/experiment.json"))
            self.assertTrue(specs, f"нет спек в {name}")
            for spec_path in specs:
                spec = json.loads(spec_path.read_text(encoding="utf-8"))
                self.assertEqual(
                    spec.get("protocol_version"),
                    EXPECTED_VERSION,
                    f"{spec_path.parent.name} ({name})",
                )

    def test_template_and_generator_carry_version(self):
        """Новая спека обязана рождаться с версией: шаблон и new_experiment.py."""
        template = json.loads(
            (ROOT / "experiments" / "_template" / "experiment.json").read_text(encoding="utf-8")
        )
        self.assertEqual(template.get("protocol_version"), EXPECTED_VERSION)
        source = (ROOT / "scripts" / "research" / "new_experiment.py").read_text(encoding="utf-8")
        self.assertIn("protocol_version", source)


if __name__ == "__main__":
    unittest.main()
