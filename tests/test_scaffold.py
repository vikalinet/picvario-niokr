"""Тесты каркаса экспериментов: имена метрик и скрипты запуска.

Дефекты каркаса дешевле ловить здесь, чем на прогоне: неверный ключ метрики
молча выбрасывает её из сводки, а неверный путь в run.sh роняет прогон после
проверки констант.
"""

from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import measure_faces  # noqa: E402


class FarLabelTest(unittest.TestCase):
    """Ключ метрики должен совпадать с тем, что записан в константах домена."""

    def test_primary_far_matches_constants(self):
        """far_label(far_primary) даёт ровно ту строку, что в metrics.primary.

        Здесь два независимых места констант: число FAR и имя метрики. Если они
        разойдутся, метрика из прогона не совпадёт с именем в отчёте и молча
        выпадет из сводки.
        """
        constants = json.loads((ROOT / "config" / "faces" / "constants.json").read_text(encoding="utf-8"))
        far = constants["measurement"]["far_primary"]
        primary = constants["metrics"]["primary"]
        self.assertEqual(primary, f"TAR@FAR={measure_faces.far_label(far)}")

    def test_does_not_print_plain_decimal(self):
        self.assertNotIn(".", measure_faces.far_label(1e-3))

    def test_roundtrip_for_other_values(self):
        self.assertEqual(measure_faces.far_label(1e-2), "1e-2")
        self.assertEqual(measure_faces.far_label(1e-4), "1e-4")


class RunScriptTest(unittest.TestCase):
    """run.sh должен подниматься до корня репозитория из своей папки."""

    def test_cd_reaches_repository_root(self):
        scripts = sorted(ROOT.glob("experiments/*/*/run.sh"))
        self.assertTrue(scripts, "нет ни одного run.sh")
        for script in scripts:
            text = script.read_text(encoding="utf-8")
            depth = script.relative_to(ROOT).parts
            expected = "/".join(".." for _ in range(len(depth) - 1))
            self.assertIn(
                f'cd "$(dirname "$0")/{expected}"',
                text,
                f"{script}: cd должен поднимать на {len(depth) - 1} уровня до корня",
            )

    def test_faces_scripts_require_data_paths(self):
        for script in sorted(ROOT.glob("experiments/faces/*/run.sh")):
            text = script.read_text(encoding="utf-8")
            if script.parent.name.startswith("F04"):
                self.assertIn("data/raw/rfw", text, f"{script}: нет проверки RFW")
                continue
            if script.parent.name.startswith("F11"):
                self.assertIn("landmarks", text, f"{script}: нет landmarks.npz")
                self.assertIn("BFW_PAIRS", text, f"{script}: нет проверки BFW_PAIRS")
                continue
            if script.parent.name.startswith("F12"):
                self.assertIn("BFW_PAIRS", text, f"{script}: нет проверки BFW_PAIRS")
                continue
            if script.parent.name.startswith("F03"):
                self.assertIn("BFW_PAIRS", text, f"{script}: нет проверки BFW_PAIRS")
                continue
            if script.parent.name.startswith("F14"):
                self.assertIn("measure_faces_subgroups.py", text, f"{script}: нет своего скрипта")
                continue
            if script.parent.name.startswith("F09"):
                self.assertIn("BFW_PAIRS", text, f"{script}: нет проверки BFW_PAIRS")
                self.assertIn("landmarks", text, f"{script}: нет landmarks.npz")
                continue
            self.assertIn("BFW_EMB", text, f"{script}: нет проверки BFW_EMB")
            self.assertIn("BFW_PAIRS", text, f"{script}: нет проверки BFW_PAIRS")

    def test_faces_scripts_pass_experiment_flag(self):
        """measure_faces.py должен получать --experiment: из него берутся shots и seed."""
        for script in sorted(ROOT.glob("experiments/faces/*/run.sh")):
            if script.parent.name.startswith(("F03", "F04", "F14")):
                continue
            text = script.read_text(encoding="utf-8")
            self.assertIn("measure_faces.py --experiment", text, script.name)


class MeasureFacesCliTest(unittest.TestCase):
    def test_has_experiment_flag(self):
        """Все run.sh передают --experiment, значит флаг обязан существовать."""
        source = (ROOT / "scripts" / "measure_faces.py").read_text(encoding="utf-8")
        self.assertIn('"--experiment"', source)


class ScaffoldConsistencyTest(unittest.TestCase):
    def test_every_experiment_has_spec(self):
        for script in sorted(ROOT.glob("experiments/*/*/experiment.json")):
            spec = json.loads(script.read_text(encoding="utf-8"))
            self.assertIn("domain", spec, script)
            self.assertIn(spec["domain"], ("logos", "faces"), script)
            self.assertTrue(re.fullmatch(r"[LF]\d{2}", spec["id"]), script)

    def test_registry_ids_match_directories(self):
        registry = json.loads((ROOT / "experiments" / "registry.json").read_text(encoding="utf-8"))
        known = {spec["id"] for spec in registry["experiments"]}
        on_disk = {path.name.split("_")[0] for path in ROOT.glob("experiments/*/[LF]*_*")}
        self.assertEqual(known, on_disk)

    def test_faces_specs_use_people_limit(self):
        """У лиц единица анализа — человек, поэтому лимит подвыборки задаётся людьми.

        `images_limit` читался как «изображения», хотя скрипт берёт первые N
        людей: на BFW 25 снимков на человека, и разница в 25 раз меняет смысл
        прогона.
        """
        for path in sorted(ROOT.glob("experiments/faces/*/experiment.json")):
            spec = json.loads(path.read_text(encoding="utf-8"))
            self.assertNotIn("images_limit", spec, f"{path}: у лиц лимит задаётся людьми")
            if "people_limit" in spec:
                self.assertGreater(spec["people_limit"], 0, path)

    def test_faces_specs_do_not_claim_unavailable_coverage(self):
        """Спека не должна обещать подгруппы или интервалы, которых прогон не даёт."""
        spec = json.loads(
            (ROOT / "experiments" / "faces" / "F00_smoke" / "experiment.json").read_text(encoding="utf-8")
        )
        self.assertNotIn("200 человек", spec["estimand"])
        self.assertIn("одна подгруппа", spec["estimand"])


if __name__ == "__main__":
    unittest.main()
