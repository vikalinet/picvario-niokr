"""Тесты реестра доменов: префиксы ID, метрики, определение домена по пути.

Реестр — единственное место, где перечислены различия доменов. Если он
сломается, контур начнёт считать лица метрикой логотипов, а это не поймает
ни один тест метрик.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from niokr.domains import DOMAINS, all_domains, detect, from_experiment, get, known_metric  # noqa: E402


class RegistryTests(unittest.TestCase):
    def test_both_domains_present(self):
        self.assertEqual({d.id for d in all_domains()}, {"logos", "faces"})

    def test_primary_metrics_differ(self):
        self.assertNotEqual(get("logos").primary_metric, get("faces").primary_metric)

    def test_experiment_id_uses_prefix(self):
        self.assertEqual(get("logos").experiment_id(1), "L01")
        self.assertEqual(get("faces").experiment_id(12), "F12")

    def test_unknown_domain_raises(self):
        with self.assertRaises(KeyError):
            get("video")


class DetectionTests(unittest.TestCase):
    def test_detect_by_path(self):
        self.assertEqual(detect("experiments/faces/F01_target_tar").id, "faces")
        self.assertEqual(detect(Path("experiments/logos/L00_smoke")).id, "logos")

    def test_detect_by_spec_field(self):
        domain = from_experiment("experiments/faces/F01_target_tar", {"domain": "faces"})
        self.assertEqual(domain.id, "faces")

    def test_detect_by_id_prefix_when_path_is_unknown(self):
        domain = from_experiment("somewhere/else", {"id": "F03"})
        self.assertEqual(domain.id, "faces")

    def test_defaults_to_logos(self):
        self.assertEqual(from_experiment("somewhere/else", {}).id, "logos")


class MetricOwnershipTests(unittest.TestCase):
    def test_logo_metric_not_claimed_by_faces(self):
        self.assertTrue(known_metric(get("logos"), "mAP@0.5 (VOC)"))
        self.assertFalse(known_metric(get("faces"), "mAP@0.5 (VOC)"))

    def test_face_metric_not_claimed_by_logos(self):
        self.assertTrue(known_metric(get("faces"), "TAR@FAR=1e-3"))
        self.assertFalse(known_metric(get("logos"), "TAR@FAR=1e-3"))

    def test_faces_have_subgroups_logos_do_not(self):
        self.assertEqual(len(DOMAINS["faces"].subgroups), 8)
        self.assertEqual(DOMAINS["logos"].subgroups, ())


if __name__ == "__main__":
    unittest.main()
