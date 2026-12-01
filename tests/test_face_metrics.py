"""Тесты метрик домена «лица» на синтетических данных.

Проверяется то, что легко сломать незаметно: порог при заданном FAR,
разрыв по подгруппам (нельзя считать пустую подгруппу нулём), Recall@K.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from face_service.metrics import (  # noqa: E402
    open_set_rates,
    recall_at_k,
    subgroup_gap,
    tar_at_far,
    tar_by_subgroup,
    threshold_at_far,
)


class ThresholdTests(unittest.TestCase):
    def test_threshold_keeps_far_at_or_below_target(self):
        impostor = np.linspace(0.0, 1.0, 1000)
        threshold = threshold_at_far(impostor, 1e-2)
        actual = float((impostor >= threshold).mean())
        self.assertLessEqual(actual, 1e-2)
        self.assertGreater(actual, 0.0)

    def test_empty_impostor_is_error(self):
        with self.assertRaises(ValueError):
            threshold_at_far(np.array([]), 1e-3)

    def test_tar_monotonic_in_far(self):
        rng = np.random.default_rng(7)
        genuine = rng.normal(0.7, 0.1, 500)
        impostor = rng.normal(0.2, 0.1, 5000)
        values = [tar_at_far(genuine, impostor, far) for far in (1e-4, 1e-3, 1e-2)]
        self.assertLessEqual(values[0], values[1])
        self.assertLessEqual(values[1], values[2])


class SubgroupTests(unittest.TestCase):
    def test_gap_is_in_percentage_points(self):
        self.assertEqual(subgroup_gap({"a": 0.95, "b": 0.80}), 15.0)

    def test_gap_ignores_empty_groups(self):
        self.assertEqual(subgroup_gap({"a": 0.95, "b": None, "c": 0.90}), 5.0)

    def test_gap_undefined_with_single_group(self):
        self.assertIsNone(subgroup_gap({"a": 0.95, "b": None}))

    def test_per_subgroup_uses_shared_threshold(self):
        """Порог общий для всех подгрупп: иначе разрыв исчез бы по построению."""
        genuine = np.array([0.90, 0.85, 0.20, 0.10])
        impostor = np.linspace(0.0, 0.5, 1000)
        subgroup = np.array(["a", "a", "b", "b"])
        per_group = tar_by_subgroup(genuine, impostor, subgroup, 1e-2)
        self.assertEqual(set(per_group), {"a", "b"})
        self.assertEqual(per_group["a"], 1.0)
        self.assertEqual(per_group["b"], 0.0)
        self.assertEqual(subgroup_gap(per_group), 100.0)


class IdentificationTests(unittest.TestCase):
    def test_recall_at_k_perfect_gallery(self):
        gallery = np.eye(4)
        query = np.eye(4)
        ids = np.arange(4)
        self.assertEqual(recall_at_k(query, gallery, ids, ids, 1), 1.0)

    def test_recall_at_k_counts_only_within_k(self):
        gallery = np.eye(4)
        query = np.eye(4)
        ids = np.arange(4)
        self.assertEqual(recall_at_k(query, gallery, ids, np.array([1, 2, 3, 0]), 1), 0.0)

    def test_empty_gallery_is_error(self):
        with self.assertRaises(ValueError):
            recall_at_k(np.eye(2), np.zeros((0, 2)), np.array([0, 1]), np.array([]), 1)


class OpenSetTests(unittest.TestCase):
    def test_open_set_reports_fpir_at_target(self):
        rng = np.random.default_rng(7)
        genuine = rng.normal(0.7, 0.1, 400)
        impostor = rng.normal(0.2, 0.1, 4000)
        rates = open_set_rates(genuine, impostor, 0.01)
        self.assertLessEqual(rates["fpir"], 0.01)
        self.assertGreater(rates["dir"], 0.5)


if __name__ == "__main__":
    unittest.main()
