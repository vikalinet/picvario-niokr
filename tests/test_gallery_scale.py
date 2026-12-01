"""Unit tests for scripts/research/gallery_scale_utils.py (no torch)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "research"))

from gallery_scale_utils import bootstrap_difference, parse_logo_brand, select_distractor_brands  # noqa: E402


class TestParseBrand(unittest.TestCase):
    def test_simple(self):
        self.assertEqual(parse_logo_brand("adidas-3.jpg"), "adidas")

    def test_hyphen_inside_brand(self):
        self.assertEqual(parse_logo_brand("01_the_one-1.jpg"), "01_the_one")

    def test_without_suffix(self):
        self.assertEqual(parse_logo_brand("brand.jpg"), "brand")


class TestSelectBrands(unittest.TestCase):
    def test_excludes(self):
        brands = ["a", "b", "c"]
        self.assertNotIn("b", select_distractor_brands(brands, {"b"}, 2, seed=7))

    def test_deterministic(self):
        brands = [f"brand{index}" for index in range(20)]
        first = select_distractor_brands(brands, set(), 5, seed=7)
        second = select_distractor_brands(list(reversed(brands)), set(), 5, seed=7)
        self.assertEqual(first, second)

    def test_nested(self):
        brands = [f"brand{index}" for index in range(100)]
        small = select_distractor_brands(brands, set(), 10, seed=7)
        large = select_distractor_brands(brands, set(), 50, seed=7)
        self.assertEqual(small, large[:10])

    def test_count_larger_than_pool(self):
        brands = ["a", "b"]
        self.assertEqual(len(select_distractor_brands(brands, set(), 10, seed=7)), 2)


class TestBootstrapDifference(unittest.TestCase):
    def test_identical_predictions_zero(self):
        truth = {"a.jpg": [{"label": "adidas", "bbox": [0, 0, 10, 10]}]}
        rows = [{"file": "a.jpg", "bbox": [0, 0, 10, 10], "class_name": "adidas", "score": 1.0}]
        result = bootstrap_difference(rows, rows, truth, samples=20, seed=1)
        self.assertAlmostEqual(result["mean"], 0.0)
        self.assertEqual(result["share_better"], 0.0)

    def test_degraded_second_is_negative(self):
        truth = {
            "a.jpg": [{"label": "adidas", "bbox": [0, 0, 10, 10]}],
            "b.jpg": [{"label": "nike", "bbox": [0, 0, 10, 10]}],
        }
        good = [
            {"file": "a.jpg", "bbox": [0, 0, 10, 10], "class_name": "adidas", "score": 1.0},
            {"file": "b.jpg", "bbox": [0, 0, 10, 10], "class_name": "nike", "score": 1.0},
        ]
        bad = [
            {"file": "a.jpg", "bbox": [0, 0, 10, 10], "class_name": "adidas", "score": 1.0},
            {"file": "b.jpg", "bbox": [0, 0, 10, 10], "class_name": "adidas", "score": 1.0},
        ]
        result = bootstrap_difference(good, bad, truth, samples=40, seed=1)
        self.assertLess(result["mean"], 0.0)


if __name__ == "__main__":
    unittest.main()
