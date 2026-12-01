"""Unit tests for scripts/research/tune_threshold_dev.py (no torch)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "research"))

from tune_threshold_dev import evaluate, filter_at, grid, score_of  # noqa: E402


def prediction(file, bbox, label, final_score):
    return {"file": file, "bbox": bbox, "class_name": label, "score": final_score, "final_score": final_score}


class TestHelpers(unittest.TestCase):
    def test_score_prefers_final(self):
        self.assertEqual(score_of({"score": 1.0, "final_score": 2.0}), 2.0)
        self.assertEqual(score_of({"score": 1.5}), 1.5)

    def test_filter_at(self):
        rows = [prediction("a.jpg", [0, 0, 1, 1], "adidas", 1.0), prediction("a.jpg", [0, 0, 1, 1], "adidas", 2.0)]
        self.assertEqual(len(filter_at(rows, 1.5)), 1)
        self.assertEqual(len(filter_at(rows, 2.0)), 1)

    def test_grid_includes_zero_and_rounds(self):
        values = grid([1.0, 1.3], 0.05)
        self.assertEqual(values[0], 0.0)
        self.assertTrue(all(round(value, 2) == value for value in values))


class TestEvaluate(unittest.TestCase):
    def test_perfect_prediction(self):
        truth = {"a.jpg": [{"label": "adidas", "bbox": [0, 0, 10, 10]}]}
        rows = [prediction("a.jpg", [0, 0, 10, 10], "adidas", 2.0)]
        result = evaluate(rows, truth, 1.0)
        self.assertAlmostEqual(result["brand_mAP@0.5"], 1.0)
        self.assertAlmostEqual(result["precision"], 1.0)
        self.assertAlmostEqual(result["recall"], 1.0)

    def test_threshold_removes_everything(self):
        truth = {"a.jpg": [{"label": "adidas", "bbox": [0, 0, 10, 10]}]}
        rows = [prediction("a.jpg", [0, 0, 10, 10], "adidas", 2.0)]
        result = evaluate(rows, truth, 3.0)
        self.assertEqual(result["predictions"], 0)
        self.assertEqual(result["recall"], 0.0)

    def test_brand_level_merges_variants(self):
        truth = {"a.jpg": [{"label": "adidas_text", "bbox": [0, 0, 10, 10]}]}
        rows = [prediction("a.jpg", [0, 0, 10, 10], "adidas", 2.0)]
        result = evaluate(rows, truth, 1.0)
        self.assertAlmostEqual(result["brand_mAP@0.5"], 1.0)


if __name__ == "__main__":
    unittest.main()
