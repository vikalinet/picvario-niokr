"""Unit tests for scripts/research/summarize_l09.py (no torch)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "research"))

from summarize_l09 import bootstrap_delta  # noqa: E402


def prediction(file, label, score, bbox=(0, 0, 10, 10)):
    return {"file": file, "bbox": list(bbox), "class_name": label, "score": score}


class TestBootstrapDelta(unittest.TestCase):
    def test_identical_runs_zero(self):
        truth = {"a.jpg": [{"label": "adidas", "bbox": [0, 0, 10, 10]}]}
        rows = [prediction("a.jpg", "adidas", 2.0)]
        result = bootstrap_delta(rows, rows, truth, samples=30, seed=1)
        self.assertAlmostEqual(result["mean"], 0.0)
        self.assertEqual(result["share_better"], 0.0)

    def test_better_second_is_positive(self):
        truth = {
            "a.jpg": [{"label": "adidas", "bbox": [0, 0, 10, 10]}],
            "b.jpg": [{"label": "nike", "bbox": [0, 0, 10, 10]}],
        }
        weak = [prediction("a.jpg", "adidas", 1.0)]
        strong = [prediction("a.jpg", "adidas", 1.0), prediction("b.jpg", "nike", 2.0)]
        result = bootstrap_delta(weak, strong, truth, samples=50, seed=1)
        self.assertGreater(result["mean"], 0.0)

    def test_interval_bounds_ordered(self):
        truth = {"a.jpg": [{"label": "adidas", "bbox": [0, 0, 10, 10]}]}
        first = [prediction("a.jpg", "adidas", 1.0)]
        second = [prediction("a.jpg", "adidas", 1.0), prediction("a.jpg", "nike", 0.5)]
        result = bootstrap_delta(first, second, truth, samples=40, seed=1)
        self.assertLessEqual(result["p2_5"], result["p97_5"])


if __name__ == "__main__":
    unittest.main()
