"""Unit tests for scripts/research/calibrate_fpr_threshold.py (no torch)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "research"))

from calibrate_fpr_threshold import choose_threshold, fpr_on, split_files  # noqa: E402


def prediction(file, score):
    return {"file": file, "bbox": [0, 0, 10, 10], "class_name": "adidas", "score": score}


class TestSplit(unittest.TestCase):
    def test_deterministic_and_disjoint(self):
        files = [f"picsum_{index:04d}.jpg" for index in range(100)]
        first, second = split_files(files, 0.5, 7)
        self.assertEqual(len(first), 50)
        self.assertEqual(len(second), 50)
        self.assertEqual(set(first) & set(second), set())
        self.assertEqual(first, split_files(list(reversed(files)), 0.5, 7)[0])

    def test_share(self):
        files = [f"f{index}.jpg" for index in range(10)]
        first, second = split_files(files, 0.3, 7)
        self.assertEqual(len(first), 3)
        self.assertEqual(len(second), 7)


class TestThreshold(unittest.TestCase):
    def test_picks_minimal_threshold_within_target(self):
        negatives = [
            prediction("a.jpg", 2.0),
            prediction("b.jpg", 1.0),
            prediction("c.jpg", 0.5),
        ]
        calibration = {"a.jpg", "b.jpg", "c.jpg"}
        threshold, flagged = choose_threshold(negatives, calibration, target=0.67)
        self.assertLessEqual(flagged / len(calibration), 0.67)
        self.assertEqual(threshold, 1.0)

    def test_high_threshold_clears_all(self):
        negatives = [prediction("a.jpg", 1.0)]
        threshold, flagged = choose_threshold(negatives, {"a.jpg"}, target=0.02)
        self.assertEqual(flagged, 1)
        self.assertEqual(threshold, 1.0)


class TestFpr(unittest.TestCase):
    def test_counts_unique_files(self):
        predictions = [prediction("a.jpg", 1.0), prediction("a.jpg", 0.5), prediction("b.jpg", 0.9)]
        flagged, fpr = fpr_on(predictions, {"a.jpg", "b.jpg", "c.jpg", "d.jpg"})
        self.assertEqual(flagged, 2)
        self.assertEqual(fpr, 0.5)


if __name__ == "__main__":
    unittest.main()
