"""Unit tests for scripts/research/import_rfw_bins.py (no torch, no data)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "research"))

from import_rfw_bins import ARCFACE_DST, landmark_line, pair_rows, race_from_bin  # noqa: E402


class TestRaceName(unittest.TestCase):
    def test_strips_suffix(self):
        self.assertEqual(race_from_bin(Path("African_test.bin")), "African")


class TestPairRows(unittest.TestCase):
    def test_positive_and_negative(self):
        rows, files = pair_rows([True, False])
        self.assertEqual(rows[0], ("p00000", "1", "2"))
        self.assertEqual(rows[1], ("a00001", "1", "b00001", "1"))
        self.assertEqual(files, [("p00000", 1), ("p00000", 2), ("a00001", 1), ("b00001", 1)])

    def test_counts_match_images(self):
        labels = [True, False, True, False, False]
        rows, files = pair_rows(labels)
        self.assertEqual(len(files), 2 * len(labels))
        self.assertEqual(len(rows), len(labels))

    def test_pids_are_unique(self):
        rows, _files = pair_rows([True] * 5)
        pids = [row[0] for row in rows]
        self.assertEqual(len(pids), len(set(pids)))


class TestLandmarks(unittest.TestCase):
    def test_format(self):
        line = landmark_line("p00000_0001.jpg")
        parts = line.split("\t")
        self.assertEqual(parts[0], "p00000_0001.jpg")
        self.assertEqual(len(parts), 12)
        self.assertAlmostEqual(float(parts[2]), ARCFACE_DST[0][0], places=3)
        self.assertAlmostEqual(float(parts[11]), ARCFACE_DST[-1][1], places=3)


if __name__ == "__main__":
    unittest.main()
