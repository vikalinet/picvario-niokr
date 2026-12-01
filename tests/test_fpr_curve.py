"""Unit tests for scripts/research/fpr_curve.py (pure functions, no torch)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "research"))

from fpr_curve import build_nodes, sample  # noqa: E402


def prediction(file, bbox, label, score):
    return {"file": file, "bbox": bbox, "class_name": label, "score": score}


class TestBuildNodes(unittest.TestCase):
    def test_perfect_match(self):
        truth = {"a.jpg": [{"label": "adidas", "bbox": [0, 0, 10, 10]}]}
        nodes = build_nodes(
            [prediction("a.jpg", [0, 0, 10, 10], "adidas", 2.0)],
            truth,
            [],
            negative_images=0,
            iou_threshold=0.5,
        )
        self.assertAlmostEqual(nodes[-1]["recall"], 1.0)
        self.assertAlmostEqual(nodes[-1]["precision"], 1.0)
        self.assertEqual(nodes[-1]["FPR_photo"], 0.0)

    def test_false_positive_above_true_positive(self):
        truth = {"a.jpg": [{"label": "adidas", "bbox": [0, 0, 10, 10]}]}
        nodes = build_nodes(
            [
                prediction("a.jpg", [50, 50, 10, 10], "nike", 3.0),
                prediction("a.jpg", [0, 0, 10, 10], "adidas", 2.0),
            ],
            truth,
            [],
            negative_images=0,
            iou_threshold=0.5,
        )
        self.assertAlmostEqual(nodes[0]["precision"], 0.0)
        self.assertAlmostEqual(nodes[0]["FPR_photo"], 0.0)
        self.assertAlmostEqual(nodes[-1]["recall"], 1.0)
        self.assertAlmostEqual(nodes[-1]["precision"], 0.5)

    def test_wrong_class_does_not_match(self):
        truth = {"a.jpg": [{"label": "adidas", "bbox": [0, 0, 10, 10]}]}
        nodes = build_nodes(
            [prediction("a.jpg", [0, 0, 10, 10], "nike", 2.0)],
            truth,
            [],
            negative_images=0,
            iou_threshold=0.5,
        )
        self.assertAlmostEqual(nodes[-1]["recall"], 0.0)
        self.assertAlmostEqual(nodes[-1]["precision"], 0.0)

    def test_negative_photo_fpr(self):
        truth = {"a.jpg": [{"label": "adidas", "bbox": [0, 0, 10, 10]}]}
        negatives = [
            prediction("clean1.jpg", [0, 0, 10, 10], "nike", 2.5),
            prediction("clean1.jpg", [20, 20, 10, 10], "nike", 1.0),
        ]
        nodes = build_nodes(
            [prediction("a.jpg", [0, 0, 10, 10], "adidas", 2.0)],
            truth,
            negatives,
            negative_images=2,
            iou_threshold=0.5,
        )
        self.assertAlmostEqual(nodes[0]["FPR_photo"], 0.5)
        self.assertAlmostEqual(nodes[-1]["FPR_photo"], 0.5)

    def test_monotone_curve(self):
        truth = {"a.jpg": [{"label": "adidas", "bbox": [0, 0, 10, 10]}]}
        nodes = build_nodes(
            [
                prediction("a.jpg", [0, 0, 10, 10], "adidas", 3.0),
                prediction("a.jpg", [50, 50, 10, 10], "nike", 2.0),
                prediction("a.jpg", [0, 0, 10, 10], "adidas", 1.0),
            ],
            truth,
            [prediction("clean.jpg", [0, 0, 10, 10], "nike", 2.5)],
            negative_images=1,
            iou_threshold=0.5,
        )
        thresholds = [node["threshold"] for node in nodes]
        self.assertEqual(thresholds, sorted(thresholds, reverse=True))
        recalls = [node["recall"] for node in nodes]
        self.assertEqual(recalls, sorted(recalls))
        fpr = [node["FPR_photo"] for node in nodes]
        self.assertEqual(fpr, sorted(fpr))


class TestSample(unittest.TestCase):
    def test_keeps_ends(self):
        nodes = [{"threshold": float(index)} for index in range(1000)]
        picked = sample(nodes, limit=10)
        self.assertEqual(len(picked), 10)
        self.assertEqual(picked[0], nodes[0])
        self.assertEqual(picked[-1], nodes[-1])

    def test_short_list_unchanged(self):
        nodes = [{"threshold": 1.0}]
        self.assertEqual(sample(nodes, limit=10), nodes)


if __name__ == "__main__":
    unittest.main()
