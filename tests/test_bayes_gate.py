"""Unit tests for scripts/research/bayes_gate.py (no torch, no GPU)."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "research"))

from bayes_gate import (  # noqa: E402
    baseline_keep,
    bayes_probability,
    bootstrap_difference,
    fit_logistic,
    rows_from,
    score_on,
    sigmoid,
)


def prediction(file, bbox, label, score, margin=0.5, logoness=0.05, objectness=0.9, text=0.2):
    return {
        "file": file,
        "bbox": bbox,
        "class_name": label,
        "score": score,
        "margin": margin,
        "logoness": logoness,
        "objectness": objectness,
        "text_score": text,
    }


class TestLogistic(unittest.TestCase):
    def test_sigmoid(self):
        self.assertAlmostEqual(sigmoid(0.0), 0.5)
        self.assertGreater(sigmoid(5.0), 0.99)

    def test_fit_recovers_positive_slope(self):
        values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
        labels = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
        a, _b = fit_logistic(values, labels)
        self.assertGreater(a, 0.0)

    def test_single_class_degrades_to_constant(self):
        self.assertEqual(fit_logistic([0.1, 0.2, 0.3], [1, 1, 1]), (0.0, 0.0))


class TestRows(unittest.TestCase):
    def test_cover_and_tp(self):
        truth = {"a.jpg": [{"label": "adidas", "bbox": [0, 0, 10, 10]}]}
        rows = rows_from(
            [
                prediction("a.jpg", [0, 0, 10, 10], "adidas", 1.0),
                prediction("a.jpg", [0, 0, 10, 10], "nike", 1.0),
                prediction("a.jpg", [50, 50, 10, 10], "adidas", 1.0),
            ],
            truth,
        )
        self.assertEqual([(row["cover"], row["tp"]) for row in rows], [(True, True), (True, False), (False, False)])

    def test_similarity_taken_from_score(self):
        rows = rows_from([prediction("a.jpg", [0, 0, 10, 10], "adidas", 1.75)], {})
        self.assertAlmostEqual(rows[0]["similarity"], 1.75)


class TestScoreOn(unittest.TestCase):
    def test_counts(self):
        truth = {"a.jpg": [{"label": "adidas", "bbox": [0, 0, 10, 10]}]}
        rows = rows_from(
            [
                prediction("a.jpg", [0, 0, 10, 10], "adidas", 2.0),
                prediction("a.jpg", [50, 50, 10, 10], "nike", 1.0),
            ],
            truth,
        )
        result = score_on(rows, truth, lambda row: True, lambda row: row["similarity"])
        self.assertEqual(result["predictions"], 2)
        self.assertEqual(result["false_positives"], 1)
        self.assertAlmostEqual(result["recall"], 1.0)

    def test_baseline_rule_filters(self):
        row = {"margin": 0.05, "logoness": 0.05, "similarity": 1.0}
        self.assertFalse(baseline_keep(row))
        row["margin"] = 0.2
        self.assertTrue(baseline_keep(row))


class TestBayes(unittest.TestCase):
    def test_more_evidence_gives_higher_probability(self):
        cues = {"similarity": (2.0, 0.0)}
        prior = 0.0
        low = bayes_probability({"similarity": 0.1}, cues, prior)
        high = bayes_probability({"similarity": 0.9}, cues, prior)
        self.assertGreater(high, low)

    def test_bootstrap_identical_rules_centered_at_zero(self):
        truth = {"a.jpg": [{"label": "adidas", "bbox": [0, 0, 10, 10]}]}
        rows = rows_from([prediction("a.jpg", [0, 0, 10, 10], "adidas", 2.0)], truth)
        rule = (lambda row: True, lambda row: row["similarity"])
        result = bootstrap_difference(rows, truth, rule, rule, samples=50, seed=1)
        self.assertAlmostEqual(result["mean"], 0.0)
        self.assertEqual(result["share_better"], 0.0)


if __name__ == "__main__":
    unittest.main()
