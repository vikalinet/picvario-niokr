"""Unit tests for logo_service.metrics (pure functions, no torch)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from logo_service.metrics import (  # noqa: E402
    ap_by_size,
    average_precision,
    extended,
    iou,
    image_level_map,
    match,
    mean_ap,
)


class TestIoU(unittest.TestCase):
    def test_identical(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)

    def test_no_overlap(self):
        self.assertEqual(iou((0, 0, 10, 10), (20, 20, 10, 10)), 0.0)

    def test_touching_edges(self):
        self.assertEqual(iou((0, 0, 10, 10), (10, 0, 10, 10)), 0.0)

    def test_partial(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (5, 0, 10, 10)), 1 / 3)

    def test_contained(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (0, 0, 5, 5)), 25 / 100)


class TestAveragePrecision(unittest.TestCase):
    def test_no_positives(self):
        for style in ("plain", "voc", "coco"):
            self.assertEqual(average_precision([False], 0, style), 0.0)

    def test_perfect_all_styles(self):
        for style in ("plain", "voc", "coco"):
            self.assertAlmostEqual(average_precision([True, True, True], 3, style), 1.0)

    def test_all_false(self):
        for style in ("plain", "voc", "coco"):
            self.assertEqual(average_precision([False, False], 1, style), 0.0)

    def test_single_hit(self):
        self.assertAlmostEqual(average_precision([True], 1, "voc"), 1.0)

    def test_voc_envelope_exceeds_plain(self):
        hits = [True, False, True, True]
        plain = average_precision(hits, 3, "plain")
        voc = average_precision(hits, 3, "voc")
        self.assertAlmostEqual(plain, 29 / 36, places=6)
        self.assertAlmostEqual(voc, 5 / 6, places=6)
        self.assertGreater(voc, plain)

    def test_tp_before_fp_is_perfect(self):
        self.assertAlmostEqual(average_precision([True, True, True, False], 3, "voc"), 1.0)


class TestMatch(unittest.TestCase):
    def test_correct_hit(self):
        preds = [{"file": "a.jpg", "bbox": [0, 0, 10, 10], "class_name": "bmw", "score": 0.9}]
        truth = {"a.jpg": [{"label": "bmw", "bbox": [0, 0, 10, 10]}]}
        matched, closed = match(preds, truth, 0.5)
        self.assertEqual(len(matched), 1)
        self.assertTrue(matched[0][1])
        self.assertEqual(matched[0][2], 0)
        self.assertIn(("a.jpg", 0), closed)

    def test_wrong_class_is_miss(self):
        preds = [{"file": "a.jpg", "bbox": [0, 0, 10, 10], "class_name": "audi", "score": 0.9}]
        truth = {"a.jpg": [{"label": "bmw", "bbox": [0, 0, 10, 10]}]}
        matched, closed = match(preds, truth, 0.5)
        self.assertFalse(matched[0][1])
        self.assertEqual(matched[0][2], -1)
        self.assertEqual(closed, set())

    def test_low_iou_is_miss(self):
        preds = [{"file": "a.jpg", "bbox": [0, 0, 10, 10], "class_name": "bmw", "score": 0.9}]
        truth = {"a.jpg": [{"label": "bmw", "bbox": [8, 8, 10, 10]}]}
        matched, _ = match(preds, truth, 0.5)
        self.assertFalse(matched[0][1])

    def test_each_truth_matched_once(self):
        preds = [
            {"file": "a.jpg", "bbox": [0, 0, 10, 10], "class_name": "bmw", "score": 0.5},
            {"file": "a.jpg", "bbox": [0, 0, 10, 10], "class_name": "bmw", "score": 0.9},
        ]
        truth = {"a.jpg": [{"label": "bmw", "bbox": [0, 0, 10, 10]}]}
        matched, closed = match(preds, truth, 0.5)
        self.assertEqual(len(closed), 1)
        hits = [h for _, h, _ in matched]
        self.assertEqual(sum(hits), 1)


class TestMeanAP(unittest.TestCase):
    def test_perfect(self):
        preds = [{"file": "a.jpg", "bbox": [0, 0, 10, 10], "class_name": "bmw", "score": 0.9}]
        truth = {"a.jpg": [{"label": "bmw", "bbox": [0, 0, 10, 10]}]}
        self.assertAlmostEqual(mean_ap(preds, truth, 0.5, "voc"), 1.0)

    def test_empty_truth(self):
        self.assertEqual(mean_ap([], {}, 0.5, "voc"), 0.0)

    def test_two_brands_average(self):
        preds = [
            {"file": "a.jpg", "bbox": [0, 0, 10, 10], "class_name": "bmw", "score": 0.9},
        ]
        truth = {
            "a.jpg": [
                {"label": "bmw", "bbox": [0, 0, 10, 10]},
                {"label": "audi", "bbox": [20, 20, 10, 10]},
            ]
        }
        self.assertAlmostEqual(mean_ap(preds, truth, 0.5, "voc"), 0.5)


class TestImageLevelMap(unittest.TestCase):
    def test_present_brand_hits_regardless_of_box(self):
        preds = [{"file": "a.jpg", "bbox": [99, 99, 1, 1], "class_name": "bmw", "score": 0.9}]
        truth = {"a.jpg": [{"label": "bmw", "bbox": [0, 0, 10, 10]}]}
        self.assertAlmostEqual(image_level_map(preds, truth), 1.0)

    def test_wrong_brand(self):
        preds = [{"file": "a.jpg", "bbox": [0, 0, 10, 10], "class_name": "audi", "score": 0.9}]
        truth = {"a.jpg": [{"label": "bmw", "bbox": [0, 0, 10, 10]}]}
        self.assertAlmostEqual(image_level_map(preds, truth), 0.0)


class TestApBySize(unittest.TestCase):
    def test_small_only(self):
        preds = [{"file": "a.jpg", "bbox": [0, 0, 20, 20], "class_name": "bmw", "score": 0.9}]
        truth = {"a.jpg": [{"label": "bmw", "bbox": [0, 0, 20, 20]}]}
        result = ap_by_size(preds, truth)
        self.assertAlmostEqual(result["small"], 1.0)
        self.assertEqual(result["medium"], 0.0)
        self.assertEqual(result["large"], 0.0)

    def test_large_only(self):
        preds = [{"file": "a.jpg", "bbox": [0, 0, 200, 200], "class_name": "bmw", "score": 0.9}]
        truth = {"a.jpg": [{"label": "bmw", "bbox": [0, 0, 200, 200]}]}
        result = ap_by_size(preds, truth)
        self.assertAlmostEqual(result["large"], 1.0)
        self.assertEqual(result["small"], 0.0)


class TestExtended(unittest.TestCase):
    def test_perfect_single(self):
        preds = [{"file": "a.jpg", "bbox": [0, 0, 10, 10], "class_name": "bmw", "score": 0.9}]
        truth = {"a.jpg": [{"label": "bmw", "bbox": [0, 0, 10, 10]}]}
        result = extended(preds, truth)
        self.assertEqual(result["mAP@0.5 (VOC)"], 1.0)
        self.assertEqual(result["AP@0.75 (VOC)"], 1.0)
        self.assertEqual(result["mAP@[.5:.95] (COCO)"], 1.0)
        self.assertEqual(result["F1"], 1.0)
        self.assertEqual(result["FPPI"], 0.0)
        self.assertEqual(result["mAP_per_image"], 1.0)

    def test_expected_keys(self):
        preds = [{"file": "a.jpg", "bbox": [0, 0, 10, 10], "class_name": "bmw", "score": 0.9}]
        truth = {"a.jpg": [{"label": "audi", "bbox": [0, 0, 10, 10]}]}
        result = extended(preds, truth)
        self.assertEqual(
            set(result),
            {
                "mAP@0.5 (VOC)",
                "AP@0.75 (VOC)",
                "mAP@[.5:.95] (COCO)",
                "AP@0.5_small",
                "AP@0.5_medium",
                "AP@0.5_large",
                "mAP_per_image",
                "F1",
                "FPPI",
            },
        )
        self.assertEqual(result["mAP@0.5 (VOC)"], 0.0)
        self.assertEqual(result["F1"], 0.0)

    def test_empty_predictions(self):
        truth = {"a.jpg": [{"label": "bmw", "bbox": [0, 0, 10, 10]}]}
        result = extended([], truth)
        self.assertEqual(result["mAP@0.5 (VOC)"], 0.0)
        self.assertEqual(result["F1"], 0.0)


if __name__ == "__main__":
    unittest.main()
