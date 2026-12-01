"""Unit tests for scripts/research/summarize_l02.py (no torch)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "research"))

from summarize_l02 import summarize_dirs  # noqa: E402


def write_run(root: Path, k: int) -> None:
    run_dir = root / f"ex{k}"
    run_dir.mkdir(parents=True)
    summary = {
        "mAP@0.5 (VOC)": 0.4 + k * 0.01,
        "recognition_on_true_boxes": 0.5,
        "precision": 0.5,
        "recall": 0.4,
        "proposal_recall@0.5": 0.9,
        "sec_per_image": 0.13,
        "images": 600,
    }
    (run_dir / f"summary_ex{k}.json").write_text(json.dumps(summary), encoding="utf-8")
    (run_dir / f"predictions_ex{k}.json").write_text(
        json.dumps([{"file": "a.jpg", "bbox": [0, 0, 10, 10], "class_name": "adidas", "score": 2.0}]),
        encoding="utf-8",
    )
    (run_dir / f"truth_ex{k}.json").write_text(
        json.dumps({"a.jpg": [{"label": "adidas", "bbox": [0, 0, 10, 10]}]}), encoding="utf-8"
    )


class TestSummarizeDirs(unittest.TestCase):
    def test_reads_available_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_run(root, 1)
            write_run(root, 3)
            by_k = summarize_dirs(root)
            self.assertEqual(sorted(by_k), ["1", "3"])
            self.assertAlmostEqual(by_k["3"]["mAP_brand"], 1.0)

    def test_missing_runs_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_run(root, 0)
            by_k = summarize_dirs(root)
            self.assertEqual(sorted(by_k), ["0"])

    def test_empty_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(summarize_dirs(Path(directory)), {})


if __name__ == "__main__":
    unittest.main()
