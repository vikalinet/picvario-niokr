"""Unit tests for logo_service.presets (pure functions, no torch)."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from logo_service.presets import load_presets, resolve_preset  # noqa: E402


class TestResolvePreset(unittest.TestCase):
    def test_flat_format_passthrough(self):
        preset = {"score_threshold": 0.8, "margin_threshold": 0.0, "top_k": 10}
        self.assertEqual(resolve_preset(preset, "siglip"), preset)

    def test_merges_encoder_thresholds(self):
        preset = {
            "top_k": 10,
            "by_encoder": {
                "siglip": {"score_threshold": 0.0, "margin_threshold": 0.10},
                "clip": {"score_threshold": 0.60, "margin_threshold": 0.05},
            },
        }
        resolved = resolve_preset(preset, "siglip")
        self.assertEqual(resolved["top_k"], 10)
        self.assertEqual(resolved["score_threshold"], 0.0)
        self.assertEqual(resolved["margin_threshold"], 0.10)
        self.assertNotIn("by_encoder", resolved)

    def test_different_encoders_differ(self):
        preset = {
            "top_k": 10,
            "by_encoder": {
                "siglip": {"margin_threshold": 0.10},
                "clip": {"margin_threshold": 0.05},
            },
        }
        self.assertEqual(resolve_preset(preset, "siglip")["margin_threshold"], 0.10)
        self.assertEqual(resolve_preset(preset, "clip")["margin_threshold"], 0.05)

    def test_missing_encoder_raises(self):
        preset = {"by_encoder": {"siglip": {"margin_threshold": 0.10}}}
        with self.assertRaises(KeyError):
            resolve_preset(preset, "clip")

    def test_original_not_mutated(self):
        preset = {"top_k": 10, "by_encoder": {"siglip": {"margin_threshold": 0.10}}}
        resolve_preset(preset, "siglip")
        self.assertEqual(preset, {"top_k": 10, "by_encoder": {"siglip": {"margin_threshold": 0.10}}})


class TestLoadPresets(unittest.TestCase):
    def test_shipped_file_loads(self):
        config = load_presets()
        self.assertIn("encoder", config)
        self.assertIn("default", config)
        self.assertIn("presets", config)

    def test_shipped_presets_resolve(self):
        config = load_presets()
        encoder = config["encoder"]
        for name, preset in config["presets"].items():
            resolved = resolve_preset(preset, encoder)
            self.assertIn("top_k", resolved)
            self.assertTrue(
                "score_threshold" in resolved or "by_encoder" not in preset,
                f"preset {name} has no thresholds for {encoder}",
            )


if __name__ == "__main__":
    unittest.main()
