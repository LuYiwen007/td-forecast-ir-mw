import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tdforecast.cli import make_parser
from tdforecast.models import ARCHITECTURE
from tdforecast.config import validate_seed
from tdforecast.prediction import decode_predictions, render_forecast
from tdforecast.targets import build_dense_targets
from tdforecast.targets import collate_samples
from tdforecast.engine import evaluate


class PipelineTests(unittest.TestCase):
    def test_dense_oracle_keeps_multiple_targets_and_outside_forecast(self):
        objects = [
            {"current_xy_norm": [0.411, 0.567], "future_xy_norm": [1.03, 0.612],
             "future_position_valid": True, "future_grade_valid": True, "future_grade_index": 2},
            {"current_xy_norm": [0.72, 0.22], "future_xy_norm": None,
             "future_position_valid": False, "future_grade_valid": False, "future_grade_index": -1},
        ]
        for size in (64, 160, 640):
            dense = build_dense_targets(objects, size, size)
            h, w = dense["grade"].shape
            grade_logits = torch.zeros(1, 5, h, w)
            y, x = np.nonzero(dense["grade_valid_mask"][0])
            grade_logits[0, 2, y, x] = 10
            maps = {
                "current_heatmap_logits": torch.where(
                    torch.from_numpy(dense["center_mask"][None]), 10.0, -10.0),
                "current_offset": torch.from_numpy(dense["offset"][None]),
                "future_delta": torch.from_numpy(dense["future_delta"][None]),
                "future_grade_logits": grade_logits,
            }
            decoded = decode_predictions(maps, threshold=0.5)[0]
            self.assertEqual(len(decoded), 2)
            forecast = min(decoded, key=lambda d: abs(d["current_xy_norm"][0] - 0.411))
            np.testing.assert_allclose(forecast["future_xy_norm"], [1.03, 0.612], atol=1e-6)
            self.assertTrue(forecast["future_outside_view"])
            self.assertEqual(forecast["future_grade"], "STS")
            self.assertEqual(int(dense["future_position_valid_mask"].sum()), 1)

    def test_seed_boundaries_and_command_parsing(self):
        self.assertEqual(validate_seed("1010"), 1010)
        self.assertEqual(validate_seed(1100), 1100)
        for seed in (1009, 1101):
            with self.assertRaises(ValueError):
                validate_seed(seed)
        args = make_parser().parse_args(["train", "--output", "unused",
                                        "--seed", "1100"])
        self.assertEqual(args.seed, 1100)
        self.assertEqual(args.architecture, ARCHITECTURE)

    def test_same_size_annotation_is_rgb_not_future_ir(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "forecast.png"
            current = np.zeros((640, 640), np.float32)
            render_forecast(current, [], path, "test", is_demo=True)
            with Image.open(path) as image:
                self.assertEqual(image.size, (640, 640))
                self.assertEqual(image.mode, "RGB")

    def test_collision_is_explicit_not_silent_label_overwrite(self):
        with self.assertRaisesRegex(ValueError, "share one output cell"):
            build_dense_targets([{"current_xy": [0.5, 0.5]}, {"current_xy": [0.501, 0.501]}], 64, 64)

    def test_evaluation_uses_scene_geography(self):
        geo = {"lon_min": 120, "lon_max": 140, "lat_min": 0, "lat_max": 20}
        objects = [{"current_xy_norm": [0.5, 0.5], "future_xy_norm": [0.55, 0.52],
                    "future_position_valid": True, "future_grade_valid": True,
                    "future_grade_index": 1}]
        dense = build_dense_targets(objects, 64, 64)
        sample = {"ir": np.zeros((7, 64, 64), np.float32),
                  "mw": np.zeros((24, 64, 64), np.float32),
                  "mw_mask": np.zeros((8, 64, 64), np.float32),
                  "targets": objects, "metadata": {"geo": geo}}
        maps = {
            "current_heatmap_logits": torch.where(torch.from_numpy(dense["center_mask"][None]), 10., -10.),
            "current_offset": torch.from_numpy(dense["offset"][None]),
            "future_delta": torch.from_numpy(dense["future_delta"][None]),
            "future_grade_logits": torch.zeros(1, 5, 16, 16),
        }
        maps["future_grade_logits"][:, 1] = 10
        class Oracle(torch.nn.Module):
            def forward(self, **inputs):
                return maps
        metrics = evaluate(Oracle(), [collate_samples([sample])], "cpu", threshold=0.5)
        self.assertEqual(metrics["current_td_recall_3deg"], 1.0)
        self.assertEqual(metrics["future_grade_accuracy_on_matched_detections"], 1.0)
        self.assertLess(metrics["future_position_mae_km_on_matched_detections"], 0.01)


if __name__ == "__main__":
    unittest.main()
