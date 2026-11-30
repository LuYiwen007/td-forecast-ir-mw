import contextlib
import hashlib
import io
import json
from pathlib import Path
import unittest

import torch
import tdforecast
from tdforecast.cli import make_parser
from tdforecast.model_multiscale import MultiScaleEarlyFusionModel as EarlyFusionModel
from tdforecast.models import ARCHITECTURE, CBAM, CoreMLExportWrapper, TDModel, build_model


class SingleModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1010)
        torch.set_num_threads(2)

    def inputs(self, batch=2):
        return (torch.randn(batch, 7, 64, 64), torch.randn(batch, 24, 64, 64),
                torch.ones(batch, 8, 64, 64))

    def test_independent_project_and_real_concrete_architecture(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(Path(tdforecast.__file__).resolve().parents[1], root)
        model = build_model(image_size=64, width=8)
        self.assertIs(type(model), EarlyFusionModel)
        self.assertEqual(type(model).__module__, "tdforecast.model_multiscale")
        self.assertIn("__init__", EarlyFusionModel.__dict__)
        self.assertIn("forward", EarlyFusionModel.__dict__)
        self.assertFalse((root / "tdforecast" / "model_dual.py").exists())

    def test_other_architecture_and_cli_selection_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "supports only"):
            build_model(architecture="dual", width=8)
        parser = make_parser()
        args = parser.parse_args(["train", "--output", "unused"])
        self.assertEqual(args.architecture, ARCHITECTURE)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["train", "--architecture", "dual", "--output", "unused"])

    def test_dense_heads_and_gradients(self):
        model = build_model(image_size=64, width=8)
        outputs = model(*self.inputs())
        for key, channels in (("current_heatmap_logits", 1), ("current_offset", 2),
                              ("future_delta", 2), ("future_grade_logits", 5)):
            self.assertEqual(outputs[key].shape, (2, channels, 16, 16))
            self.assertTrue(torch.isfinite(outputs[key]).all())
        self.assertTrue(((outputs["current_offset"] >= 0) & (outputs["current_offset"] <= 1)).all())
        sum(v.square().mean() for v in outputs.values()).backward()
        for head in (model.current_heatmap_head, model.current_offset_head,
                     model.future_delta_head, model.future_grade_head):
            self.assertGreater(head[-1].weight.grad.abs().sum().item(), 0)

    def test_fully_missing_microwave_is_finite(self):
        ir, mw, mask = self.inputs(batch=1)
        mask.zero_()
        model = build_model(image_size=64, width=8).eval()
        with torch.no_grad():
            a = model(ir, torch.zeros_like(mw), mask)
            b = model(ir, torch.full_like(mw, float("nan")), mask)
        for key in a:
            torch.testing.assert_close(a[key], b[key])

    def test_cbam_placement_and_ablation(self):
        self.assertIsInstance(build_model(width=8).stage3.attention, CBAM)
        self.assertIsInstance(build_model(width=8, use_cbam=False).stage3.attention,
                              torch.nn.Identity)

    def test_original_checkpoint_layout_loads_strictly(self):
        model = TDModel(architecture=ARCHITECTURE, image_size=64, width=8).eval()
        layout = [(k, list(v.shape), str(v.dtype)) for k, v in model.state_dict().items()]
        fingerprint = hashlib.sha256(json.dumps(layout, separators=(",", ":")).encode()).hexdigest()
        self.assertIn("middle_lateral.weight", dict(model.named_parameters()))
        stream = io.BytesIO()
        torch.save({"model_config": {"architecture": ARCHITECTURE, "num_grades": 5,
                    "image_size": 64, "width": 8, "use_cbam": True},
                    "model_state": model.state_dict()}, stream)
        stream.seek(0)
        old = torch.load(stream, weights_only=True)
        reloaded = build_model(**old["model_config"]).eval()
        incompatible = reloaded.load_state_dict(old["model_state"], strict=True)
        self.assertEqual(incompatible.missing_keys, [])
        self.assertEqual(incompatible.unexpected_keys, [])
        inputs = self.inputs(batch=1)
        with torch.no_grad():
            expected, actual = model(*inputs), reloaded(*inputs)
        for key in expected:
            torch.testing.assert_close(expected[key], actual[key], rtol=0, atol=0)

    def test_export_wrapper_matches_model(self):
        model = build_model(image_size=64, width=8).eval()
        wrapper = CoreMLExportWrapper(model).eval()
        example = self.inputs(batch=1)
        traced = torch.jit.trace(wrapper, example)
        with torch.no_grad():
            for a, b in zip(wrapper(*example), traced(*example)):
                torch.testing.assert_close(a, b)


if __name__ == "__main__":
    unittest.main()
