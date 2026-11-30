import tempfile
import unittest
from pathlib import Path

import torch

from tdforecast.engine import load_checkpoint
from tdforecast.experiment_utils import load_starting_checkpoint
from tdforecast.models import ARCHITECTURE, build_model
from reference_early import EarlyFusionModel


class MultiscaleTransferTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1010);torch.set_num_threads(2)

    def test_transfer_starts_with_exact_baseline_outputs_and_does_not_touch_source(self):
        baseline=EarlyFusionModel(width=8,image_size=64).eval()
        inputs=dict(ir=torch.rand(2,7,64,64),mw=torch.rand(2,24,64,64),mw_mask=torch.ones(2,8,64,64))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'baseline.pt'
            torch.save(dict(model_state=baseline.state_dict(),
                model_config=dict(architecture='early',width=8,image_size=64,future_delta_activation='leaky_relu'),
                metadata=dict(training_steps=1)),path)
            original=path.read_bytes()
            model,checkpoint=load_starting_checkpoint(path)
            self.assertEqual(checkpoint['model_config']['architecture'],ARCHITECTURE)
            self.assertEqual(checkpoint['metadata']['parameter_count'],sum(p.numel() for p in model.parameters()))
            self.assertEqual(model.middle_lateral.weight.count_nonzero(),0)
            with torch.no_grad():before=baseline(**inputs);after=model(**inputs)
            for key in before:torch.testing.assert_close(before[key],after[key],atol=0,rtol=0)
            self.assertEqual(path.read_bytes(),original)
            model(**inputs)['current_heatmap_logits'].square().mean().backward()
            self.assertGreater(float(model.middle_lateral.weight.grad.abs().sum()),0)

    def test_new_architecture_checkpoint_reloads_strictly(self):
        model=build_model(width=8,image_size=64)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'new.pt'
            torch.save(dict(model_state=model.state_dict(),model_config=dict(architecture=ARCHITECTURE,
                width=8,image_size=64,future_delta_activation='leaky_relu')),path)
            loaded,_=load_checkpoint(path)
            self.assertIn('middle_lateral.weight',loaded.state_dict())

    def test_transfer_rejects_unrelated_missing_keys(self):
        model=EarlyFusionModel(width=8,image_size=64)
        state=model.state_dict();del state['spatial_fusion.0.weight']
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'bad.pt'
            torch.save(dict(model_state=state,model_config=dict(architecture='early',width=8,image_size=64)),path)
            with self.assertRaisesRegex(ValueError,'Unexpected checkpoint layout'):
                load_starting_checkpoint(path)
