import tempfile
import unittest
from pathlib import Path
import torch
from tdforecast.models import build_model
from tdforecast.model_common import PredictionHead
from tdforecast.engine import load_checkpoint

class DeltaActivationTests(unittest.TestCase):
    def test_only_delta_activation_changed(self):
        model=build_model(width=8,image_size=64)
        self.assertIsInstance(model.future_delta_head[1],torch.nn.LeakyReLU)
        self.assertEqual(model.future_delta_head[1].negative_slope,0.1)
        for head in [model.current_heatmap_head,model.current_offset_head,model.future_grade_head]:
            self.assertIsInstance(head[1],torch.nn.ReLU)

    def test_negative_region_has_gradient(self):
        for activation in ['relu','leaky_relu']:
            head=PredictionHead(2,3,2,activation)
            with torch.no_grad():
                head[0].weight.zero_();head[0].bias.fill_(-1)
                head[2].weight.fill_(1);head[2].bias.zero_()
            head(torch.ones(1,2,4,4)).sum().backward()
            gradient=head[0].bias.grad.abs().sum().item()
            if activation=='relu':self.assertEqual(gradient,0)
            else:self.assertGreater(gradient,0)

    def test_legacy_and_new_checkpoint_activation(self):
        for activation in ['relu','leaky_relu']:
            config=dict(width=8,image_size=64)
            if activation=='leaky_relu':config['future_delta_activation']=activation
            model=build_model(width=8,image_size=64,future_delta_activation=activation).eval()
            inputs=(torch.randn(1,7,64,64),torch.randn(1,24,64,64),torch.ones(1,8,64,64))
            with tempfile.TemporaryDirectory() as folder:
                path=Path(folder)/'model.pt'
                torch.save(dict(model_config=config,model_state=model.state_dict()),path)
                loaded,_=load_checkpoint(path)
                with torch.no_grad():
                    before=model(*inputs);after=loaded(*inputs)
                for key in before:torch.testing.assert_close(before[key],after[key],atol=0,rtol=0)
                self.assertEqual(loaded.future_delta_activation,activation)
