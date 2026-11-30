import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from tdforecast.cli import make_parser
from tdforecast.engine import load_checkpoint
from tdforecast.models import build_model
from tdforecast.refinement import compare_training, configure_arm


class ArrayDataset:
    def __init__(self, manifest, **options):
        self.rows = [dict(sample_id="tiny", split="train", targets=[dict(future_position_valid=True)])]
        self.stats = None

    def __len__(self):
        return 2

    def __getitem__(self, index):
        rng = np.random.default_rng(index)
        return dict(ir=rng.random((7, 32, 32), dtype=np.float32),
                    mw=rng.random((24, 32, 32), dtype=np.float32),
                    mw_mask=np.ones((8, 32, 32), np.float32),
                    targets=[dict(current_xy_norm=[.4,.5], future_xy_norm=[.42,.51],
                                  future_position_valid=True, future_grade_valid=True, future_grade_index=1)],
                    metadata=dict(geo={"lon_min":109,"lon_max":179,"lat_min":-15,"lat_max":55}, sample_id=str(index)))


class RefinementTests(unittest.TestCase):
    def test_delta_last_updates_only_last_layer_and_keeps_other_outputs_exact(self):
        torch.manual_seed(1010)
        model=build_model(width=8,image_size=32).eval()
        original=copy.deepcopy(model.state_dict())
        inputs=dict(ir=torch.randn(2,7,32,32), mw=torch.randn(2,24,32,32), mw_mask=torch.ones(2,8,32,32))
        with torch.no_grad(): before=model(**inputs)
        parameters=configure_arm(model,"delta","last")
        optimizer=torch.optim.AdamW(parameters,lr=1e-4)
        loss=model(**inputs)['future_delta'].square().mean()
        loss.backward();optimizer.step()
        changed={k for k,v in model.state_dict().items() if not torch.equal(v,original[k])}
        self.assertTrue(changed)
        self.assertTrue(all(k.startswith("future_delta_head.2.") for k in changed))
        with torch.no_grad(): after=model(**inputs)
        for key in ['current_heatmap_logits','current_offset','future_grade_logits']:
            torch.testing.assert_close(before[key],after[key],atol=0,rtol=0)

    def test_scope_all_unfreezes_the_whole_delta_head_only(self):
        model=build_model(width=8,image_size=32)
        configure_arm(model,"delta","all")
        names={name for name,p in model.named_parameters() if p.requires_grad}
        self.assertEqual(names,{name for name,p in model.named_parameters() if name.startswith('future_delta_head.')})
        self.assertFalse(model.training)
        self.assertTrue(all(not m.training for m in model.modules() if isinstance(m,torch.nn.BatchNorm2d)))

    def test_joint_keeps_bn_statistics_fixed_while_parameters_have_gradients(self):
        model=build_model(width=8,image_size=32)
        configure_arm(model,'joint')
        self.assertTrue(all(p.requires_grad for p in model.parameters()))
        self.assertFalse(model.training)

    def test_end_to_end_pair_loads_same_source_and_keeps_parent_intact(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);source=root/'source.pt'
            model=build_model(width=8,image_size=32)
            config=dict(width=8,image_size=32,future_delta_activation='leaky_relu')
            torch.save(dict(model_state=model.state_dict(),model_config=config,
                            metadata=dict(smoke=True,training_steps=4)),source)
            original=source.read_bytes()
            args=make_parser().parse_args(['compare-training','--checkpoint',str(source),
                '--train-manifest','tiny','--steps','2','--eval-every','1','--smoke',
                '--output',str(root/'paired'),'--device','cpu'])
            with patch('tdforecast.refinement.TDForecastDataset',ArrayDataset),patch('tdforecast.refinement.preflight'):
                report=json.loads(compare_training(args).read_text())
            self.assertEqual(source.read_bytes(),original)
            for name in ['A_joint','B_delta_last']:
                loaded,checkpoint=load_checkpoint(root/'paired'/name/'last.pt')
                self.assertTrue(checkpoint['metadata']['smoke'])
                self.assertEqual(checkpoint['metadata']['refinement_steps'],2)
                self.assertEqual(checkpoint['metadata']['training_steps'],6)
                self.assertEqual(report['arms'][name]['frozen_state_changed'],[])
            a=torch.load(root/'paired/A_joint/last.pt',weights_only=True)['model_state']
            b=torch.load(root/'paired/B_delta_last/last.pt',weights_only=True)['model_state']
            self.assertTrue(any(not torch.equal(a[k],b[k]) for k in a))
            with patch('tdforecast.refinement.TDForecastDataset',ArrayDataset),patch('tdforecast.refinement.preflight'):
                with self.assertRaises(FileExistsError):compare_training(args)

    def test_smoke_source_cannot_be_relabelled_as_formal(self):
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/'source.pt';model=build_model(width=8,image_size=32)
            torch.save(dict(model_state=model.state_dict(),model_config=dict(width=8,image_size=32),
                            metadata=dict(smoke=True,training_steps=4)),source)
            args=make_parser().parse_args(['compare-training','--checkpoint',str(source),
                '--val-manifest','val','--output',str(Path(folder)/'out')])
            with self.assertRaisesRegex(ValueError,'Smoke/untrained'):compare_training(args)

    def test_selecting_one_arm_never_runs_or_creates_the_other(self):
        for mode, expected, absent in [('joint', 'A_joint', 'B_delta_last'),
                                       ('delta', 'B_delta_last', 'A_joint')]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                root=Path(folder);source=root/'source.pt'
                model=build_model(width=8,image_size=32)
                torch.save(dict(model_state=model.state_dict(),
                    model_config=dict(width=8,image_size=32,future_delta_activation='leaky_relu'),
                    metadata=dict(smoke=True,training_steps=4)),source)
                args=make_parser().parse_args(['compare-training','--checkpoint',str(source),
                    '--arms',mode,'--train-manifest','tiny','--steps','1','--smoke',
                    '--output',str(root/'single'),'--device','cpu'])
                with patch('tdforecast.refinement.TDForecastDataset',ArrayDataset),patch('tdforecast.refinement.preflight'):
                    report=json.loads(compare_training(args).read_text())
                self.assertEqual(set(report['arms']),{expected})
                self.assertTrue((root/'single'/expected/'last.pt').is_file())
                self.assertFalse((root/'single'/absent).exists())


if __name__=='__main__':unittest.main()
