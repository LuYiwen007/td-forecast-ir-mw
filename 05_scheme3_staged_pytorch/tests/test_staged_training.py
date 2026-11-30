import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from tdforecast.cli import make_parser
from tdforecast.engine import load_checkpoint
from tdforecast.models import ARCHITECTURE, build_model
from tdforecast.staged_training import FUTURE_PREFIXES, configure_stage, optimized_loss, staged_train
from test_refinement import ArrayDataset


class StagedTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1010)
        torch.set_num_threads(2)

    def test_detection_updates_body_but_not_future_parameters_or_bn_buffers(self):
        model=build_model(width=8,image_size=32)
        before=copy.deepcopy(model.state_dict())
        groups=configure_stage(model,'detection',1e-4,1e-5)
        self.assertTrue(all(not p.requires_grad for n,p in model.named_parameters() if n.startswith(FUTURE_PREFIXES)))
        data=dict(ir=torch.rand(2,7,32,32),mw=torch.rand(2,24,32,32),mw_mask=torch.ones(2,8,32,32))
        optim=torch.optim.AdamW(groups)
        outputs=model(**data);outputs['current_heatmap_logits'].square().mean().backward();optim.step()
        changed={k for k,v in model.state_dict().items() if not torch.equal(v,before[k])}
        self.assertTrue(any(k.startswith('early_encoder.') for k in changed))
        self.assertFalse(any(k.startswith(FUTURE_PREFIXES) for k in changed))
        self.assertFalse(any('running_' in k or 'num_batches_tracked' in k for k in changed))

    def test_forecast_stage_preserves_current_detection_outputs_exactly(self):
        model=build_model(width=8,image_size=32).eval()
        data=dict(ir=torch.rand(2,7,32,32),mw=torch.rand(2,24,32,32),mw_mask=torch.ones(2,8,32,32))
        with torch.no_grad():before=model(**data)
        groups=configure_stage(model,'forecast',1e-4,1e-5)
        self.assertEqual({n for n,p in model.named_parameters() if p.requires_grad},
                         {n for n,p in model.named_parameters() if n.startswith(FUTURE_PREFIXES)})
        optim=torch.optim.AdamW(groups)
        model(**data)['future_delta'].square().mean().backward();optim.step()
        with torch.no_grad():after=model(**data)
        for k in ['current_heatmap_logits','current_offset']:
            torch.testing.assert_close(before[k],after[k],atol=0,rtol=0)
        self.assertFalse(torch.equal(before['future_delta'],after['future_delta']))

    def test_joint_parameter_groups_have_distinct_learning_rates_and_no_duplicates(self):
        model=build_model(width=8,image_size=32)
        groups=configure_stage(model,'joint',1e-4,1e-5)
        self.assertEqual({g['role']:g['lr'] for g in groups},{'heads':1e-4,'backbone':1e-5})
        ids=[id(p) for g in groups for p in g['params']]
        self.assertEqual(len(ids),len(set(ids)))
        self.assertEqual(set(ids),{id(p) for p in model.parameters()})

    def test_inactive_losses_do_not_drive_parameter_updates(self):
        values={k:torch.tensor(1.,requires_grad=True) for k in ['heatmap','offset','future_delta','future_grade','total']}
        optimized_loss(values,'detection').backward()
        self.assertIsNone(values['future_delta'].grad)
        self.assertIsNone(values['future_grade'].grad)

    def test_three_phase_smoke_saves_reloadable_checkpoints_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);parent=root/'parent.pt';model=build_model(width=8,image_size=32)
            config=dict(architecture=ARCHITECTURE,width=8,image_size=32,future_delta_activation='leaky_relu')
            torch.save(dict(model_state=model.state_dict(),model_config=config,
                            metadata=dict(smoke=True,training_steps=4)),parent)
            original=parent.read_bytes()
            args=make_parser().parse_args(['staged-train','--checkpoint',str(parent),
                '--train-manifest','tiny','--detection-steps','1','--forecast-steps','1','--joint-steps','1',
                '--eval-every','1','--smoke','--device','cpu','--output',str(root/'staged')])
            with patch('tdforecast.staged_training.TDForecastDataset',ArrayDataset),patch('tdforecast.staged_training.preflight'):
                report=json.loads(staged_train(args).read_text())
            self.assertEqual(parent.read_bytes(),original)
            self.assertEqual(report['executed_optimizer_updates'],3)
            for phase in ['detection','forecast','joint']:
                self.assertEqual(report['stages'][phase]['frozen_state_changed'],[])
                self.assertEqual(report['stages'][phase]['updates_executed'],1)
                loaded,checkpoint=load_checkpoint(root/'staged'/phase/'last.pt')
                self.assertEqual(checkpoint['metadata']['training_phase'],phase)
                self.assertTrue(checkpoint['metadata']['smoke'])
            loaded,checkpoint=load_checkpoint(root/'staged/best_pipeline.pt')
            self.assertEqual(checkpoint['metadata']['training_phase'],'joint')
