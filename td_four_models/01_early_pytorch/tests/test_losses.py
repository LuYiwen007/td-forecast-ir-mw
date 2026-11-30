import unittest

import torch

from tdforecast.losses import TDLoss


class LossTests(unittest.TestCase):
    def make_case(self):
        outputs = {
            "current_heatmap_logits": torch.zeros(1, 1, 8, 8, requires_grad=True),
            "current_offset": torch.zeros(1, 2, 8, 8, requires_grad=True),
            "future_delta": torch.zeros(1, 2, 8, 8, requires_grad=True),
            "future_grade_logits": torch.zeros(1, 3, 8, 8, requires_grad=True),
        }
        targets = {
            "heatmap": torch.zeros(1, 1, 8, 8),
            "offset": torch.zeros(1, 2, 8, 8),
            "future_delta": torch.zeros(1, 2, 8, 8),
            "grade": torch.full((1, 8, 8), -100, dtype=torch.long),
            "center_mask": torch.zeros(1, 1, 8, 8, dtype=torch.bool),
            "future_valid_mask": torch.zeros(1, 1, 8, 8, dtype=torch.bool),
        }
        return outputs, targets

    def test_future_heads_receive_gradients_only_at_current_gt_centers(self):
        outputs, targets = self.make_case()
        targets["heatmap"][0, 0, 2, 3] = 1
        targets["center_mask"][0, 0, 2, 3] = True
        targets["future_valid_mask"][0, 0, 2, 3] = True
        targets["future_delta"][0, :, 2, 3] = torch.tensor([0.1, -0.2])
        targets["offset"][0, :, 2, 3] = torch.tensor([0.25, 0.75])
        targets["grade"][0, 2, 3] = 2
        losses = TDLoss()(outputs, targets)
        losses["total"].backward()
        for key in ("future_delta", "future_grade_logits", "current_offset"):
            gradient = outputs[key].grad
            self.assertGreater(gradient[0, :, 2, 3].abs().sum().item(), 0)
            gradient[0, :, 2, 3] = 0
            self.assertEqual(gradient.abs().sum().item(), 0)
        self.assertEqual(losses["num_future_grades"].item(), 1)

    def test_empty_targets_and_missing_nan_labels_remain_finite(self):
        outputs, targets = self.make_case()
        targets["offset"].fill_(float("nan"))
        targets["future_delta"].fill_(float("nan"))
        losses = TDLoss()(outputs, targets)
        self.assertTrue(torch.isfinite(losses["total"]))
        self.assertEqual(losses["offset"].item(), 0)
        self.assertEqual(losses["future_delta"].item(), 0)
        self.assertEqual(losses["future_grade"].item(), 0)
        losses["total"].backward()
        for value in outputs.values():
            self.assertTrue(torch.isfinite(value.grad).all())

    def test_unknown_grade_can_still_have_valid_future_position(self):
        outputs, targets = self.make_case()
        targets["center_mask"][0, 0, 2, 3] = True
        targets["future_valid_mask"][0, 0, 2, 3] = True
        targets["future_delta"][0, :, 2, 3] = 0.2
        losses = TDLoss()(outputs, targets)
        self.assertEqual(losses["num_future_positions"].item(), 1)
        self.assertEqual(losses["num_future_grades"].item(), 0)
        self.assertGreater(losses["future_delta"].item(), 0)

    def test_grade_validity_can_differ_from_position_validity(self):
        outputs, targets = self.make_case()
        targets["center_mask"][0, 0, 2, 3] = True
        targets["grade_valid_mask"] = targets["center_mask"].clone()
        targets["grade"][0, 2, 3] = 1
        losses = TDLoss()(outputs, targets)
        self.assertEqual(losses["num_future_positions"].item(), 0)
        self.assertEqual(losses["num_future_grades"].item(), 1)


if __name__ == "__main__":
    unittest.main()
