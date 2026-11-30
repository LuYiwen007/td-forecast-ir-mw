"""Masked multi-task supervision at current TD centers, never at future cells."""

from __future__ import annotations

from typing import Dict, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _mask(value: Tensor, reference: Tensor) -> Tensor:
    if value.ndim == 3:
        value = value.unsqueeze(1)
    if value.shape != reference.shape:
        raise ValueError(f"mask shape {tuple(value.shape)} != {tuple(reference.shape)}")
    return value.to(device=reference.device, dtype=torch.bool)


def _masked_regression(prediction: Tensor, target: Tensor, valid: Tensor,
                       beta: float | None = None) -> Tensor:
    # Mask targets BEFORE subtraction so unavailable/NaN labels cannot poison
    # an otherwise valid batch. The denominator counts targets, not coordinates.
    safe_target = torch.where(valid.expand_as(target), target,
                              torch.zeros_like(target))
    safe_prediction = torch.where(valid.expand_as(prediction), prediction,
                                  torch.zeros_like(prediction))
    if beta is None:
        error = (safe_prediction - safe_target).abs()
    else:
        error = F.smooth_l1_loss(safe_prediction, safe_target,
                                 reduction="none", beta=beta)
    return error.sum() / valid.sum().clamp_min(1).to(error.dtype)


def center_focal_loss(logits: Tensor, heatmap: Tensor) -> Tensor:
    """CenterNet-style Gaussian heatmap focal loss, finite for empty images."""
    if logits.shape != heatmap.shape:
        raise ValueError("heatmap target shape must match current_heatmap_logits")
    probability = logits.sigmoid().clamp(min=1e-4, max=1 - 1e-4)
    positive = heatmap.eq(1).to(logits.dtype)
    negative = heatmap.lt(1).to(logits.dtype)
    negative_weight = (1 - heatmap).pow(4)
    positive_loss = -(probability.log() * (1 - probability).pow(2) * positive)
    negative_loss = -((1 - probability).log() * probability.pow(2)
                      * negative_weight * negative)
    return ((positive_loss.sum() + negative_loss.sum())
            / positive.sum().clamp_min(1))


class TDLoss(nn.Module):
    """Multi-task losses for dense maps with sparse GT-center supervision.

    Required target keys:
      heatmap: Bx1xhxw float, Gaussian targets with center peak exactly one.
      offset: Bx2xhxw float, sub-cell current-center dx/dy (usually [0,1)).
      future_delta: Bx2xhxw float, future-current dx/W, dy/H.
      grade: Bxhxw long class index; -100 for unknown/unavailable grades.
      center_mask: Bx1xhxw bool, current TD center cells only.
      future_valid_mask: Bx1xhxw bool, default future-label validity.
    Optional:
      future_position_valid_mask: Bx1xhxw bool overriding position validity.
      grade_valid_mask: Bx1xhxw bool overriding grade validity.

    Keep future-position validity separate from grade validity when, for example,
    a future center exists but its future grade is outside the supported label
    map. Missing labels and physically dissipated systems are distinct states.
    """

    def __init__(self, heatmap_weight: float = 1.0, offset_weight: float = 1.0,
                 future_delta_weight: float = 10.0,
                 future_grade_weight: float = 1.0,
                 future_beta: float = 0.05) -> None:
        super().__init__()
        self.heatmap_weight = heatmap_weight
        self.offset_weight = offset_weight
        self.future_delta_weight = future_delta_weight
        self.future_grade_weight = future_grade_weight
        self.future_beta = future_beta

    def forward(self, outputs: Mapping[str, Tensor],
                targets: Mapping[str, Tensor]) -> Dict[str, Tensor]:
        heatmap = targets["heatmap"].to(outputs["current_heatmap_logits"])
        centers = _mask(targets["center_mask"], heatmap)
        future = _mask(targets["future_valid_mask"], heatmap)
        position = centers & _mask(targets.get("future_position_valid_mask",
                                               future), heatmap)
        grade_mask = centers & _mask(targets.get("grade_valid_mask", future),
                                     heatmap)
        grades = targets["grade"].long().to(heatmap.device)
        if grades.ndim == 4 and grades.shape[1] == 1:
            grades = grades[:, 0]
        if grades.shape != heatmap[:, 0].shape:
            raise ValueError("grade must be Bxhxw, or Bx1xhxw")
        grade_mask = grade_mask[:, 0] & grades.ne(-100)
        selected_grades = torch.where(grade_mask, grades,
                                       torch.full_like(grades, -100))

        losses = {
            "heatmap": center_focal_loss(outputs["current_heatmap_logits"],
                                          heatmap),
            "offset": _masked_regression(outputs["current_offset"],
                                           targets["offset"].to(heatmap), centers),
            "future_delta": _masked_regression(
                outputs["future_delta"], targets["future_delta"].to(heatmap),
                position, beta=self.future_beta),
        }
        grade_error = F.cross_entropy(outputs["future_grade_logits"],
                                       selected_grades, ignore_index=-100,
                                       reduction="none")
        losses["future_grade"] = (grade_error.sum()
                                   / grade_mask.sum().clamp_min(1))
        losses["total"] = (self.heatmap_weight * losses["heatmap"]
                            + self.offset_weight * losses["offset"]
                            + self.future_delta_weight * losses["future_delta"]
                            + self.future_grade_weight * losses["future_grade"])
        losses["num_current"] = centers.sum().detach()
        losses["num_future_positions"] = position.sum().detach()
        losses["num_future_grades"] = grade_mask.sum().detach()
        return losses
