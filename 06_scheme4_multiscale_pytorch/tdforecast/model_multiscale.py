"""Scheme 4: independent Early model with /4 + /8 + /16 feature fusion.

The added linear middle_lateral starts at zero, preserving transferred baseline
outputs. Inputs and four output heads retain the original task semantics.
"""
from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .model_common import ConvBNReLU, PredictionHead, ResidualBlock, TDModelBase


class MultiScaleEarlyFusionModel(TDModelBase):
    """Early input fusion, with shared spatial and per-center forecast heads."""

    def __init__(self, num_grades: int = 5, image_size: int = 640,
                 width: int = 32, use_cbam: bool = True,
                 future_delta_activation: str = "leaky_relu") -> None:
        super().__init__("early_multiscale", num_grades, image_size, width, use_cbam)
        self.early_encoder = nn.Sequential(
            ConvBNReLU(31, width, stride=2),
            ResidualBlock(width, width * 2, stride=2),
        )
        self.stage2 = ResidualBlock(width * 2, width * 4, stride=2)
        self.stage3 = ResidualBlock(width * 4, width * 8, stride=2,
                                    use_cbam=use_cbam)
        self.shallow_lateral = ConvBNReLU(width * 2, width * 2, 1)
        self.middle_lateral = nn.Conv2d(width * 4, width * 2, 1, bias=False)
        self.deep_lateral = ConvBNReLU(width * 8, width * 2, 1)
        self.spatial_fusion = ConvBNReLU(width * 2, width * 2)

        self.current_heatmap_head = PredictionHead(width * 2, width * 2, 1)
        self.current_offset_head = PredictionHead(width * 2, width * 2, 2)
        # Do not use BN on pooled BxCx1x1 context (batch size may be one).
        self.context_projection = nn.Sequential(
            nn.Conv2d(width * 8 + 8, width * 2, 1), nn.ReLU(inplace=False))
        self.future_delta_activation = future_delta_activation
        self.future_delta_head = PredictionHead(
            width * 4 + 2, width * 2, 2, activation=future_delta_activation)
        self.future_grade_head = PredictionHead(width * 4 + 2, width * 2,
                                                num_grades)

        coordinate = torch.linspace(0.0, 1.0, image_size // self.output_stride)
        yy, xx = torch.meshgrid(coordinate, coordinate, indexing="ij")
        self.register_buffer("coordinate_grid", torch.stack([xx, yy])[None],
                             persistent=False)
        self.apply(self._initialize_weights)
        # A zero linear lateral preserves the inherited baseline at transfer.
        # Unlike zeroing before a ReLU, this still receives a first-step gradient.
        nn.init.zeros_(self.middle_lateral.weight)
        # Sparse-center prior, as opposed to an initial 0.5 foreground score.
        nn.init.constant_(self.current_heatmap_head[-1].bias, -2.19)

    def forward(self, ir: Tensor, mw: Tensor, mw_mask: Tensor) -> Dict[str, Tensor]:
        self._validate_inputs(ir, mw, mw_mask)
        masked_mw, mask = self._masked_microwave(mw, mw_mask)
        shallow = self.early_encoder(torch.cat([ir, masked_mw], dim=1))
        middle = self.stage2(shallow)
        deep = self.stage3(middle)
        enlarged = F.interpolate(self.deep_lateral(deep),
                                 size=shallow.shape[-2:], mode="bilinear",
                                 align_corners=False)
        middle_up = F.interpolate(self.middle_lateral(middle),
                                  size=shallow.shape[-2:], mode="bilinear", align_corners=False)
        spatial = self.spatial_fusion(self.shallow_lateral(shallow) + enlarged + middle_up)

        coverage = mask.mean(dim=(2, 3), keepdim=True)
        context = self.context_projection(torch.cat(
            [deep.mean(dim=(2, 3), keepdim=True), coverage], dim=1))
        context_map = context * torch.ones_like(spatial[:, :1])
        coordinates = F.interpolate(self.coordinate_grid,
                                    size=spatial.shape[-2:], mode="bilinear",
                                    align_corners=True)
        coordinates = coordinates * torch.ones_like(spatial[:, :1])
        future_features = torch.cat([spatial, context_map, coordinates], dim=1)
        return {
            "current_heatmap_logits": self.current_heatmap_head(spatial),
            "current_offset": torch.sigmoid(self.current_offset_head(spatial)),
            "future_delta": self.future_delta_head(future_features),
            "future_grade_logits": self.future_grade_head(future_features),
        }
