"""Standalone early model factory and legacy checkpoint API."""
from __future__ import annotations
from torch import Tensor, nn
from .model_common import CBAM, ConvBNReLU, PredictionHead, ResidualBlock, TDModelBase
from .model_multiscale import MultiScaleEarlyFusionModel

ARCHITECTURE = "early_multiscale"


def build_model(architecture: str = ARCHITECTURE, num_grades: int = 5,
                image_size: int = 640, width: int = 32,
                use_cbam: bool = True,
                future_delta_activation: str = "leaky_relu") -> TDModelBase:
    if architecture != ARCHITECTURE:
        raise ValueError(f"This standalone project supports only {ARCHITECTURE}, got {architecture}")
    return MultiScaleEarlyFusionModel(num_grades, image_size, width, use_cbam, future_delta_activation)


TDModel = build_model


class CoreMLExportWrapper(nn.Module):
    output_names = ("current_heatmap_logits", "current_offset", "future_delta", "future_grade_logits")
    def __init__(self, model: TDModelBase) -> None:
        super().__init__()
        self.model = model
    def forward(self, ir: Tensor, mw: Tensor, mw_mask: Tensor):
        result = self.model(ir, mw, mw_mask)
        return tuple(result[name] for name in self.output_names)
