"""Small CBAM/residual baselines for current-TD detection and 24-hour forecasting.

IR has seven history channels; MW has eight RGB products (24 color channels).
The output maps are indexed at *current* TD centers. A forecast delta is measured
in fractions of the full image width/height, not output-map cells. These models
do not synthesize a future infrared observation.
"""

from __future__ import annotations

from typing import Dict

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3,
                 stride: int = 1) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride,
                      padding=kernel_size // 2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
        )


class CBAM(nn.Module):
    """Channel then spatial attention; feature weights are not validity masks."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=False),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, 7, padding=3, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        mean = x.mean(dim=(2, 3), keepdim=True)
        maximum = torch.amax(x, dim=(2, 3), keepdim=True)
        channel_weights = torch.sigmoid(self.channel_mlp(mean)
                                        + self.channel_mlp(maximum))
        attended = x * channel_weights
        spatial_descriptors = torch.cat(
            [attended.mean(dim=1, keepdim=True),
             torch.amax(attended, dim=1, keepdim=True)], dim=1)
        return attended * torch.sigmoid(self.spatial(spatial_descriptors))


class ResidualBlock(nn.Module):
    """A basic residual block, optionally with CBAM before residual addition."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1,
                 use_cbam: bool = False) -> None:
        super().__init__()
        self.conv1 = ConvBNReLU(in_channels, out_channels, stride=stride)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.attention = CBAM(out_channels) if use_cbam else nn.Identity()
        self.shortcut = (
            nn.Identity() if stride == 1 and in_channels == out_channels else
            nn.Sequential(nn.Conv2d(in_channels, out_channels, 1,
                                    stride=stride, bias=False),
                          nn.BatchNorm2d(out_channels))
        )
        self.activation = nn.ReLU(inplace=False)

    def forward(self, x: Tensor) -> Tensor:
        transformed = self.attention(self.conv2(self.conv1(x)))
        return self.activation(transformed + self.shortcut(x))


class PredictionHead(nn.Sequential):
    def __init__(self, in_channels: int, hidden: int, out_channels: int,
                 activation: str = "relu") -> None:
        if activation not in {"relu", "leaky_relu"}:
            raise ValueError("activation must be relu or leaky_relu")
        nonlinear = (nn.LeakyReLU(negative_slope=0.1, inplace=False)
                     if activation == "leaky_relu" else nn.ReLU(inplace=False))
        super().__init__(
            nn.Conv2d(in_channels, hidden, 3, padding=1),
            nonlinear,
            nn.Conv2d(hidden, out_channels, 1),
        )


class TDModelBase(nn.Module):
    """Common metadata, validation and initializers; no backbone is built here.

    Outputs are /4 maps: current heatmap logits (1), sub-cell offsets (2),
    normalized 24-hour displacement dx/dy (2), and future-grade logits (K).
    """

    output_stride = 4

    def __init__(self, architecture: str, num_grades: int, image_size: int,
                 width: int, use_cbam: bool) -> None:
        super().__init__()
        if architecture not in {"early", "dual", "early_multiscale"}:
            raise ValueError("unsupported architecture")
        if num_grades < 2:
            raise ValueError("num_grades must be at least 2")
        if width < 4 or width % 2:
            raise ValueError("width must be an even integer >= 4")
        if image_size < 16 or image_size % 16:
            raise ValueError("image_size must be a positive multiple of 16")
        self.architecture = architecture
        self.num_grades = num_grades
        self.image_size = image_size
        self.width = width
        self.use_cbam = use_cbam

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out",
                                    nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def _validate_inputs(self, ir: Tensor, mw: Tensor, mw_mask: Tensor) -> None:
        # Data-dependent Python checks are intentionally skipped during tracing.
        if torch.jit.is_tracing():
            return
        if ir.ndim != 4 or mw.ndim != 4 or mw_mask.ndim != 4:
            raise ValueError("ir, mw and mw_mask must be BCHW tensors")
        if ir.shape[1] != 7 or mw.shape[1] != 24 or mw_mask.shape[1] != 8:
            raise ValueError("expected 7 IR channels, 24 MW channels, 8 MW masks")
        if ir.shape[0] != mw.shape[0] or ir.shape[0] != mw_mask.shape[0]:
            raise ValueError("input batch sizes differ")
        if ir.shape[-2:] != mw.shape[-2:] or ir.shape[-2:] != mw_mask.shape[-2:]:
            raise ValueError("IR, MW and validity masks must be spatially aligned")
        if ir.shape[-2] % 16 or ir.shape[-1] % 16:
            raise ValueError("input height and width must be multiples of 16")

    def _masked_microwave(self, mw: Tensor, mw_mask: Tensor):
        mask = mw_mask.to(dtype=mw.dtype).clamp(0.0, 1.0)
        rgb_mask = mask.repeat_interleave(3, dim=1)
        # where, rather than multiplication, also safely removes NaN filler
        # values at missing pixels (0 * NaN would remain NaN).
        masked_mw = torch.where(rgb_mask > 0, mw * rgb_mask,
                                torch.zeros_like(mw))
        return masked_mw, mask
