"""Add a bounded low-frequency contrast residual to shared detail fusion."""
import torch
from torch import nn
from torch.nn import functional as F

from .multiscale_detail_residual import MultiscaleDetailResidual


class ContrastDetailResidual(MultiscaleDetailResidual):
    def __init__(self, channels=64):
        super().__init__(channels)
        self.contrast_gain = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, fused, first, second):
        detail = super().forward(fused, first, second)
        smooth = F.avg_pool2d(fused.float(), 7, stride=1, padding=3, count_include_pad=False)
        centered = smooth - smooth.mean(dim=(-2, -1), keepdim=True)
        strength = 0.25 * (8 * self.contrast_gain).tanh()
        return detail + (strength * centered).to(fused.dtype)
