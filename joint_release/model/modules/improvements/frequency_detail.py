"""Opt-in low/high frequency residual on top of the spatial expert mixer."""
import torch
from torch import nn
import torch.nn.functional as F
from .detail_experts import DetailExperts


class FrequencyDetailExperts(DetailExperts):
    def __init__(self, channels=64):
        super().__init__(channels, routing='learned')
        hidden = max(8, channels // 2)
        self.frequency = nn.Sequential(
            nn.Conv2d(4 * channels, hidden, 1), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden), nn.GELU(),
            nn.Conv2d(hidden, channels, 1))
        # Start exactly at the v1 expert output; learn an optional correction.
        nn.init.zeros_(self.frequency[-1].weight)
        nn.init.zeros_(self.frequency[-1].bias)

    def forward(self, ir, vi):
        mixed = super().forward(ir, vi)
        low_ir = F.avg_pool2d(ir, 5, 1, 2, count_include_pad=False)
        low_vi = F.avg_pool2d(vi, 5, 1, 2, count_include_pad=False)
        bands = torch.cat([low_ir, low_vi, ir - low_ir, vi - low_vi], dim=1)
        return mixed + self.frequency(bands)
