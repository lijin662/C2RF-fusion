"""Shared local-contrast refinement of the fused detail features."""
import torch
from torch import nn
from torch.nn import functional as F


class ContextCalibratedResidual(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, detail):
        values = detail.float()
        local_mean = F.avg_pool2d(values, 5, 1, 2, count_include_pad=False)
        residual = values - local_mean
        activity = residual.abs().mean(dim=1, keepdim=True)
        context = F.avg_pool2d(activity, 7, 1, 3, count_include_pad=False)
        gate = activity / (activity + context + 1e-5)
        return detail + (0.25 * self.gain.tanh() * gate * residual).to(detail.dtype)
