"""Bounded complementary corrections to the original cross-modal gates."""
import torch
from torch import nn
import torch.nn.functional as F


class ComplementaryGate(nn.Module):
    def __init__(self, original_gate, channels=64):
        super().__init__()
        self.original = original_gate
        hidden = max(8, channels // 2)
        self.correction = nn.Sequential(
            nn.Conv2d(4 * channels, hidden, 1), nn.GELU(),
            nn.Conv2d(hidden, hidden, 5, padding=2, groups=hidden), nn.GELU(),
            nn.Conv2d(hidden, 2 * channels, 1))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, ir, vi):
        base_ir, base_vi = self.original(ir, vi)
        a, b = F.normalize(ir, dim=1), F.normalize(vi, dim=1)
        context = torch.cat([a, b, (a - b).abs(), a * b], dim=1)
        ci, cv = self.correction(context).tanh().chunk(2, dim=1)
        # Stay in [0,1]; zero initialization exactly preserves the old gates.
        return (base_ir + 0.5 * ci * base_ir * (1 - base_ir),
                base_vi + 0.5 * cv * base_vi * (1 - base_vi))
