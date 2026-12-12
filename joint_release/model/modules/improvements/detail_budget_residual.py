"""Route additional detail preferentially where fused detail energy is low."""
import torch
from torch.nn import functional as F

from .multiscale_detail_residual import MultiscaleDetailResidual


class DetailBudgetResidual(MultiscaleDetailResidual):
    @staticmethod
    def energy(features):
        return F.avg_pool2d(features.float().square().mean(dim=1, keepdim=True), 5, 1, 2,
                            count_include_pad=False)

    def forward(self, fused, first, second):
        source_energy = torch.maximum(self.energy(self.pyramid(first)[0]), self.energy(self.pyramid(second)[0]))
        fused_energy = self.energy(self.pyramid(fused)[0])
        headroom = ((source_energy - fused_energy).clamp_min(0) / (source_energy + 1e-5)).to(fused.dtype)
        correction = super().forward(fused, first, second) - fused
        return fused + headroom * correction
