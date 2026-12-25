"""Multiscale detail routing shared by visible/IR and optical/SAR fusion."""
import torch
from torch import nn
from torch.nn import functional as F


class MultiscaleDetailResidual(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(1, channels, 1, 1))

    @staticmethod
    def pyramid(features):
        fine = features - F.avg_pool2d(features, 3, stride=1, padding=1, count_include_pad=False)
        coarse = features - F.avg_pool2d(features, 7, stride=1, padding=3, count_include_pad=False)
        coherence = F.cosine_similarity(fine.float(), coarse.float(), dim=1, eps=1e-5)
        return fine, coherence.clamp(0, 1).unsqueeze(1).to(features.dtype)

    def forward(self, fused, first, second):
        first, first_coherence = self.pyramid(first)
        second, second_coherence = self.pyramid(second)
        # A coherent edge can contribute even when it appears in only one modality.
        first_weight, second_weight = first_coherence.square(), second_coherence.square()
        detail = (first_weight * first + second_weight * second) / (1 + first_weight + second_weight)
        # Zero gain preserves the source checkpoint, and its slope supports short continuation.
        return fused + 0.5 * (8 * self.gain).tanh().to(fused.dtype) * detail
