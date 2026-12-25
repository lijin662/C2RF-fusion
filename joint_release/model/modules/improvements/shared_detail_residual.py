"""Cross-modal detail residual placed between feature fusion and decoding."""
import torch
from torch import nn
from torch.nn import functional as F


class SharedDetailResidual(nn.Module):
    def __init__(self, channels=64):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(1, channels, 1, 1))

    @staticmethod
    def high_pass(features):
        return features - F.avg_pool2d(features, 3, stride=1, padding=1, count_include_pad=False)

    def forward(self, fused, first, second):
        first, second = self.high_pass(first), self.high_pass(second)
        # Channel-normalized agreement downweights modality-exclusive noise.
        agreement = F.cosine_similarity(first.float(), second.float(), dim=1, eps=1e-5)
        agreement = agreement.clamp(0, 1).unsqueeze(1).to(fused.dtype)
        # Cross-modally supported details refine the already fused detail features.
        detail = 0.25 * agreement * (first + second)
        return fused + self.gain.tanh().to(fused.dtype) * detail
