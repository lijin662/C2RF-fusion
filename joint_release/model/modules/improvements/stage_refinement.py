"""Shared residual refinements for the encoder and decoder stages."""
import torch
from torch import nn
from torch.nn import functional as F


def smooth(x, window):
    return F.avg_pool2d(x, window, stride=1, padding=window // 2, count_include_pad=False)


class EncoderDetailRefinement(nn.Module):
    """Refine each modality's encoded detail before cross-modal fusion."""
    def __init__(self, channels=64):
        super().__init__()
        self.gain = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, features):
        fine = features - smooth(features, 3)
        coarse = features - smooth(features, 7)
        coherence = F.cosine_similarity(fine.float(), coarse.float(), dim=1, eps=1e-5)
        confidence = coherence.clamp(0, 1).unsqueeze(1).to(features.dtype)
        return features + 0.25 * (8 * self.gain).tanh().to(features.dtype) * confidence * fine


class DecoderScaleRefinement(nn.Module):
    """Correct local detail and centered low-frequency contrast after decoding."""
    def __init__(self):
        super().__init__()
        self.detail = nn.Parameter(torch.zeros(()))
        self.contrast = nn.Parameter(torch.zeros(()))

    def forward(self, decoded):
        value = decoded.float()
        local = smooth(value, 5)
        low = local - local.mean(dim=(-2, -1), keepdim=True)
        correction = 0.25 * ((8 * self.detail).tanh() * (value - local) +
                             (8 * self.contrast).tanh() * low)
        return decoded + correction.to(decoded.dtype)
