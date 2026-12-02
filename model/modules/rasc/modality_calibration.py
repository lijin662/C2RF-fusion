"""RMSC: deterministic optical contrast and SAR speckle calibration.

The operations match the selected OSDataset v65 tensor path exactly.
"""
import torch.nn.functional as F


def calibrate_optical(vi):
    center = vi.mean(dim=(-2, -1), keepdim=True)
    return (center + 1.03 * (vi - center)).clamp(0, 1)


def calibrate_sar(ir):
    padded = F.pad(ir, (1, 1, 1, 1), mode='replicate')
    mean = F.avg_pool2d(padded, 3, stride=1)
    variance = (F.avg_pool2d(padded.square(), 3, stride=1) - mean.square()).clamp_min(0)
    shrinkage = 0.10 * (0.01 * mean.square()) / (variance + 0.01 * mean.square() + 1e-6)
    return ir + shrinkage * (mean - ir)
