"""Coarse-scale structural agreement, added to the reliability loss."""
import torch.nn.functional as F
from .reliability_loss import ReliabilityFusionLoss


class MultiscaleFusionLoss(ReliabilityFusionLoss):
    def __init__(self, dataset, weight=1.):
        super().__init__(dataset)
        self.multiscale_weight = weight

    def forward(self, image_vis, image_ir, generate_img):
        total, intensity, gradient, structure = super().forward(image_vis, image_ir, generate_img)
        coarse = generate_img.new_zeros(())
        # Use the same SSIM11/padded definition at each pooled scale.
        for scale in (2, 4):
            vi, ir, fused = [F.avg_pool2d(x, scale) for x in (image_vis[:, :1], image_ir, generate_img)]
            # The baseline kornia SSIM uses same padding and supports this size.
            coarse = coarse + (self.ssim(vi, fused) + self.ssim(ir, fused)) / 2
        return total + self.multiscale_weight * coarse / 2, intensity, gradient, structure
