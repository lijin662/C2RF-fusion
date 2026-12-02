"""Source-only gradient confidence; baseline intensity and SSIM are unchanged."""
import torch
import torch.nn.functional as F
import kornia

from ..losses import Fusionloss


class ReliabilityFusionLoss(Fusionloss):
    """Heuristic multiscale confidence, not learned noise/target labels.

    No optical/SAR agreement is required, preserving modality-unique edges.
    """
    def __init__(self, dataset):
        super().__init__()
        self.floor = 0.5 if dataset == 'RoadScene' else 0.25

    def reliability(self, reference):
        with torch.no_grad():
            smooth = kornia.filters.gaussian_blur2d(reference, (5, 5), (1.2, 1.2))
            raw_gradient = self.sobelconv(reference)
            coherent_gradient = self.sobelconv(smooth)
            raw_energy = F.avg_pool2d(raw_gradient, 5, 1, 2, count_include_pad=False)
            coherent_energy = F.avg_pool2d(coherent_gradient, 5, 1, 2, count_include_pad=False)
            confidence = (coherent_energy / (raw_energy + 1e-6)).clamp(0, 1)
            return self.floor + (1 - self.floor) * confidence

    def structure_term(self, loss):
        mode = getattr(self, 'flood_mode', 'none')
        if mode == 'none':
            return loss
        value = float(loss.detach())
        if not hasattr(self, '_flood_ema'):
            self._flood_ema = value
            self._flood_initial = value
        level = 0.95 * (self._flood_initial if mode == 'fixed' else self._flood_ema)
        if mode == 'adaptive':
            self._flood_ema = 0.99 * self._flood_ema + 0.01 * value
        return (loss - level).abs() + level

    def base_forward(self, image_vis, image_ir, generate_img):
        image_y = image_vis[:, :1]
        reliability = self.reliability(image_ir)
        target = torch.maximum(self.sobelconv(image_y), reliability * self.sobelconv(image_ir))
        loss_in = 0.2 * F.l1_loss(image_ir, generate_img) + F.l1_loss(image_y, generate_img)
        loss_grad = F.l1_loss(target, self.sobelconv(generate_img))
        loss_ssim = self.ssim(image_y, generate_img) + self.ssim(image_ir, generate_img)
        return 5 * loss_in + getattr(self, 'gradient_weight', 10.0) * loss_grad + getattr(self, 'structure_weight', 5.0) * self.structure_term(loss_ssim), loss_in, loss_grad, loss_ssim

    def soft_mi(self, source, fused):
        # Differentiable per-image histogram MI surrogate; evaluation stays unchanged.
        x = source[:, :1, ::4, ::4].flatten(1).detach()
        y = fused[:, :1, ::4, ::4].flatten(1)
        centers = torch.linspace(0, 1, 32, device=y.device, dtype=y.dtype)
        def memberships(z):
            return torch.softmax(-0.5 * ((z.unsqueeze(-1) - centers) / 0.04).square(), dim=-1)
        a, b = memberships(x), memberships(y)
        joint = torch.bmm(a.transpose(1, 2), b) / x.shape[1]
        px, py = joint.sum(2, keepdim=True), joint.sum(1, keepdim=True)
        return (joint * (joint.clamp_min(1e-8).log() - (px * py).clamp_min(1e-8).log())).sum((1, 2)).mean() / 3.4657359028

    def forward(self, image_vis, image_ir, generate_img):
        total, loss_in, loss_grad, loss_ssim = self.base_forward(image_vis, image_ir, generate_img)
        if getattr(self, 'mi_weight', 0.0) > 0:
            total = total - self.mi_weight * (self.soft_mi(image_vis, generate_img) + self.soft_mi(image_ir, generate_img))
        vi = image_vis[:, :1]
        ir = image_ir[:, :1]
        def local_std(x, size):
            mean = F.avg_pool2d(x, size, 1, size // 2, count_include_pad=False)
            second = F.avg_pool2d(x.square(), size, 1, size // 2, count_include_pad=False)
            return (second - mean.square()).clamp_min(0).add(1e-6).sqrt()
        contrast = generate_img.new_zeros(())
        for size in (7, 15):
            with torch.no_grad():
                target = torch.maximum(local_std(vi, size), local_std(ir, size))
            contrast = contrast + F.l1_loss(local_std(generate_img, size), target) / 2
        with torch.no_grad():
            gv = kornia.filters.spatial_gradient(vi)
            gi = kornia.filters.spatial_gradient(ir)
            reliability = self.reliability(ir).unsqueeze(2)
            choose_ir = (gi.square().sum(2, keepdim=True) * reliability.square() > gv.square().sum(2, keepdim=True))
            target_gradient = torch.where(choose_ir, reliability * gi, gv)
        detail = F.l1_loss(kornia.filters.spatial_gradient(generate_img), target_gradient)
        return total + getattr(self, 'contrast_weight', 2.0) * contrast + getattr(self, 'detail_weight', 1.0) * detail, loss_in, loss_grad, loss_ssim
