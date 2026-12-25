"""Dense spatial expert mixing for the detail branch (all experts execute)."""
import torch
from torch import nn
import torch.nn.functional as F


EXPERT_NAMES = ('local', 'context', 'smooth')


class DetailExperts(nn.Module):
    def __init__(self, channels=64, routing='learned'):
        super().__init__()
        if routing not in {'learned', 'mean'}:
            raise ValueError('Unknown routing: %s' % routing)
        self.routing = routing
        hidden = max(8, channels // 2)
        self.project = nn.Conv2d(channels * 2, hidden, 1)
        self.experts = nn.ModuleList([
            self.expert(hidden, channels, dilation=1),
            self.expert(hidden, channels, dilation=2),
            nn.Sequential(nn.AvgPool2d(5, stride=1, padding=2, count_include_pad=False),
                          self.expert(hidden, channels, dilation=1)),
        ])
        # Instantiate the router for both variants so initialization and parameter
        # counts match. The mean control bypasses it and has no router gradients.
        self.router = nn.Sequential(nn.Conv2d(channels * 3, hidden, 1), nn.GELU(),
                                    nn.Conv2d(hidden, 3, 3, padding=1))
        nn.init.normal_(self.router[-1].weight, std=0.01)
        nn.init.zeros_(self.router[-1].bias)
        self.last_routes = None
        self.balance_loss = None

    @staticmethod
    def expert(hidden, channels, dilation):
        return nn.Sequential(
            nn.Conv2d(hidden, hidden, 3, padding=dilation, dilation=dilation, groups=hidden),
            nn.GELU(), nn.Conv2d(hidden, channels, 1))

    def forward(self, ir, vi):
        feature = self.project(torch.cat([ir, vi], dim=1))
        if self.routing == 'learned':
            logits = self.router(torch.cat([ir, vi, (ir - vi).abs()], dim=1))
            routes = logits.float().softmax(dim=1)
            usage = routes.mean(dim=(0, 2, 3))
            # Batch-level soft-usage regularizer; zero at equal average usage.
            self.balance_loss = 3 * (usage - 1 / 3).square().sum()
        else:
            routes = feature.new_full((feature.shape[0], 3, *feature.shape[-2:]), 1 / 3,
                                      dtype=torch.float32)
            self.balance_loss = routes.new_zeros(())
        self.last_routes = routes.detach()
        # Shared sum keeps the AFF branch's initial output scale; experts add residuals.
        residual = sum(routes[:, i:i + 1].to(feature.dtype) * expert(feature)
                       for i, expert in enumerate(self.experts))
        return ir + vi + residual

    def statistics(self):
        if self.last_routes is None:
            return {}
        routes = self.last_routes
        soft = routes.mean(dim=(0, 2, 3))
        hard = F.one_hot(routes.argmax(dim=1), num_classes=3).float().mean(dim=(0, 1, 2))
        entropy = -(routes * routes.clamp_min(1e-8).log()).sum(dim=1).mean()
        result = {'entropy': entropy.item()}
        for i, name in enumerate(EXPERT_NAMES):
            result['soft_' + name] = soft[i].item()
            result['winner_' + name] = hard[i].item()
        return result
