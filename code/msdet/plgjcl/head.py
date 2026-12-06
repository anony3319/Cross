"""Projection head h (h_q / h_k) and masked average pooling."""

import torch
import torch.nn.functional as F
from torch import nn


class ProjectionHead(nn.Module):
    """MoCo v2 / JCL style MLP: Linear -> ReLU -> Linear. Output is L2-normalised by the caller."""

    def __init__(self, in_dim: int = 2048, hidden: int = 2048, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def masked_avg_pool(feat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """feat [P, C, h, w], mask [P, 1, H, W] -> [P, C]. Averages only over the class
    region of the patch (blackened pixels carry no class evidence); falls back to plain
    average pooling when the downsampled mask is empty."""
    m = F.interpolate(mask.float(), size=feat.shape[-2:], mode="area")
    denom = m.sum((2, 3))
    pooled = (feat.float() * m).sum((2, 3)) / denom.clamp(min=1e-6)
    gap = feat.float().mean((2, 3))
    return torch.where(denom > 1e-6, pooled, gap).to(feat.dtype)
