"""Key views of a patch, built on the GPU.

Each patch is augmented as in JCL (which uses the
MoCo v2 recipe: random resized crop, flip, colour jitter, grayscale) and the
mean of their key-encoder embeddings is enqueued. Doing this on the GPU
avoids a round trip to the data loader for every patch.
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def _affine_crop_flip(n, scale=(0.4, 1.0), ratio=(3 / 4, 4 / 3), generator=None, device="cpu"):
    """Affine matrices [n, 2, 3] for random resized crop + horizontal flip (sampling stays inside)."""
    area = torch.empty(n, device=device).uniform_(*scale, generator=generator)
    logr = torch.empty(n, device=device).uniform_(math.log(ratio[0]), math.log(ratio[1]), generator=generator)
    r = torch.exp(logr)
    sw = torch.sqrt(area * r).clamp(max=1.0)
    sh = torch.sqrt(area / r).clamp(max=1.0)
    cx = (torch.rand(n, generator=generator, device=device) * 2 - 1) * (1 - sw)
    cy = (torch.rand(n, generator=generator, device=device) * 2 - 1) * (1 - sh)
    flip = torch.where(torch.rand(n, generator=generator, device=device) < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3, device=device)
    theta[:, 0, 0] = sw * flip
    theta[:, 0, 2] = cx
    theta[:, 1, 1] = sh
    theta[:, 1, 2] = cy
    return theta


def _rand(n, lo, hi, generator, device):
    return torch.empty(n, 1, 1, 1, device=device).uniform_(lo, hi, generator=generator)


@torch.no_grad()
def make_key_views(
    patches: torch.Tensor,
    masks: torch.Tensor,
    n_views: int,
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    generator: Optional[torch.Generator] = None,
    jitter: float = 0.4,
    gray_p: float = 0.2,
    channel_order: str = "rgb",
):
    """patches [P, 3, s, s] normalised, masks [P, 1, s, s].

    Returns views [n_views * P, 3, s, s] and their masks, ordered view-major
    (view v of patch i is row v * P + i). Pixels outside the (warped) mask stay
    black, as in the original patch.
    """
    P = patches.shape[0]
    if P == 0 or n_views == 0:
        return patches.new_zeros(0, *patches.shape[1:]), masks.new_zeros(0, *masks.shape[1:])
    dev = patches.device
    dtype = patches.dtype
    C = patches.shape[1]  # 3, or 6 for two sensors (visible, aux): colour jitter on the visible channels only
    mean_all = torch.tensor(mean, device=dev, dtype=torch.float32).view(1, -1, 1, 1)
    std_all = torch.tensor(std, device=dev, dtype=torch.float32).view(1, -1, 1, 1)
    assert mean_all.shape[1] == C, "mean/std must have one value per channel"
    mean_t, std_t = mean_all[:, :3], std_all[:, :3]
    x = patches.float().repeat(n_views, 1, 1, 1)
    m = masks.float().repeat(n_views, 1, 1, 1)
    n = x.shape[0]

    theta = _affine_crop_flip(n, generator=generator, device=dev)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    m = (F.grid_sample(m, grid, mode="bilinear", padding_mode="zeros", align_corners=False) > 0.5).float()

    # colour jitter in [0, 1] pixel space
    x_aux = x[:, 3:]
    x = x[:, :3]
    img = (x * std_t + mean_t).clamp(0, 1)
    w = torch.tensor([0.299, 0.587, 0.114] if channel_order == "rgb" else [0.114, 0.587, 0.299],
                     device=dev).view(1, 3, 1, 1)
    apply = (torch.rand(n, 1, 1, 1, generator=generator, device=dev) < 0.8).float()
    b = _rand(n, 1 - jitter, 1 + jitter, generator, dev)
    c = _rand(n, 1 - jitter, 1 + jitter, generator, dev)
    sat = _rand(n, 1 - jitter, 1 + jitter, generator, dev)
    jit = img * b
    gray = (jit * w).sum(1, keepdim=True)
    jit = (jit - gray.mean((2, 3), keepdim=True)) * c + gray.mean((2, 3), keepdim=True)
    gray = (jit * w).sum(1, keepdim=True)
    jit = (jit - gray) * sat + gray
    img = apply * jit.clamp(0, 1) + (1 - apply) * img
    to_gray = (torch.rand(n, 1, 1, 1, generator=generator, device=dev) < gray_p).float()
    img = to_gray * (img * w).sum(1, keepdim=True).expand_as(img) + (1 - to_gray) * img

    x = torch.cat([(img - mean_t) / std_t, x_aux], 1)
    black = (0 - mean_all) / std_all
    x = x * m + black * (1 - m)
    return x.to(dtype), m.to(masks.dtype)
