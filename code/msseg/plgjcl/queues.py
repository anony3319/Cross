"""Class-specific key queues E_c.

Each queue holds the latest teacher (key-encoder) embeddings of patches of one
class: the mean over the key views of each patch. The class-conditional key
distributions N(mu_c, Sigma_c) used by PLGJCL are estimated from these queues.
"""

import torch
from torch import nn


class ClassQueues(nn.Module):
    def __init__(self, num_classes: int, dim: int, length: int):
        super().__init__()
        self.num_classes = num_classes
        self.dim = dim
        self.length = length
        self.register_buffer("feats", torch.zeros(num_classes, length, dim))
        self.register_buffer("ptr", torch.zeros(num_classes, dtype=torch.long))
        self.register_buffer("count", torch.zeros(num_classes, dtype=torch.long))

    @torch.no_grad()
    def enqueue(self, keys: torch.Tensor, labels: torch.Tensor) -> None:
        """FIFO enqueue/dequeue per class. keys: [N, D], labels: [N]."""
        if keys.numel() == 0:
            return
        keys = keys.detach().to(self.feats.dtype)
        for c in labels.unique().tolist():
            k = keys[labels == c]
            n = k.shape[0]
            if n >= self.length:
                k, n = k[-self.length:], self.length
            p = int(self.ptr[c])
            idx = (p + torch.arange(n, device=self.feats.device)) % self.length
            self.feats[c, idx] = k
            self.ptr[c] = (p + n) % self.length
            self.count[c] = min(int(self.count[c]) + n, self.length)

    def valid(self, min_count: int) -> torch.Tensor:
        """Bool [C]: classes whose queue holds enough keys to estimate statistics."""
        return self.count >= max(min_count, 2)

    def entries_mask(self) -> torch.Tensor:
        """Bool [C, L]: which slots are filled."""
        ar = torch.arange(self.length, device=self.feats.device)
        return ar[None, :] < self.count[:, None]

    @torch.no_grad()
    def stats(self):
        """Per-class mean [C, D] and (unbiased) covariance [C, D, D] over filled slots."""
        mask = self.entries_mask().to(self.feats.dtype)[..., None]  # [C, L, 1]
        n = self.count.clamp(min=1).to(self.feats.dtype)
        mu = (self.feats * mask).sum(1) / n[:, None]
        xc = (self.feats - mu[:, None, :]) * mask
        cov = torch.einsum("cld,cle->cde", xc, xc) / (n - 1).clamp(min=1)[:, None, None]
        return mu, cov
