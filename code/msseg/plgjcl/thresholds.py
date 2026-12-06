"""Class-wise patch qualification thresholds by stochastic approximation.

A patch of class c qualifies for the contrastive loss when its foreground
fraction (segmentation: share of the s x s patch covered by class-c pixels;
detection: box area / image area) exceeds Gamma_c. Gamma_c is adapted so that
on average a fraction Lambda of each class's patches qualifies, which keeps
small classes represented without hand-set per-class thresholds.

Update rule. The naive form
    Gamma(n+1) = Gamma(n) + a(n) [Lambda |P_c| - |P_c,Gamma(n)|],
moves the threshold the wrong way (too few patches qualifying raises the
threshold further). The Robbins-Monro iteration with the stated fixed point
(|P_c,Gamma| = Lambda |P_c|) is
    Gamma(n+1) = clip_[0,1]( Gamma(n) + a(n) [ |P_c,Gamma(n)| / |P_c| - Lambda ] ),
which is what is implemented; dividing by |P_c| makes the step size
independent of batch size. a(n) = a0 / (1 + n)^power with 0.5 < power <= 1
satisfies sum a = inf and sum a^2 < inf as stochastic approximation requires. A low Lambda is strict:
few patches qualify.
"""

import torch
from torch import nn


class SAThresholds(nn.Module):
    def __init__(self, num_classes: int, target_frac: float = 0.8, a0: float = 0.1,
                 power: float = 0.6, init: str = "random", seed: int = 0):
        super().__init__()
        assert 0.5 < power <= 1.0, "need sum a(n) = inf and sum a(n)^2 < inf"
        self.target = target_frac
        self.a0 = a0
        self.power = power
        if init == "random":  # paper: "Gamma_ci are initialized randomly"
            g = torch.Generator().manual_seed(seed)
            gamma = torch.rand(num_classes, generator=g)
        else:
            gamma = torch.full((num_classes,), float(init))
        self.register_buffer("gamma", gamma)
        self.register_buffer("steps", torch.zeros(num_classes, dtype=torch.long))

    def qualify(self, fracs: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return fracs > self.gamma[labels]

    @torch.no_grad()
    def update(self, fracs: torch.Tensor, labels: torch.Tensor) -> None:
        """fracs/labels should be the same on every rank (all-gathered)."""
        for c in labels.unique().tolist():
            f = fracs[labels == c]
            q = (f > self.gamma[c]).float().mean()
            a = self.a0 / (1.0 + float(self.steps[c])) ** self.power
            self.gamma[c] = (self.gamma[c] + a * (q - self.target)).clamp(0.0, 1.0)
            self.steps[c] += 1
