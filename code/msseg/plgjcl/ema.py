"""Mean teacher / momentum encoder update and a BN helper."""

from contextlib import contextmanager

import torch
from torch import nn


@torch.no_grad()
def ema_update(teacher: nn.Module, student: nn.Module, momentum: float) -> None:
    """theta_k <- alpha * theta_k + (1 - alpha) * theta_q for encoder, projection head and
    decoder alike. Floating-point buffers (BN running statistics) follow the same average;
    integer buffers are copied."""
    s_params = dict(student.named_parameters())
    for name, t in teacher.named_parameters():
        t.mul_(momentum).add_(s_params[name].detach(), alpha=1 - momentum)
    s_bufs = dict(student.named_buffers())
    for name, t in teacher.named_buffers():
        s = s_bufs.get(name)
        if s is None:
            continue
        if t.dtype.is_floating_point:
            t.mul_(momentum).add_(s, alpha=1 - momentum)
        else:
            t.copy_(s)


def ema_momentum(step: int, max_momentum: float) -> float:
    """Standard warm-up of the EMA rate: min(1 - 1/(step + 1), max)."""
    return min(1.0 - 1.0 / (step + 1.0), max_momentum)


@contextmanager
def bn_stats_frozen(model: nn.Module):
    """Run a training-mode forward without updating BN running statistics.

    Patches are small, blackened crops whose statistics differ from full images;
    letting them into the running averages would skew the teacher (which runs in
    eval mode) and the evaluation model. Normalisation still uses batch statistics."""
    saved = []
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            saved.append((m, m.momentum))
            m.momentum = 0.0
    try:
        yield
    finally:
        for m, mom in saved:
            m.momentum = mom
