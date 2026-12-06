"""Minimal distributed helpers. Every function is a no-op without torch.distributed."""

import torch
import torch.distributed as dist


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def world_size() -> int:
    return dist.get_world_size() if is_dist() else 1


def rank() -> int:
    return dist.get_rank() if is_dist() else 0


@torch.no_grad()
def gather_varlen(x: torch.Tensor) -> torch.Tensor:
    """All-gather tensors whose first dimension differs across ranks.

    Every rank must call this (with N >= 0 rows). Returns the concatenation in
    rank order. Used so that every rank enqueues the same keys and computes the
    same threshold updates.
    """
    if not is_dist():
        return x
    n = torch.tensor([x.shape[0]], device=x.device, dtype=torch.long)
    sizes = [torch.zeros_like(n) for _ in range(world_size())]
    dist.all_gather(sizes, n)
    sizes = [int(s.item()) for s in sizes]
    max_n = max(sizes)
    if max_n == 0:
        return x
    pad_shape = (max_n - x.shape[0],) + tuple(x.shape[1:])
    padded = torch.cat([x, x.new_zeros(pad_shape)], dim=0)
    out = [torch.empty_like(padded) for _ in range(world_size())]
    dist.all_gather(out, padded.contiguous())
    return torch.cat([o[:s] for o, s in zip(out, sizes)], dim=0)


@torch.no_grad()
def all_reduce_sum(x: torch.Tensor) -> torch.Tensor:
    if is_dist():
        dist.all_reduce(x)
    return x
