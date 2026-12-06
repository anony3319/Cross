"""Class-wise windows on the decoder feature map (PLGJCL v2, feature-level masking).

The patch-based form cuts s x s patches around class regions, blackens the pixels of other classes
and encodes every patch again. Here the image is encoded once: each window keeps the
fraction of every feature cell that its class covers, and the decoder features are pooled
with these weights. The windows are those s x s patches laid on a grid (stride s/2),
and the class fraction of a window is the same quantity the SA thresholds act on.
v3 adds windows at several sizes, hard query selection and pixel-level queries.
"""

import math
from typing import Dict, Optional

import torch
import torch.nn.functional as F


def fraction_maps(label_map: torch.Tensor, classes, down: int) -> torch.Tensor:
    """label_map [B, H, W] (255 = ignore) -> [B, len(classes), ceil(H/down), ceil(W/down)],
    the fraction of each feature cell covered by each class (one pooling call for all classes)."""
    ct = torch.as_tensor(classes, device=label_map.device, dtype=label_map.dtype)
    m = (label_map[:, None] == ct[None, :, None, None]).float()
    return F.avg_pool2d(m, down, down, ceil_mode=True)


def _present_classes(label_map: torch.Tensor, nclass: int, skip_class: Optional[int]):
    return [c for c in label_map.unique().tolist() if c != 255 and c < nclass and c != skip_class]


def _empty_regions(dev, h, w):
    z = torch.zeros(0, dtype=torch.long, device=dev)
    return {"img": z, "cls": z.clone(), "frac": torch.zeros(0, device=dev), "weights": torch.zeros(0, h, w, device=dev)}


def _windows(fm: torch.Tensor, ct: torch.Tensor, win: int, stride: int, down: int, min_px: int, max_per: int,
             generator: Optional[torch.Generator]) -> Dict[str, torch.Tensor]:
    """Windows from fraction maps fm [B, K, h, w] of classes ct [K]: for every image and class, up to
    max_per windows chosen uniformly at random (top-k of uniform scores) among those with at least
    min_px pixels of the class. No per-region Python work."""
    dev = fm.device
    B, K, h, w = fm.shape
    wf, sf = max(1, win // down), max(1, stride // down)
    wf = min(wf, h, w)
    frac = F.avg_pool2d(fm.reshape(B * K, 1, h, w), wf, sf)[:, 0]
    nh, nw = frac.shape[-2:]
    frac = frac.reshape(B, K, nh * nw)
    cells = (frac * wf * wf * down * down) >= min_px
    r = torch.rand(cells.shape, generator=generator).to(dev)
    r = torch.where(cells, r, torch.full_like(r, -1.0))
    val, idx = r.topk(min(max_per, nh * nw), dim=-1)
    b, ci, j = (val >= 0).nonzero(as_tuple=True)
    if b.numel() == 0:
        return _empty_regions(dev, h, w)
    cell = idx[b, ci, j]
    y0 = (cell // nw) * sf
    x0 = (cell % nw) * sf
    yy = torch.arange(h, device=dev)[None, :, None]
    xx = torch.arange(w, device=dev)[None, None, :]
    box = (yy >= y0[:, None, None]) & (yy < (y0 + wf)[:, None, None]) & \
          (xx >= x0[:, None, None]) & (xx < (x0 + wf)[:, None, None])
    return {"img": b, "cls": ct[ci], "frac": frac[b, ci, cell], "weights": fm[b, ci] * box}


def window_regions(label_map: torch.Tensor, nclass: int, win: int, stride: int, down: int,
                   min_px: int, max_per: int, skip_class: Optional[int] = None,
                   generator: Optional[torch.Generator] = None) -> Dict[str, torch.Tensor]:
    """Windows of size win (pixels) on a grid with the given stride; for every image and class,
    up to max_per random windows that contain at least min_px pixels of the class.
    Returns img [R], cls [R], frac [R] (class pixels / win^2) and weights [R, h, w] at the
    feature resolution (1/down)."""
    H, W = label_map.shape[-2:]
    classes = _present_classes(label_map, nclass, skip_class)
    if not classes:
        return _empty_regions(label_map.device, -(-H // down), -(-W // down))
    ct = torch.tensor(classes, device=label_map.device)
    return _windows(fraction_maps(label_map, classes, down), ct, win, stride, down, min_px, max_per, generator)


def multiscale_regions(label_map: torch.Tensor, nclass: int, wins, down: int, min_px: int, max_per: int,
                       skip_class: Optional[int] = None,
                       generator: Optional[torch.Generator] = None) -> Dict[str, torch.Tensor]:
    """window_regions at several window sizes (stride win/2 each), concatenated: small windows
    give near pixel-level queries on thin structures and boundaries, large ones carry context.
    The fraction maps are computed once for all sizes."""
    H, W = label_map.shape[-2:]
    classes = _present_classes(label_map, nclass, skip_class)
    if not classes:
        return _empty_regions(label_map.device, -(-H // down), -(-W // down))
    ct = torch.tensor(classes, device=label_map.device)
    fm = fraction_maps(label_map, classes, down)
    out = None
    for w in wins:
        part = _windows(fm, ct, int(w), max(1, int(w) // 2), down, min_px, max_per, generator)
        out = part if out is None else cat_regions(out, part, 0)
    return out


def hard_cap(labels: torch.Tensor, hardness: torch.Tensor, max_n: int, hard_frac: float,
             generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Class-balanced selection of at most max_n regions (round-robin over classes, as
    cap_patches_balanced) in which a fraction hard_frac of each class's picks are its hardest
    regions (lowest confidence in their class, ReCo-style hard queries) and the rest are random."""
    n = labels.numel()
    if n <= max_n:
        return torch.arange(n, device=labels.device)
    dev = labels.device
    perm = torch.randperm(n, generator=generator).to(dev)
    lab, hard = labels[perm].tolist(), hardness[perm].float().tolist()
    rank_in_class = [0] * n
    by_class: Dict[int, list] = {}
    for i, c in enumerate(lab):
        by_class.setdefault(c, []).append(i)
    for idx in by_class.values():
        hard_order = sorted(idx, key=lambda i: -hard[i])  # random order (perm) breaks ties
        taken, h_ptr, r_ptr, n_hard = set(), 0, 0, 0
        for k in range(len(idx)):
            if n_hard < math.ceil(hard_frac * (k + 1)):
                while hard_order[h_ptr] in taken:
                    h_ptr += 1
                pick = hard_order[h_ptr]
                n_hard += 1
            else:
                while idx[r_ptr] in taken:
                    r_ptr += 1
                pick = idx[r_ptr]
            taken.add(pick)
            rank_in_class[pick] = k
    rk = torch.tensor(rank_in_class, device=dev)
    order = torch.argsort(rk * (n + 1) + torch.arange(n, device=dev))
    return perm[order[:max_n]]


def pixel_queries(label_map: torch.Tensor, nclass: int, n_per_class: int, down: int, pure: float = 0.9,
                  skip_class: Optional[int] = None, score4: Optional[torch.Tensor] = None, hard_frac: float = 0.0,
                  generator: Optional[torch.Generator] = None) -> Dict[str, torch.Tensor]:
    """Pixel-level queries (U2PL / ReCo anchors): feature cells (1/down) at least `pure` covered by one
    class; per class up to n_per_class cells over the batch, of which a fraction hard_frac are the
    cells with the lowest confidence (score4: [B, C, h, w] class probabilities or [B, 1, h, w]
    confidences) and the rest random. Returns img, y, x, cls [P]. All classes at once (top-k)."""
    dev = label_map.device
    z = torch.zeros(0, dtype=torch.long, device=dev)
    classes = _present_classes(label_map, nclass, skip_class)
    if not classes:
        return {"img": z, "y": z.clone(), "x": z.clone(), "cls": z.clone()}
    ct = torch.tensor(classes, device=dev)
    fm = fraction_maps(label_map, classes, down)
    B, K, h, w = fm.shape
    cand = (fm >= pure).permute(1, 0, 2, 3).reshape(K, -1)
    n = cand.shape[1]
    k_total = min(n_per_class, n)
    k_hard = min(int(round(hard_frac * n_per_class)), k_total) if score4 is not None else 0
    r = torch.rand(cand.shape, generator=generator).to(dev)
    taken = torch.zeros_like(cand)
    idx_parts, ok_parts = [], []
    if k_hard > 0:
        conf = score4[:, ct] if score4.shape[1] > 1 else score4.expand(-1, K, -1, -1)
        conf = conf.float().permute(1, 0, 2, 3).reshape(K, -1)
        hv, hi = torch.where(cand, -conf, torch.full_like(conf, float("-inf"))).topk(k_hard, dim=1)
        hok = hv > float("-inf")
        taken.scatter_(1, hi, hok)
        idx_parts.append(hi)
        ok_parts.append(hok)
    if k_total - k_hard > 0:
        rv, ri = torch.where(cand & ~taken, r, torch.full_like(r, -1.0)).topk(k_total - k_hard, dim=1)
        idx_parts.append(ri)
        ok_parts.append(rv >= 0)
    if not idx_parts:
        return {"img": z, "y": z.clone(), "x": z.clone(), "cls": z.clone()}
    idx, ok = torch.cat(idx_parts, 1), torch.cat(ok_parts, 1)
    kk, jj = ok.nonzero(as_tuple=True)
    flat = idx[kk, jj]
    return {"img": flat // (h * w), "y": (flat % (h * w)) // w, "x": flat % w, "cls": ct[kk]}


def mask_regions(mask: torch.Tensor, win: int, stride: int, down: int, min_px: int, max_per: int,
                 generator: Optional[torch.Generator] = None) -> Dict[str, torch.Tensor]:
    """Windows over a binary mask [B, H, W] (e.g. unreliable pixels), same layout as window_regions."""
    lab = torch.where(mask, torch.zeros_like(mask, dtype=torch.long), torch.full_like(mask, 255, dtype=torch.long))
    return window_regions(lab, 1, win, stride, down, min_px, max_per, generator=generator)


def select_regions(R: Dict[str, torch.Tensor], keep: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {k: v[keep] for k, v in R.items()}


def cat_regions(a: Dict[str, torch.Tensor], b: Dict[str, torch.Tensor], offset: int) -> Dict[str, torch.Tensor]:
    """Concatenate regions of two image batches; b's image indices are shifted by offset."""
    return {"img": torch.cat([a["img"], b["img"] + offset]), "cls": torch.cat([a["cls"], b["cls"]]),
            "frac": torch.cat([a["frac"], b["frac"]]), "weights": torch.cat([a["weights"], b["weights"]])}


class UnreliableQueue(torch.nn.Module):
    """FIFO of teacher embeddings of low-confidence regions with their mean class probabilities
    (U2PL): a region is a negative for class c when c is not among its top-ranked classes."""

    def __init__(self, length: int, dim: int, nclass: int):
        super().__init__()
        self.length = length
        self.register_buffer("feats", torch.zeros(length, dim))
        self.register_buffer("probs", torch.zeros(length, nclass))
        self.register_buffer("ptr", torch.zeros((), dtype=torch.long))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def enqueue(self, feats: torch.Tensor, probs: torch.Tensor) -> None:
        n = feats.shape[0]
        if n == 0:
            return
        if n > self.length:
            feats, probs, n = feats[-self.length:], probs[-self.length:], self.length
        idx = (int(self.ptr) + torch.arange(n, device=self.feats.device)) % self.length
        self.feats[idx] = feats.to(self.feats.dtype)
        self.probs[idx] = probs.to(self.probs.dtype)
        self.ptr.fill_((int(self.ptr) + n) % self.length)
        self.count.fill_(min(int(self.count) + n, self.length))

    def negatives(self, low_rank: int):
        """(feats [M, D], allowed [C, M]) with allowed[c, j] = class c is not among the
        low_rank most probable classes of region j."""
        m = int(self.count)
        if m == 0:
            return None
        p = self.probs[:m]
        rank = p.argsort(1, descending=True).argsort(1)
        return self.feats[:m], (rank >= low_rank).t()
