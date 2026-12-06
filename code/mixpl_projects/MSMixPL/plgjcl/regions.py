"""Class-wise windows on the decoder feature map (PLGJCL v2, feature-level masking).

The patch-based form cuts s x s patches around class regions, blackens the pixels of other classes
and encodes every patch again. Here the image is encoded once: each window keeps the
fraction of every feature cell that its class covers, and the decoder features are pooled
with these weights. The windows are those s x s patches laid on a grid (stride s/2),
and the class fraction of a window is the same quantity the SA thresholds act on.
"""

from typing import Dict, Optional

import torch
import torch.nn.functional as F


def fraction_maps(label_map: torch.Tensor, classes, down: int) -> torch.Tensor:
    """label_map [B, H, W] (255 = ignore) -> [B, len(classes), ceil(H/down), ceil(W/down)],
    the fraction of each feature cell covered by each class."""
    out = []
    for c in classes:
        m = (label_map == c).float()[:, None]
        out.append(F.avg_pool2d(m, down, down, ceil_mode=True)[:, 0])
    return torch.stack(out, 1)


def window_regions(label_map: torch.Tensor, nclass: int, win: int, stride: int, down: int,
                   min_px: int, max_per: int, skip_class: Optional[int] = None,
                   generator: Optional[torch.Generator] = None) -> Dict[str, torch.Tensor]:
    """Windows of size win (pixels) on a grid with the given stride; for every image and class,
    up to max_per random windows that contain at least min_px pixels of the class.
    Returns img [R], cls [R], frac [R] (class pixels / win^2) and weights [R, h, w] at the
    feature resolution (1/down)."""
    dev = label_map.device
    B, H, W = label_map.shape
    classes = [c for c in label_map.unique().tolist() if c != 255 and c < nclass and c != skip_class]
    empty = {"img": torch.zeros(0, dtype=torch.long, device=dev), "cls": torch.zeros(0, dtype=torch.long, device=dev),
             "frac": torch.zeros(0, device=dev),
             "weights": torch.zeros(0, -(-H // down), -(-W // down), device=dev)}
    if not classes:
        return empty
    fm = fraction_maps(label_map, classes, down)
    h, w = fm.shape[-2:]
    wf, sf = max(1, win // down), max(1, stride // down)
    wf = min(wf, h, w)
    frac = F.avg_pool2d(fm.view(B * len(classes), 1, h, w), wf, sf)[:, 0]
    nh, nw = frac.shape[-2:]
    frac = frac.view(B, len(classes), nh, nw)
    cells = (frac * wf * wf * down * down) >= min_px
    imgs, clss, fracs, ys, xs = [], [], [], [], []
    for b, ci in cells.nonzero(as_tuple=False)[:, :2].unique(dim=0).tolist():
        cand = cells[b, ci].nonzero(as_tuple=False)
        if cand.shape[0] > max_per:
            pick = torch.randperm(cand.shape[0], generator=generator)[:max_per].to(dev)
            cand = cand[pick]
        for y, x in cand.tolist():
            imgs.append(b)
            clss.append(classes[ci])
            fracs.append(frac[b, ci, y, x])
            ys.append(y * sf)
            xs.append(x * sf)
    if not imgs:
        return empty
    img = torch.tensor(imgs, device=dev)
    cls = torch.tensor(clss, device=dev)
    ci_of = {c: i for i, c in enumerate(classes)}
    cidx = torch.tensor([ci_of[c] for c in clss], device=dev)
    yy = torch.arange(h, device=dev)[None, :, None]
    xx = torch.arange(w, device=dev)[None, None, :]
    y0 = torch.tensor(ys, device=dev)[:, None, None]
    x0 = torch.tensor(xs, device=dev)[:, None, None]
    box = (yy >= y0) & (yy < y0 + wf) & (xx >= x0) & (xx < x0 + wf)
    weights = fm[img, cidx] * box
    return {"img": img, "cls": cls, "frac": torch.stack(fracs), "weights": weights}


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
