"""Cross-sensor term on aligned feature cells: the function used in the FMB segmentation runs
(msseg/unimatch_plgjcl.py, xs_loss), shared here so that detection uses exactly the same loss."""
import torch
import torch.nn.functional as F
from torch import nn


def xs_heads(in_dim, dim, hidden, mode):
    """Projection head (and, for JEPA, the predictor) on 1x1 convolutions, as in the segmentation model."""
    head = nn.Sequential(nn.Conv2d(in_dim, hidden, 1, bias=False), nn.BatchNorm2d(hidden), nn.ReLU(True),
                         nn.Conv2d(hidden, dim, 1))
    pred = None
    if mode == 'jepa':
        pred = nn.Sequential(nn.Conv2d(dim, hidden, 1, bias=False), nn.BatchNorm2d(hidden), nn.ReLU(True),
                             nn.Conv2d(hidden, dim, 1))
    return head, pred


def xs_loss(sxs, txs, cls, ok, mode, tau, k_per_img, var_w, gen):
    """Cross-sensor loss on aligned feature cells (the same location seen by the two sensors).
    contrastive: student embedding of sensor A vs EMA-teacher embedding of sensor B at the same cell
                 (positive); other sampled cells are negatives, except cells known to have the same class
                 (ground truth on labelled images, confident pseudo-labels on unlabelled ones).
    jepa:        a predictor maps the student embedding of A to the teacher embedding of B (no
                 negatives); a variance hinge keeps the embeddings from collapsing.
    Both directions (A->B and B->A).  cls [B,h,w] (-1 unknown); ok [B,h,w] cells both sensors see."""
    B = ok.shape[0]
    idx_b, idx_c = [], []
    for b in range(B):
        cand = ok[b].reshape(-1).nonzero(as_tuple=True)[0]
        if cand.numel() == 0:
            continue
        perm = torch.randperm(cand.numel(), generator=gen, device=gen.device).to(cand.device)[:k_per_img]
        idx_b.append(torch.full_like(cand[perm], b))
        idx_c.append(cand[perm])
    if not idx_b:
        z = sxs['zv']
        return z.sum() * 0.0, {'xs_cells': 0}
    ib, ic = torch.cat(idx_b), torch.cat(idx_c)

    def pick(m):  # [B, d, h, w] -> [N, d]
        return m.flatten(2).permute(0, 2, 1)[ib, ic].float()

    lab = cls.reshape(B, -1)[ib, ic]
    info = {'xs_cells': int(ib.numel())}
    tv, ta = F.normalize(pick(txs['zv']), dim=1), F.normalize(pick(txs['za']), dim=1)
    if mode == 'contrastive':
        sv, sa = F.normalize(pick(sxs['zv']), dim=1), F.normalize(pick(sxs['za']), dim=1)
        n = lab.numel()
        same = (lab[:, None] == lab[None, :]) & (lab[:, None] >= 0)
        same.fill_diagonal_(False)
        tgt = torch.arange(n, device=lab.device)
        loss = 0.0
        for q, k in ((sv, ta), (sa, tv)):
            logits = (q @ k.t()) / tau
            logits = logits.masked_fill(same, float('-inf'))
            loss = loss + F.cross_entropy(logits, tgt)
        info['xs_excluded_frac'] = float(same.float().mean())
        return loss / 2.0, info
    pv, pa = F.normalize(pick(sxs['pv']), dim=1), F.normalize(pick(sxs['pa']), dim=1)
    loss = (2 - 2 * (pv * ta).sum(1)).mean() + (2 - 2 * (pa * tv).sum(1)).mean()
    zv, za = pick(sxs['zv']), pick(sxs['za'])
    var = F.relu(1.0 - torch.sqrt(zv.var(0) + 1e-4)).mean() + F.relu(1.0 - torch.sqrt(za.var(0) + 1e-4)).mean()
    info['xs_std'] = float(torch.sqrt(zv.var(0) + 1e-4).mean())
    return loss / 2.0 + var_w * var / 2.0, info
