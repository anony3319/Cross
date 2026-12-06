"""Pseudo Label Guided Joint Contrastive Loss (PLGJCL).

For a query q_i of (pseudo-)class c_p, the positive keys follow
N(mu_+, Sigma_+) and the keys of every other class c_eta follow
N(mu_eta, Sigma_eta). Taking the expectation of InfoNCE over these
class-conditional densities and applying Jensen's inequality gives

    L_i = log[ exp(q.mu_+ / tau + lam/(2 tau^2) q^T Sigma_+ q)
               + Psi * sum_eta exp(q.mu_eta / tau + lam/(2 tau^2) q^T Sigma_eta q) ]
          - q.mu_+ / tau

lam is ramped linearly over training, as in JCL (Cai et al. 2020), because the
covariance estimates are more informative later in training. Psi re-weights
the per-class negative terms: each term stands in for a whole class of keys,
so Psi = |E_eta| (the queue length) recovers the usual MoCo/JCL weighting of
negatives versus the positive. All statistics are detached; gradients flow
through q only.
"""

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from .hnm import mine_hard_negative_stats
from .queues import ClassQueues


def plgjcl_loss(
    q: torch.Tensor,
    labels: torch.Tensor,
    mu: torch.Tensor,
    cov: torch.Tensor,
    valid: torch.Tensor,
    tau: float,
    lam: float,
    psi: float,
    neg_stats: Optional[Dict[int, Tuple[torch.Tensor, torch.Tensor]]] = None,
    inst_neg: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
):
    """Per-query PLGJCL.

    q       [N, D] L2-normalised student embeddings
    labels  [N]    (pseudo-)class of each query
    mu      [C, D], cov [C, D, D]  class statistics estimated from the key queues
    valid   [C] bool  classes with enough keys to have statistics
    neg_stats  optional {positive class p: (mu* [C, D], cov* [C, D, D])}
               hard-negative statistics to use for queries of class p; classes not in the dict use (mu, cov).

    inst_neg   optional (feats [M, D], allowed [C, M] bool): individual negative keys
               (low-confidence regions, v2); entries allowed for class p are added to the
               denominator of the queries of class p.

    Returns (loss [N], used [N] bool). A query is unused when its own class has
    no statistics yet or no other class does.
    """
    q = q.float()
    mu, cov = mu.float(), cov.float()
    n = q.shape[0]
    loss = q.new_zeros(n)
    used = torch.zeros(n, dtype=torch.bool, device=q.device)
    quad_scale = lam / (2.0 * tau * tau)
    log_psi = math.log(psi)

    for p in labels.unique().tolist():
        if not bool(valid[p]):
            continue
        neg_mask = valid.clone()
        neg_mask[p] = False
        if not bool(neg_mask.any()):
            continue
        idx = (labels == p).nonzero(as_tuple=True)[0]
        qp = q[idx]
        if neg_stats is not None and p in neg_stats:
            nmu, ncov = neg_stats[p]
            nmu, ncov = nmu.float(), ncov.float()
        else:
            nmu, ncov = mu, cov

        pos_lin = qp @ mu[p] / tau
        pos_quad = quad_scale * ((qp @ cov[p]) * qp).sum(-1)
        neg = qp @ nmu.t() / tau + quad_scale * torch.einsum("nd,cde,ne->nc", qp, ncov, qp) + log_psi
        neg = neg.masked_fill(~neg_mask[None, :], float("-inf"))
        logits = [(pos_lin + pos_quad)[:, None], neg]
        if inst_neg is not None:
            feats, allowed = inst_neg
            if bool(allowed[p].any()):
                logits.append(qp @ feats[allowed[p]].float().t() / tau)
        logits = torch.cat(logits, dim=1)
        loss[idx] = torch.logsumexp(logits, dim=1) - pos_lin
        used[idx] = True
    return loss, used


def silhouette_cos(z: torch.Tensor, labels: torch.Tensor):
    """Mean Silhouette coefficient with cosine distance over samples whose class has at least
    two members; None when fewer than two such classes are present."""
    cls, counts = labels.unique(return_counts=True)
    keep_cls = cls[counts >= 2]
    if keep_cls.numel() < 2:
        return None
    keep = torch.isin(labels, keep_cls)
    z, labels = z[keep], labels[keep]
    d = (1 - z @ z.t()).clamp(min=0)
    onehot = (labels[:, None] == keep_cls[None, :]).float()
    n_c = onehot.sum(0)
    mean_d = d @ onehot / n_c[None, :]
    own = onehot.argmax(1)
    a = (mean_d[torch.arange(len(labels)), own] * n_c[own]) / (n_c[own] - 1)
    other = mean_d.masked_fill(onehot.bool(), float("inf"))
    b = other.min(1).values
    return float(((b - a) / torch.maximum(a, b).clamp(min=1e-8)).mean())


def sigmoid_rampup(it: int, length: int) -> float:
    """exp(-5 (1 - t)^2) ramp of an auxiliary loss weight (Laine & Aila, ICLR 2017; used by
    Mean Teacher). Returns 1 after `length` iterations; length <= 0 disables the ramp."""
    if length <= 0 or it >= length:
        return 1.0
    t = max(0.0, it / float(length))
    return float(math.exp(-5.0 * (1.0 - t) ** 2))


class PLGJCLCriterion:
    """Wraps queue statistics, the lambda ramp and (optionally) hard negative mining."""

    def __init__(self, tau=0.2, lambda_max=2.0, psi="auto", min_queue=16, queue_len=256,
                 hnm_r=3, hnm_shrink="oas", hnm_min_survivors=8, hnm_discard="auto",
                 lambda_mode="ramp", sil_momentum=0.99):
        self.tau = tau
        self.lambda_max = lambda_max
        self.lambda_mode = lambda_mode
        self.sil_momentum = sil_momentum
        self.sil_ema = 0.0
        self.sil_last = float("nan")
        self.psi = float(queue_len) if psi in ("auto", None) else float(psi)
        self.min_queue = min_queue
        self.hnm_r = hnm_r
        # "oas" or a fixed float (config files may pass the float as a string)
        self.hnm_shrink = hnm_shrink if hnm_shrink == "oas" else float(hnm_shrink)
        self.hnm_min_survivors = hnm_min_survivors
        self.hnm_discard = hnm_discard

    def lam(self, it: int, total: int) -> float:
        if self.lambda_mode == "fixed":
            return self.lambda_max
        if self.lambda_mode == "silhouette":
            return self.lambda_max * min(1.0, max(0.0, self.sil_ema))
        # JCL: ratio = lambda * (epoch + 1) / epochs
        return self.lambda_max * min(1.0, (it + 1) / max(total, 1))

    @torch.no_grad()
    def update_silhouette(self, q: torch.Tensor, labels: torch.Tensor) -> None:
        """Cosine Silhouette of the batch's query embeddings, tracked as a running mean."""
        s = silhouette_cos(q.float(), labels)
        if s is not None:
            self.sil_last = s
            self.sil_ema = self.sil_momentum * self.sil_ema + (1 - self.sil_momentum) * s

    def __call__(self, q, labels, queues: ClassQueues, it: int, total: int,
                 use_hnm: bool, generator: Optional[torch.Generator] = None, inst_neg=None):
        with torch.autocast(device_type=q.device.type, enabled=False):
            mu, cov = queues.stats()
            valid = queues.valid(self.min_queue)
            neg_stats, hnm_info = None, {"mined_frac": 0.0, "strict_frac": 0.0}
            if use_hnm and q.shape[0] > 0:
                pos_classes = [p for p in labels.unique().tolist() if bool(valid[p])]
                if pos_classes:
                    neg_stats, hnm_info = mine_hard_negative_stats(
                        queues, mu, cov, valid, pos_classes, r=self.hnm_r,
                        shrink=self.hnm_shrink, min_survivors=self.hnm_min_survivors,
                        generator=generator, discard=self.hnm_discard)
            if self.lambda_mode == "silhouette":
                self.update_silhouette(q.detach(), labels)
            lam = self.lam(it, total)
            loss, used = plgjcl_loss(q, labels, mu, cov, valid, self.tau, lam, self.psi, neg_stats, inst_neg)
        nonfinite = 0
        if bool(used.any()):
            out = loss[used].mean()
            if not bool(torch.isfinite(out)):  # never let one bad batch poison the weights
                out, nonfinite = q.sum() * 0.0, 1
        else:
            out = q.sum() * 0.0  # keeps the graph (and DDP) consistent
        info = {"plg_used": float(used.float().mean()) if used.numel() else 0.0,
                "plg_valid_classes": int(valid.sum()),
                "hnm_mined_frac": hnm_info["mined_frac"],
                "hnm_strict_frac": hnm_info["strict_frac"],
                "plg_nonfinite": nonfinite, "lambda": lam}
        if self.lambda_mode == "silhouette":
            info["silhouette"] = self.sil_ema
        return out, info
