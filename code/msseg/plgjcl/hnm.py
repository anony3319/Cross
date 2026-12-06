"""Hard negative mining in embedding space.

For a positive class p and a negative class eta, with class-conditional key
distributions N(mu_p, Sigma_p) and N(mu_eta, Sigma_eta) estimated from the queues:

1. Anchors. k_plus = the key of class p closest (Mahalanobis) to N(mu_eta, Sigma_eta);
   k_minus = the key of class eta closest to N(mu_p, Sigma_p).
2. Slab. With n = k_minus - k_plus, keep only points x with
   k_plus . n <= x . n <= k_minus . n  (the "confusing region" between the
   two hyperplanes through the anchors).
3. Sample r * |E_eta| points from N(mu_eta, Sigma_eta) restricted to the slab.
   Rejection sampling would also work; here the restriction is sampled
   exactly: the 1-D projection n.x is drawn from a truncated normal and the
   orthogonal part from the Gaussian conditional, which gives the same
   distribution without wasted draws (rejection in 128-D can need many tries).
4. Rank by Mahalanobis distance to N(mu_eta, Sigma_eta), keep the top |E_eta|.
5. Discard kept points whose Mahalanobis distance to N(mu_p, Sigma_p) is larger
   than k_minus's (they are not harder than the hardest real negative), and
   refill the m discarded slots with convex combinations
   beta * z_i + (1 - beta) * z_j, beta ~ U(0, 1), of the survivors.
6. mu*_eta, Sigma*_eta = mean and covariance of the |E_eta| resulting points.

Step 5 in high dimension: only a handful of the |E_eta| points beat the hardest
real negative (in 128-D tests, often none). Three modes:
  discard="strict"  the strict rule; a pair with fewer than `min_survivors`
                    survivors keeps its original statistics (mining is skipped)
  discard="auto"    the strict rule when at least `min_survivors` points
                    survive; otherwise the step-4 slab points are used without
                    the discard, so every pair gets a hard, non-degenerate
                    negative distribution from the confusing region (default)
  discard="off"     never discard (ablation)

Covariances estimated from a queue of a few hundred 128-D keys are near
singular, so Mahalanobis distances and sampling use a shrunk covariance
(1 - s) Sigma + s * tr(Sigma)/D * I. By default s is set per class by the
Oracle Approximating Shrinkage estimator (Chen, Wiesel, Eldar & Hero, IEEE TSP
2010; the formula scikit-learn's `oas` uses), which picks s from the number of
keys and their dimension; a float fixes s instead.
"""

from typing import Dict, List, Optional, Tuple

import torch

from .queues import ClassQueues


def oas_shrinkage(cov: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """OAS shrinkage intensity per class. cov [C, D, D] unbiased sample covariance,
    n [C] number of samples. Matches sklearn.covariance.oas (which uses the MLE covariance)."""
    d = cov.shape[-1]
    nf = n.to(cov.dtype).clamp(min=2)
    emp = cov * ((nf - 1) / nf)[:, None, None]  # unbiased -> maximum likelihood
    alpha = (emp ** 2).mean((-2, -1))
    mu = emp.diagonal(dim1=-2, dim2=-1).sum(-1) / d
    num = alpha + mu ** 2
    den = (nf + 1) * (alpha - mu ** 2 / d)
    s = torch.where(den > 0, num / den.clamp(min=1e-30), torch.ones_like(den))
    return s.clamp(max=1.0)


def _shrink(cov: torch.Tensor, shrink, n: Optional[torch.Tensor] = None, eps: float = 1e-5) -> torch.Tensor:
    d = cov.shape[-1]
    eye = torch.eye(d, device=cov.device, dtype=cov.dtype)
    tr = cov.diagonal(dim1=-2, dim2=-1).sum(-1) / d
    if isinstance(shrink, str):
        assert shrink == "oas" and n is not None, shrink
        s = oas_shrinkage(cov, n)[:, None, None]
    else:
        s = float(shrink)
    return (1.0 - s) * cov + s * tr[..., None, None] * eye + eps * eye


def _maha_sq(x: torch.Tensor, mu: torch.Tensor, chol: torch.Tensor) -> torch.Tensor:
    """Squared Mahalanobis distance. x [B, M, D], mu [B, D], chol [B, D, D] -> [B, M]."""
    diff = (x - mu[:, None, :]).transpose(-1, -2)  # [B, D, M]
    z = torch.linalg.solve_triangular(chol, diff, upper=False)
    return (z * z).sum(-2)


def _truncnorm(mean, std, lo, hi, m, generator=None):
    """Draw m samples per row from N(mean, std^2) truncated to [lo, hi]. Inputs [B]."""
    mean, std, lo, hi = (t.double() for t in (mean, std, lo, hi))
    a, b = (lo - mean) / std, (hi - mean) / std
    flip = a > 0  # sample far upper tails as mirrored lower tails for accuracy
    a2, b2 = torch.where(flip, -b, a), torch.where(flip, -a, b)
    pa, pb = torch.special.ndtr(a2), torch.special.ndtr(b2)
    u = torch.rand(mean.shape[0], m, generator=generator, device=mean.device, dtype=torch.float64)
    u = pa[:, None] + (pb - pa)[:, None] * u
    z = torch.special.ndtri(u.clamp(1e-300, 1 - 1e-16))
    z = torch.where(flip[:, None], -z, z)
    z = torch.maximum(torch.minimum(z, b[:, None]), a[:, None])
    return (mean[:, None] + std[:, None] * z).float()


@torch.no_grad()
def mine_hard_negative_stats(
    queues: ClassQueues,
    mu: torch.Tensor,
    cov: torch.Tensor,
    valid: torch.Tensor,
    pos_classes: List[int],
    r: int = 3,
    shrink="oas",
    min_survivors: int = 8,
    generator: Optional[torch.Generator] = None,
    return_samples: bool = False,
    discard="auto",
    chunk: int = 128,
):
    """Returns ({p: (mu* [C, D], cov* [C, D, D])}, info) with info = {"mined_frac": share of
    (p, eta) pairs whose statistics were replaced, "strict_frac": share where the strict
    discard rule was applied}.

    Rows of mu*/cov* for classes that are not valid negatives of p are copies
    of the original statistics (they are masked out in the loss anyway).
    With return_samples=True also returns the raw slab samples (for tests).
    All (p, eta) pairs are processed together, `chunk` pairs per batch.
    """
    feats = queues.feats.float()
    fmask = queues.entries_mask()
    counts = queues.count
    C, L, D = feats.shape
    dev = feats.device
    mu, cov = mu.float(), cov.float()

    if discard is True:
        discard = "strict"
    elif discard is False:
        discard = "off"
    assert discard in ("strict", "auto", "off"), discard
    vlist = valid.tolist()
    pos = [p for p in dict.fromkeys(pos_classes) if vlist[p] and any(vlist[c] for c in range(C) if c != p)]
    if not pos:
        info = {"mined_frac": 0.0, "strict_frac": 0.0}
        return ({}, info, {}) if return_samples else ({}, info)
    pi_l, ei_l, row_l = [], [], []
    for row, p in enumerate(pos):
        for c in range(C):
            if vlist[c] and c != p:
                pi_l.append(p)
                ei_l.append(c)
                row_l.append(row)
    pi = torch.tensor(pi_l, device=dev)
    ei = torch.tensor(ei_l, device=dev)
    rows = torch.tensor(row_l, device=dev)
    cov_s = _shrink(cov, shrink, counts)
    chol = torch.linalg.cholesky(cov_s)
    m = r * L
    MU = mu[None].repeat(len(pos), 1, 1)
    COV = cov[None].repeat(len(pos), 1, 1, 1)
    n_ok = torch.zeros((), dtype=torch.long, device=dev)
    n_applied = torch.zeros((), dtype=torch.long, device=dev)
    dbg = {k: [] for k in ("x", "lo", "hi", "nvec", "survive", "ok", "strict_ok", "k_plus", "k_minus")}
    for s in range(0, pi.numel(), chunk):
        p_, e_, rw = pi[s:s + chunk], ei[s:s + chunk], rows[s:s + chunk]
        n = p_.numel()
        ar = torch.arange(n, device=dev)

        # 1. anchors
        ep = feats[p_]  # [n, L, D] keys of the positive class
        d_p_to_neg = _maha_sq(ep, mu[e_], chol[e_]).masked_fill(~fmask[p_], float("inf"))
        k_plus = ep[ar, d_p_to_neg.argmin(1)]
        en = feats[e_]
        d_neg_to_p = _maha_sq(en, mu[p_], chol[p_]).masked_fill(~fmask[e_], float("inf"))
        jmin = d_neg_to_p.argmin(1)
        k_minus = en[ar, jmin]
        d_kminus = d_neg_to_p[ar, jmin]

        # 2-3. sample r*L points from N(mu_eta, Sigma_eta) restricted to the slab
        nvec = k_minus - k_plus
        lo, hi = (k_plus * nvec).sum(-1), (k_minus * nvec).sum(-1)
        e = torch.randn(n, m, D, generator=generator, device=dev)
        y = mu[e_][:, None, :] + e @ chol[e_].transpose(-1, -2)
        sn = (cov_s[e_] @ nvec[..., None]).squeeze(-1)
        var = (nvec * sn).sum(-1).clamp_min(1e-12)
        mean_proj = (nvec * mu[e_]).sum(-1)
        t = _truncnorm(mean_proj, var.sqrt(), lo, hi, m, generator)
        proj_y = (y * nvec[:, None, :]).sum(-1)
        x = y + sn[:, None, :] * ((t - proj_y) / var[:, None])[..., None]
        del e, y

        # 4. rank by distance to the negative's own distribution, keep top |E_eta|
        d_own = _maha_sq(x, mu[e_], chol[e_])
        top = d_own.argsort(dim=1)[:, :L]
        xs = torch.gather(x, 1, top[..., None].expand(-1, -1, D))
        keep_n = counts[e_]
        slot_ok = torch.arange(L, device=dev)[None, :] < keep_n[:, None]

        # 5. discard points easier than the hardest real negative, refill by convex combos
        d_to_p = _maha_sq(xs, mu[p_], chol[p_])
        strict = slot_ok & (d_to_p <= d_kminus[:, None])
        strict_ok = strict.sum(1) >= min_survivors
        if discard == "strict":
            survive, ok = strict, strict_ok
        elif discard == "auto":
            survive = torch.where(strict_ok[:, None], strict, slot_ok)
            ok = survive.sum(1) >= 2
        else:
            survive = slot_ok
            ok = survive.sum(1) >= 2
        applied = strict_ok & ok if discard != "off" else torch.zeros_like(ok)
        w = survive.float() + (~ok[:, None]).float()
        i1 = torch.multinomial(w, L, replacement=True, generator=generator)
        i2 = torch.multinomial(w, L, replacement=True, generator=generator)
        beta = torch.rand(n, L, 1, generator=generator, device=dev)
        fill = beta * torch.gather(xs, 1, i1[..., None].expand(-1, -1, D)) + \
            (1 - beta) * torch.gather(xs, 1, i2[..., None].expand(-1, -1, D))
        z = torch.where(survive[..., None], xs, fill)

        # 6. statistics over the |E_eta| points
        wm = slot_ok.float()[..., None]
        nz = keep_n.clamp(min=2).float()
        mu_star = (z * wm).sum(1) / nz[:, None]
        zc = (z - mu_star[:, None, :]) * wm
        cov_star = torch.einsum("cld,cle->cde", zc, zc) / (nz - 1)[:, None, None]
        MU[rw[ok], e_[ok]] = mu_star[ok]
        COV[rw[ok], e_[ok]] = cov_star[ok]
        n_ok += ok.sum()
        n_applied += applied.sum()
        if return_samples:
            for k, v in (("x", x), ("lo", lo), ("hi", hi), ("nvec", nvec), ("survive", survive), ("ok", ok),
                         ("strict_ok", strict_ok), ("k_plus", k_plus), ("k_minus", k_minus)):
                dbg[k].append(v)

    out: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {p: (MU[i], COV[i]) for i, p in enumerate(pos)}
    pairs = pi.numel()
    info = {"mined_frac": int(n_ok) / pairs, "strict_frac": int(n_applied) / pairs}
    if return_samples:
        cat = {k: torch.cat(v) for k, v in dbg.items()}
        debug = {}
        for i, p in enumerate(pos):
            sel = rows == i
            debug[p] = {"neg_idx": ei[sel], **{k: v[sel] for k, v in cat.items()}}
        return out, info, debug
    return out, info
