"""PLGJCL for detection, v2: the method's two components at the granularity a detector works at.

PLGJCL has two components (the same in the FMB segmentation runs):
  1. cross-sensor predictive learning (JEPA): the student embedding of one sensor predicts the EMA teacher's
     embedding of the other sensor at the same location;
  2. pseudo-label-guided class-level (class-Gaussian) contrast, with keys filtered by the teacher.
A segmentation head decodes one dense map, so in segmentation both act there.  A detector reads objects of
different sizes from different backbone stages and classifies each object from its RoI feature, so here:
  1. acts on every trainable backbone stage of each sensor (C3-C5, strides 8-32: the inputs of the FPN levels
     P3-P5; C2 = the first ResNet stage is frozen in both detectors, as in their official configs, so a loss
     there could not change it);
  2. acts on objects: the RoI feature of the detector's own box head.  Queries = student RoI features of the
     ground-truth boxes of the labelled images; keys = EMA-teacher RoI features of the same boxes, enqueued
     only when the teacher classifies the box as its label (the FMB "clean key" rule).  Variant "pseudo" also
     uses the confident teacher pseudo-boxes of the unlabelled images (score >= the detector's own pseudo-label
     threshold) as queries (student, strong view) and keys (teacher, weak view).
Everything here is training-only: at test time the detector is unchanged.
"""
import torch
import torch.nn.functional as F
from torch import nn

from .head import ProjectionHead
from .patches import cap_patches_balanced
from .xs import xs_heads, xs_loss

STRIDES = (8, 16, 32)  # C3, C4, C5


class MultiScaleXS(nn.Module):
    """One JEPA projection head + predictor per backbone stage (the FMB cross-sensor head, per stage)."""

    def __init__(self, chans, dim=128, hidden=512):
        super().__init__()
        self.heads, self.preds = nn.ModuleList(), nn.ModuleList()
        for c in chans:
            h, p = xs_heads(c, dim, hidden, 'jepa')
            self.heads.append(h)
            self.preds.append(p)


def ms_xs_loss(s_mod, t_mod, s_stages, t_stages, image_sizes, tau, cells, var_w, gen, stage_weights=(1.0, 1.0, 1.0)):
    """Weighted mean over the stages C3-C5 of the FMB cross-sensor JEPA loss (xs_loss).
    s_stages / t_stages: [(vis, aux)] per stage, [B, C, h, w], student / EMA teacher, aligned geometry.
    image_sizes: [(h, w)] of the real image area (cells over padding are not used).
    stage_weights: weight of C3, C4, C5; (0, 0, 1) = C5 only, as the res5 term of the FMB runs."""
    losses, wts, info = [], [], {}
    for l, ((sv, sa), (tv, ta)) in enumerate(zip(s_stages, t_stages)):
        if float(stage_weights[l]) <= 0:
            continue
        B, _, h, w = sv.shape
        st = STRIDES[l]
        ok = torch.zeros(B, h, w, dtype=torch.bool, device=sv.device)
        for b, (ih, iw) in enumerate(image_sizes):
            ok[b, :max(1, min(h, -(-int(ih) // st))), :max(1, min(w, -(-int(iw) // st)))] = True
        zv, za = s_mod.heads[l](sv.float()), s_mod.heads[l](sa.float())
        sxs = {'zv': zv, 'za': za, 'pv': s_mod.preds[l](zv), 'pa': s_mod.preds[l](za)}
        with torch.no_grad():
            txs = {'zv': t_mod.heads[l](tv.float()), 'za': t_mod.heads[l](ta.float())}
        cls = torch.full((B, h, w), -1, dtype=torch.long, device=sv.device)
        loss, inf = xs_loss(sxs, txs, cls, ok, 'jepa', tau, cells, var_w, gen)
        losses.append(loss * float(stage_weights[l]))
        wts.append(float(stage_weights[l]))
        info['xs_std_c%d' % (l + 3)] = float(inf.get('xs_std', 0.0))
    return sum(losses) / sum(wts), info


def object_proj(in_dim, hidden, dim):
    return ProjectionHead(in_dim, hidden, dim)


def clean_keys(teacher_logits, labels, num_classes):
    """FMB clean-key rule at object level: the teacher's foreground class of the box equals its label."""
    if labels.numel() == 0:
        return torch.zeros(0, dtype=torch.bool, device=labels.device)
    return teacher_logits[:, :num_classes].argmax(1) == labels


def object_class_term(crit, queues, q, q_labels, k, k_labels, k_clean, it, max_it, use_hnm, gen, max_q, cap_gen):
    """Enqueue the clean teacher keys, then the class-Gaussian PLGJCL loss of (at most max_q, class-balanced)
    student queries against the class queues.  q / k already L2-normalised."""
    info = {'obj_keys': float(k_clean.sum()) if k_clean.numel() else 0.0,
            'obj_clean_frac': float(k_clean.float().mean()) if k_clean.numel() else 0.0}
    if bool(k_clean.any()):
        queues.enqueue(k[k_clean].detach(), k_labels[k_clean])
    if q_labels.numel() == 0:
        return q.sum() * 0.0, dict(info, obj_queries=0.0)
    sel = cap_patches_balanced(q_labels, max_q, cap_gen)
    loss, cinfo = crit(q[sel], q_labels[sel], queues, it, max_it, use_hnm, gen)
    info.update({'obj_queries': float(sel.numel())}, **cinfo)
    return loss, info
