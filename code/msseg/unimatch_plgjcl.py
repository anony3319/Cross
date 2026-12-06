"""UniMatch (official code, github.com/LiheYoung/UniMatch, commit 0324f3d) + PLGJCL v3.

This file is the official unimatch.py with PLGJCL added. With `plg.enable: false` every line that
runs is the official one (same model, losses, data, loaders, optimizer, schedule, precision), so
the only difference between the two settings is PLGJCL. Additions are marked "# PLGJCL".

PLGJCL v3 (see plgjcl/): class-wise windows at 32/64/128 px and pixel-level queries on the decoder
features (256-d), embedded by a projection head; Pseudo Label Guided Joint Contrastive loss against
class Gaussians (mu, Sigma) of an EMA-teacher key queue, with hard negative mining, stochastic-
approximation thresholds, hard queries, 50 unreliable-region negatives per query (U2PL), lambda set by
the running Silhouette; Gaussian rectification of the pseudo-labels; Gaussian fusion at test time
(reported next to the plain classifier).
"""
import argparse
import logging
import os
import pprint
from copy import deepcopy

import torch
from torch import nn
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from torch.optim import SGD
from torch.utils.data import DataLoader
try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # tensorboard not installed -> text log only
    class SummaryWriter:
        def __init__(self, *a, **k): pass
        def add_scalar(self, *a, **k): pass
import yaml

from dataset.semi import SemiDataset
from dataset.ms import MSSemiDataset  # multi-sensor
import random
import numpy as np
import model.semseg.deeplabv3plus as dlv3
from model.semseg.deeplabv3plus import DeepLabV3Plus
from supervised import evaluate
from util.classes import CLASSES
from util.ohem import ProbOhemCrossEntropy2d
from util.utils import count_params, init_log, AverageMeter, intersectionAndUnion
from util.dist_helper import setup_distributed

# PLGJCL
from plgjcl import (ClassQueues, PLGJCLCriterion, SAThresholds, UnreliableQueue, cap_patches_balanced,
                    cat_regions, gaussian_class_scores, hard_cap, mask_regions, multiscale_regions,
                    pixel_queries, select_regions, sigmoid_rampup, window_regions)
from plgjcl.ema import ema_momentum, ema_update
from plgjcl.head import ProjectionHead


parser = argparse.ArgumentParser(description='UniMatch + PLGJCL')
parser.add_argument('--config', type=str, required=True)
parser.add_argument('--labeled-id-path', type=str, required=True)
parser.add_argument('--unlabeled-id-path', type=str, required=True)
parser.add_argument('--save-path', type=str, required=True)
parser.add_argument('--val-list', type=str, default=None)  # PLGJCL: held-out list instead of VOC val
parser.add_argument('--test-list', type=str, default=None)  # multi-sensor: test set, evaluated once at the end
parser.add_argument('--local_rank', default=0, type=int)
parser.add_argument('--port', default=None, type=int)


# ----------------------------------------------------------------------------------------- PLGJCL
def plg_weight_factor(plg, sil, it, total):
    """Adaptive PLGJCL weight factor (plg.weight_mode): const | silhouette | cosine."""
    import math
    mode = plg.get('weight_mode', 'const')
    lo = float(plg.get('weight_min', 0.0))
    if mode == 'const':
        return 1.0
    if mode == 'silhouette':
        ref = float(plg.get('weight_sil_ref', 0.6))
        return min(1.0, max(lo, (1.0 - float(sil)) / max(1e-6, 1.0 - ref)))
    if mode == 'cosine':
        t = min(1.0, it / float(max(1, total)) / max(1e-6, float(plg.get('weight_end', 1.0))))
        return lo + (1.0 - lo) * 0.5 * (1.0 + math.cos(math.pi * t))
    raise ValueError('unknown plg.weight_mode %s' % mode)


class ClassDifficulty:
    """PLGJCL-CD: running per-class difficulty from the EMA teacher on unlabelled images (no val data)."""

    def __init__(self, nclass, momentum=0.99, gamma=1.0, w_max=3.0, device='cpu'):
        self.n, self.m, self.gamma, self.w_max = nclass, momentum, gamma, w_max
        self.conf = torch.full((nclass,), float('nan'), device=device)

    @torch.no_grad()
    def update(self, conf, label, valid):
        c, v = label[valid].long(), conf[valid].float()
        if c.numel() == 0:
            return
        s = torch.zeros(self.n, device=v.device).index_add_(0, c, v)
        k = torch.zeros(self.n, device=v.device).index_add_(0, c, torch.ones_like(v))
        seen = k > 0
        cur, old = s[seen] / k[seen], self.conf[seen]
        self.conf[seen] = torch.where(torch.isnan(old), cur, self.m * old + (1 - self.m) * cur)

    def weights(self):
        w = torch.ones(self.n, device=self.conf.device)
        ok = ~torch.isnan(self.conf)
        ok[0] = False  # background is never boosted
        if int(ok.sum()) < 2:
            return w
        h = (1.0 - self.conf[ok]).clamp(min=1e-6)
        w[ok] = (h / h.mean()).pow(self.gamma).clamp(1.0, self.w_max)
        return w

    def state_dict(self):
        return {'conf': self.conf.detach().cpu()}

    def load_state_dict(self, d):
        self.conf = d['conf'].to(self.conf.device)


def context_ring(label_map, hard, radius):
    """PLGJCL-CD: label map with 0 on background pixels within `radius` px of a hard-class pixel, 255 elsewhere
    (None if there is no such pixel)."""
    if hard.numel() == 0:
        return None
    m = torch.isin(label_map, hard.to(label_map.device))
    if not bool(m.any()):
        return None
    near = F.max_pool2d(m[:, None].float(), 2 * radius + 1, 1, radius)[:, 0] > 0
    ring = near & (label_map == 0)
    if not bool(ring.any()):
        return None
    return torch.where(ring, torch.zeros_like(label_map), torch.full_like(label_map, 255))


def region_pool(feat, img_idx, weights):
    """feat [B, C, h, w]; regions = (img_idx [R], weights [R, h', w']) -> [R, C] weighted mean."""
    if img_idx.numel() == 0:
        return feat.new_zeros(0, feat.shape[1])
    B, C, h, w = feat.shape
    m = F.interpolate(weights[:, None].float(), size=(h, w), mode="area")[:, 0]
    R = m.shape[0]
    M = m.new_zeros(B, R, h * w)
    M[img_idx, torch.arange(R, device=m.device)] = m.reshape(R, -1)
    num = torch.bmm(M, feat.float().reshape(B, C, h * w).transpose(1, 2)).sum(0)
    return num / m.sum((1, 2)).clamp(min=1e-6)[:, None]


class PLGNet(nn.Module):
    """The official DeepLabV3Plus plus PLGJCL's projection head. model(x) and model(x, True) are
    exactly the official forwards; with regions/pixels/feat the same computation also returns the
    decoder feature (the input of the classifier) and the embeddings."""

    def __init__(self, cfg):
        super().__init__()
        self.seg = DeepLabV3Plus(cfg)
        self.proj = ProjectionHead(256, cfg['plg']['proj_hidden'], cfg['plg']['proj_dim'])
        self.fp_p = 0.5  # PLGJCL-combo: feature-perturbation dropout (0.5 = UniMatch)
        sens = cfg['plg'].get('sens', {})  # per-sensor predictions through the shared decoder (needs streams: two)
        self.sens_on = bool(sens.get('enable', False)) and cfg.get('streams') == 'two'
        self.agree_thr = float(sens.get('agree_thr', 0.7))  # PLGJCL-agree (pl_agree)
        xs = cfg['plg'].get('xs', {})  # cross-sensor PLGJCL (needs streams: two)
        self.xs_on = bool(xs.get('enable', False)) and cfg.get('streams') == 'two'
        self.xs_mode = xs.get('mode', 'contrastive')
        if self.xs_on:
            d, hid = int(xs.get('dim', 128)), int(xs.get('hidden', 512))
            self.xs_head = nn.Sequential(nn.Conv2d(2048, hid, 1, bias=False), nn.BatchNorm2d(hid), nn.ReLU(True),
                                         nn.Conv2d(hid, d, 1))
            if self.xs_mode == 'jepa':  # predictor: sensor A embedding -> sensor B embedding (BYOL / I-JEPA style)
                self.xs_pred = nn.Sequential(nn.Conv2d(d, hid, 1, bias=False), nn.BatchNorm2d(hid), nn.ReLU(True),
                                             nn.Conv2d(hid, d, 1))

    def _decode_feat(self, c1, c4):  # = DeepLabV3Plus._decode, also returning the fused feature
        s = self.seg
        c4 = s.head(c4)
        c4 = F.interpolate(c4, size=c1.shape[-2:], mode="bilinear", align_corners=True)
        c1 = s.reduce(c1)
        feature = s.fuse(torch.cat([c1, c4], dim=1))
        return s.classifier(feature), feature

    def _embed(self, feat, regions, pixels):
        x = region_pool(feat, regions[0], regions[1])
        if pixels is not None and pixels[0].numel():
            b, y, xx = pixels
            h, w = feat.shape[-2:]
            x = torch.cat([x, feat.permute(0, 2, 3, 1)[b, y.clamp(max=h - 1), xx.clamp(max=w - 1)].float()])
        return F.normalize(self.proj(x.float()), dim=1)

    def forward(self, x, need_fp=False, regions=None, pixels=None, feat=False, xs=False, sens=False, ens=False):
        with torch.autocast('cuda' if x.is_cuda else 'cpu', dtype=torch.bfloat16, enabled=dlv3.AMP['on']):
            if ens:  # pseudo-labels from the fused, visible-only and second-sensor-only predictions
                return dlv3.to_float(self._ensemble(x, agree=(ens == 'agree')))
            res = self._forward(x, need_fp, regions, pixels, feat, xs, sens)
        return dlv3.to_float(res)

    def _sensor_logits(self, size):
        """Visible-only and second-sensor-only predictions of the last forward (same decoder and classifier as
        the fused prediction; the fused features are the average of the two at initialisation)."""
        L = self.seg.backbone.last
        lv = self._decode_feat(L['c1v'], L['c4v'])[0]
        la = self._decode_feat(L['c1a'], L['c4a'])[0]
        up = lambda t: F.interpolate(t, size=size, mode='bilinear', align_corners=True)
        return {'lv': up(lv), 'la': up(la), 'valid': L['valid']}

    def _ensemble(self, x, agree=False):
        h, w = x.shape[-2:]
        feats = self.seg.backbone.base_forward(x)
        out = self._decode_feat(feats[0], feats[-1])[0]
        out = F.interpolate(out, size=(h, w), mode='bilinear', align_corners=True)
        o = self._sensor_logits((h, w))
        if agree:
            return agree_logprob(out, o['lv'], o['la'], o['valid'], self.agree_thr)[0]
        return ens_logprob(out, o['lv'], o['la'], o['valid'])

    def _xs_out(self, keys):
        L = self.seg.backbone.last
        o = {'zv': self.xs_head(L['c4v']), 'za': self.xs_head(L['c4a']), 'valid': L['valid']}
        if self.xs_mode == 'jepa':
            o['pv'], o['pa'] = self.xs_pred(o['zv']), self.xs_pred(o['za'])
        if keys:  # per-sensor decoder features (same space as the fused one): cross-sensor class keys
            o['fv'] = self._decode_feat(L['c1v'], L['c4v'])[1]
            o['fa'] = self._decode_feat(L['c1a'], L['c4a'])[1]
        return o

    def _forward(self, x, need_fp=False, regions=None, pixels=None, feat=False, xs=False, sens=False):
        if regions is None and not feat and not xs and not sens and not (need_fp and self.fp_p != 0.5):
            return self.seg(x, need_fp)  # official
        h, w = x.shape[-2:]
        feats = self.seg.backbone.base_forward(x)
        c1, c4 = feats[0], feats[-1]
        if need_fp:
            outs, feature = self._decode_feat(torch.cat((c1, nn.Dropout2d(self.fp_p)(c1))),
                                              torch.cat((c4, nn.Dropout2d(self.fp_p)(c4))))
            outs = F.interpolate(outs, size=(h, w), mode="bilinear", align_corners=True)
            out, out_fp = outs.chunk(2)
            feature = feature.chunk(2)[0]
            res = [out, out_fp]
            if regions is None and not feat and not xs and not sens:  # PLGJCL-combo: plain (out, out_fp)
                return out, out_fp
        else:
            out, feature = self._decode_feat(c1, c4)
            res = [F.interpolate(out, size=(h, w), mode="bilinear", align_corners=True)]
        if regions is not None:
            res.append(self._embed(feature, regions, pixels))
        res.append(feature)
        if xs:
            res.append(self._xs_out(xs == 'keys'))
        if sens:
            res.append(self._sensor_logits((h, w)))
        return tuple(res)

    @torch.no_grad()
    def embed_regions(self, feat, regions):
        return F.normalize(self.proj(region_pool(feat, regions[0], regions[1]).float()), dim=1)

    @torch.no_grad()
    def embed_pixels(self, feat, chunk=16384):
        x = feat.permute(0, 2, 3, 1).reshape(-1, feat.shape[1])
        return torch.cat([F.normalize(self.proj(x[s:s + chunk].float()), dim=1) for s in range(0, x.shape[0], chunk)])


def ens_logprob(out, lv, la, valid):
    """log of the averaged class probabilities of the fused, visible-only and second-sensor-only predictions;
    the second sensor counts only where it sees the pixel (valid)."""
    v = valid.float()
    p = (out.float().softmax(1) + lv.float().softmax(1) + v * la.float().softmax(1)) / (2.0 + v)
    return torch.log(p.clamp_min(1e-8))


def agree_logprob(out, lv, la, valid, thr):
    """PLGJCL-agree (cross-sensor consensus pseudo-labels): the fused prediction, except that a pixel whose fused
    class is also the class of the visible-only AND of the second-sensor-only prediction (the second sensor counts
    only where it sees the pixel) and whose fused confidence is >= thr becomes a confident (one-hot) pseudo-label.
    All other pixels keep the fused probabilities (and the usual confidence threshold).  Returns (log p, added)."""
    p = out.float().softmax(1)
    conf, c = p.max(1)
    seen = valid[:, 0] >= 0.5
    ok = (lv.argmax(1) == c) & ((la.argmax(1) == c) | ~seen) & (conf >= thr)
    oh = F.one_hot(c, p.shape[1]).permute(0, 3, 1, 2).to(p.dtype)
    return torch.log(torch.where(ok[:, None], oh, p).clamp_min(1e-8)), ok


def sensor_dropout(x, p, gen):
    """Blank (set to the normalised mean, i.e. 0) the visible OR the second-sensor channels of a random fraction
    p of the images; the validity channel is kept."""
    if p <= 0:
        return x
    b = x.shape[0]
    r = torch.rand(b, generator=gen, device=gen.device).to(x.device)
    which = torch.rand(b, generator=gen, device=gen.device).to(x.device) < 0.5
    x = x.clone()
    for i in range(b):
        if r[i] < p:
            if which[i]:
                x[i, 0:3] = 0
            else:
                x[i, 3:6] = 0
    return x


def cell_labels(lab, size, nclass, purity=0.7):
    """Majority class of every feature cell (-1 where no class covers >= purity of the cell)."""
    lab = lab.clone()
    lab[(lab < 0) | (lab >= nclass)] = nclass
    oh = F.one_hot(lab, nclass + 1).permute(0, 3, 1, 2).float()[:, :nclass]
    frac = F.interpolate(oh, size=size, mode='area')
    p, c = frac.max(1)
    c[p < purity] = -1
    return c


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


def proto_weight_map(net, feat, queues, plg, lam, sil):
    """Gaussian class posterior of every decoder-feature cell as multiplicative weights (mean 1 over
    classes with statistics, 1 for the others) -> ([B, C, h, w], exponent)."""
    rc = plg.get('rectify', {})
    mu, cov = queues.stats()
    valid = queues.valid(plg['min_queue'])
    z = net.embed_pixels(feat)
    post = gaussian_class_scores(z, mu, cov, valid, float(rc.get('tau', plg['tau'])),
                                 lam if rc.get('cov', True) else 0.0).softmax(1)
    wgt = torch.where(valid[None, :], post * valid.sum(), torch.ones_like(post))
    B, _, h, w = feat.shape
    alpha = float(rc.get('alpha', 1.0)) * (min(1.0, max(0.0, sil)) if rc.get('sil_gate', True) else 1.0)
    return wgt.view(B, h, w, -1).permute(0, 3, 1, 2), alpha


def apply_weights(prob, wgt, alpha):
    up = F.interpolate(wgt, size=prob.shape[-2:], mode="bilinear", align_corners=False)
    r = prob * up.clamp(min=1e-6).pow(alpha)
    return r / r.sum(1, keepdim=True)


def gaussian_propagate(prob, wgt, valid, conf, thr, win=7, p_min=0.8, topk=2):
    """PLGJCL region propagation. prob [B, C, H, W] network probabilities, wgt [B, C, h, w] Gaussian posterior
    weights (1/4 resolution), valid [C] classes with statistics, conf [B, H, W]. Returns (label, conf, added)."""
    B, C, H, W = prob.shape
    h, w = wgt.shape[-2:]
    win = int(win) | 1  # odd window keeps the size
    p4 = F.interpolate(prob.float(), size=(h, w), mode="area")
    pw = F.avg_pool2d(p4, win, 1, win // 2, count_include_pad=False)
    gw = F.avg_pool2d(wgt.float().masked_fill(~valid[None, :, None, None], 0.0), win, 1, win // 2,
                      count_include_pad=False)
    pk, kn = pw.max(1)
    kg = gw.argmax(1)
    ok4 = (kn == kg) & (pk >= float(p_min)) & valid[kn]
    up = lambda t: F.interpolate(t[:, None].float(), size=(H, W), mode="nearest")[:, 0]
    ok, k, pkf = up(ok4) > 0, up(kn).long(), up(pk)
    plausible = (prob.topk(int(topk), dim=1)[1] == k[:, None]).any(1)
    added = ok & plausible & (conf < float(thr))
    label = torch.where(added, k, prob.argmax(1))
    new_conf = torch.where(added, torch.clamp(pkf, min=float(thr) + 1e-6), conf)
    return label, new_conf, added


def soft_conf_weight(conf, ignore, thr, alpha=8.0):
    """PLGJCL-combo (D): threshold-free weight, 1 at or above thr, Gaussian decay below it in units of the
    image's own confidence spread; 0 on ignored pixels. [B, H, W] float."""
    valid = (ignore != 255).float()
    c = conf.float()
    n = valid.sum((1, 2)).clamp(min=1.0)
    mean = (c * valid).sum((1, 2)) / n
    std = ((((c - mean[:, None, None]) ** 2) * valid).sum((1, 2)) / n).sqrt().clamp(min=1e-3)
    z = (float(thr) - c).clamp(min=0.0) / std[:, None, None]
    return torch.exp(-z * z / float(alpha)) * valid


def gaussian_soft_weight(prob, wgt, valid, alpha, pool=3, w_min=0.0):
    """PLGJCL-soft: [B, H, W] loss weight in (0, 1] from the Gaussian class posterior (window-averaged)."""
    w = F.avg_pool2d(wgt, pool, 1, pool // 2, count_include_pad=False) if pool > 1 else wgt
    up = F.interpolate(w, size=prob.shape[-2:], mode="bilinear", align_corners=False)
    lab = prob.argmax(1, keepdim=True)
    vm = valid[None, :, None, None]
    top = up.masked_fill(~vm, -1.0).max(1)[0].clamp(min=1e-6)
    r = (up.gather(1, lab)[:, 0] / top).clamp(1e-6, 1.0).pow(float(alpha))
    r = torch.where(valid[lab[:, 0]], r, torch.ones_like(r))
    return r.clamp(min=float(w_min))


def gaussian_agrees(prob, wgt, valid):
    """[B, H, W] bool: the classifier's arg max equals the arg max of the Gaussian class posterior
    (over classes with statistics). Pseudo-labels are left unchanged; where the two disagree the
    pixel is treated as unconfident (no sharpening, so no confidence inflation)."""
    up = F.interpolate(wgt, size=prob.shape[-2:], mode="bilinear", align_corners=False)
    up = up.masked_fill(~valid[None, :, None, None], -1.0)
    return up.argmax(1) == prob.argmax(1)


@torch.no_grad()
def evaluate_fused(net, loader, cfg, queues, lam, betas):
    """VOC val ('original' mode) with the Gaussian fusion p * w^beta; returns {beta: (mIoU, iou)}."""
    net.eval()
    plg = cfg['plg']
    fc = plg.get('fuse', {})
    mu, cov = queues.stats()
    valid = queues.valid(plg['min_queue'])
    inter = {b: 0 for b in betas}
    union = {b: 0 for b in betas}
    for img, mask, _ in loader:
        img = img.cuda()
        logit, feat = net(img, feat=True)
        p = logit.softmax(1)
        z = net.embed_pixels(feat)
        post = gaussian_class_scores(z, mu, cov, valid, float(fc.get('tau', plg['tau'])),
                                     lam if fc.get('cov', True) else 0.0).softmax(1)
        wgt = torch.where(valid[None, :], post * valid.sum(), torch.ones_like(post))
        B, _, h, w = feat.shape
        wgt = wgt.view(B, h, w, -1).permute(0, 3, 1, 2)
        for b in betas:
            pred = apply_weights(p, wgt, b).argmax(1)
            i, u, _ = intersectionAndUnion(pred.cpu().numpy(), mask.numpy(), cfg['nclass'], 255)
            ri, ru = torch.from_numpy(i).cuda(), torch.from_numpy(u).cuda()
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(ri)
                torch.distributed.all_reduce(ru)
            inter[b] = inter[b] + ri.cpu().numpy()
            union[b] = union[b] + ru.cpu().numpy()
    out = {}
    for b in betas:
        iou = inter[b] / (union[b] + 1e-10) * 100.0
        out[b] = (float(iou.mean()), iou)
    return out


def write_result(args, cfg, model, val_miou, val_iou, eval_mode, rank, logger, epoch):
    """Final numbers of a run: the --val-list result (FMB: held-out split, used for decisions) and, if
    --test-list is given, ONE evaluation on the test set with the final model (never used for decisions)."""
    import json
    res = {'epoch': epoch, 'val_list': args.val_list, 'val_miou': float(val_miou),
           'val_iou': [float(x) for x in val_iou]}
    if args.test_list:
        testset = MSSemiDataset(cfg, 'val', id_path=args.test_list) if cfg.get('streams') else None
        sampler = torch.utils.data.distributed.DistributedSampler(testset)
        loader = DataLoader(testset, batch_size=1, pin_memory=True, num_workers=1, drop_last=False, sampler=sampler)
        t_miou, t_iou = evaluate(model, loader, eval_mode, cfg)
        res.update(test_list=args.test_list, test_miou=float(t_miou), test_iou=[float(x) for x in t_iou])
        if rank == 0:
            for (cls_idx, iou) in enumerate(t_iou):
                logger.info('***** TEST ***** >>>> Class [{:} {:}] IoU: {:.2f}'.format(
                    cls_idx, CLASSES[cfg['dataset']][cls_idx], iou))
            logger.info('***** TEST FINAL (epoch %d) ***** >>>> MeanIoU: %.2f' % (epoch, t_miou))
    if rank == 0:
        json.dump(res, open(os.path.join(args.save_path, 'result.json'), 'w'), indent=1)


def main():
    args = parser.parse_args()

    cfg = yaml.load(open(args.config, "r"), Loader=yaml.Loader)
    plg = cfg.get('plg', {'enable': False})  # PLGJCL
    use_plg = plg.get('enable', False)

    logger = init_log('global', logging.INFO)
    logger.propagate = 0

    rank, world_size = setup_distributed(port=args.port)

    if rank == 0:
        all_args = {**cfg, **vars(args), 'ngpus': world_size}
        logger.info('{}\n'.format(pprint.pformat(all_args)))

        writer = SummaryWriter(args.save_path)

        os.makedirs(args.save_path, exist_ok=True)

    cudnn.enabled = True
    cudnn.benchmark = True
    seed = int(cfg.get('seed', 0))  # multi-sensor: global seeds (seed also selects the labelled split)
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    dlv3.AMP['on'] = bool(cfg.get('amp', False))
    if dlv3.AMP['on']:  # bf16 needs support for (dilated) convolutions in this PyTorch build; else full precision
        try:
            dev = 'cuda' if torch.cuda.is_available() else 'cpu'
            with torch.autocast(dev, dtype=torch.bfloat16):
                F.conv2d(torch.randn(1, 8, 16, 16, device=dev), torch.randn(8, 8, 3, 3, device=dev),
                         padding=2, dilation=2).float().sum().item()
        except RuntimeError as e:
            dlv3.AMP['on'] = False
            print('bf16 autocast not supported here (%s): training in full precision' % str(e).split('\n')[0])

    model = PLGNet(cfg) if use_plg else DeepLabV3Plus(cfg)  # PLGJCL
    backbone = model.seg.backbone if use_plg else model.backbone
    optimizer = SGD([{'params': backbone.parameters(), 'lr': cfg['lr']},
                    {'params': [param for name, param in model.named_parameters() if 'backbone' not in name],
                    'lr': cfg['lr'] * cfg['lr_multi']}], lr=cfg['lr'], momentum=0.9, weight_decay=1e-4)

    if rank == 0:
        logger.info('Total params: {:.1f}M\n'.format(count_params(model)))

    local_rank = int(os.environ["LOCAL_RANK"])
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model.cuda()

    # PLGJCL: EMA teacher (keys, unreliable regions, rectification features), never trained directly
    teacher = None
    if use_plg:
        teacher = deepcopy(model)
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher.eval()

    model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False,
                                                      output_device=local_rank, find_unused_parameters=use_plg)
    net = model.module  # PLGJCL

    if cfg['criterion']['name'] == 'CELoss':
        criterion_l = nn.CrossEntropyLoss(**cfg['criterion']['kwargs']).cuda(local_rank)
    elif cfg['criterion']['name'] == 'OHEM':
        criterion_l = ProbOhemCrossEntropy2d(**cfg['criterion']['kwargs']).cuda(local_rank)
    else:
        raise NotImplementedError('%s criterion is not implemented' % cfg['criterion']['name'])

    criterion_u = nn.CrossEntropyLoss(reduction='none').cuda(local_rank)

    if cfg.get('streams'):  # multi-sensor data (dataset/ms.py); --val-list is the test or held-out list
        assert args.val_list, 'multi-sensor runs need --val-list'
        trainset_u = MSSemiDataset(cfg, 'train_u', cfg['crop_size'], args.unlabeled_id_path)
        trainset_l = MSSemiDataset(cfg, 'train_l', cfg['crop_size'], args.labeled_id_path, nsample=len(trainset_u.ids))
        valset = MSSemiDataset(cfg, 'val', id_path=args.val_list)
    else:
        trainset_u = SemiDataset(cfg['dataset'], cfg['data_root'], 'train_u',
                                 cfg['crop_size'], args.unlabeled_id_path)
        trainset_l = SemiDataset(cfg['dataset'], cfg['data_root'], 'train_l',
                                 cfg['crop_size'], args.labeled_id_path, nsample=len(trainset_u.ids))
        valset = SemiDataset(cfg['dataset'], cfg['data_root'], 'val')
    if args.val_list and not cfg.get('streams'):  # PLGJCL: held-out images (tuning without VOC val)
        with open(args.val_list) as f:
            valset.ids = [l for l in f.read().splitlines() if l.strip()]

    def seed_worker(worker_id):  # distinct numpy streams per data worker (UniMatch uses np.random in its transforms)
        np.random.seed((torch.initial_seed() + worker_id) % 2 ** 32)

    trainsampler_l = torch.utils.data.distributed.DistributedSampler(trainset_l)
    trainloader_l = DataLoader(trainset_l, batch_size=cfg['batch_size'],
                               pin_memory=True, num_workers=int(cfg.get('num_workers', 1)), drop_last=True, sampler=trainsampler_l, worker_init_fn=seed_worker)
    trainsampler_u = torch.utils.data.distributed.DistributedSampler(trainset_u)
    trainloader_u = DataLoader(trainset_u, batch_size=cfg['batch_size'],
                               pin_memory=True, num_workers=int(cfg.get('num_workers', 1)), drop_last=True, sampler=trainsampler_u, worker_init_fn=seed_worker)
    valsampler = torch.utils.data.distributed.DistributedSampler(valset)
    valloader = DataLoader(valset, batch_size=1, pin_memory=True, num_workers=int(cfg.get('num_workers', 1)),
                           drop_last=False, sampler=valsampler)

    total_iters = len(trainloader_u) * cfg['epochs']
    previous_best = 0.0
    epoch = -1

    # PLGJCL state -------------------------------------------------------------------------------
    nclass = cfg['nclass']
    if use_plg:
        dev = torch.device('cuda', local_rank) if torch.cuda.is_available() else torch.device('cpu')
        gen = torch.Generator(device=dev).manual_seed(cfg.get('seed', 0))
        gen_cpu = torch.Generator().manual_seed(cfg.get('seed', 0))
        queues = ClassQueues(nclass, plg['proj_dim'], plg['queue_len']).cuda()
        sa_cfg = plg.get('sa', {})
        sa = SAThresholds(nclass, sa_cfg.get('target_frac', 0.8), sa_cfg.get('a0', 0.1),
                          sa_cfg.get('power', 0.6), sa_cfg.get('init', 'random'), seed=cfg.get('seed', 0)).cuda()
        hnm_cfg = plg.get('hnm', {})
        crit = PLGJCLCriterion(tau=plg['tau'], lambda_max=plg['lambda_max'], psi=plg.get('psi', 1),
                               min_queue=plg['min_queue'], queue_len=plg['queue_len'],
                               hnm_r=hnm_cfg.get('r', 3), hnm_shrink=hnm_cfg.get('shrink', 'oas'),
                               hnm_min_survivors=hnm_cfg.get('min_survivors', 8),
                               hnm_discard=hnm_cfg.get('discard', 'auto'),
                               lambda_mode=plg.get('lambda_mode', 'silhouette'))
        unrel_cfg = plg.get('unreliable', {})
        uqueue = UnreliableQueue(unrel_cfg.get('queue_len', 1024), plg['proj_dim'], nclass).cuda()
        dense_cfg = plg.get('dense', {})
        rect_cfg = plg.get('rectify', {})
        cl_cfg = plg.get('clean', {})  # PLGJCL-clean: clean positives (PixCon idea)
        cl_on = bool(cl_cfg.get('enable', False))
        cl_min = float(cl_cfg.get('key_min_correct', 0.9))
        cl_uq = bool(cl_cfg.get('unlabeled_queries', False))
        cl_uk = bool(cl_cfg.get('unlabeled_keys', False))
        cl_protect = [int(c) for c in cl_cfg.get('protect', [])]  # classes never used as PLGJCL queries
        cl_ukc = float(cl_cfg.get('unlabeled_keys_conf', 0.99))  # PLGJCL-clean: strict unlabelled keys
        rect_mode = rect_cfg.get('mode', 'weight')
        assert rect_mode in ('weight', 'agree', 'soft', 'none'), rect_mode  # none: posterior only (for propagation)
        soft_pool, soft_min = int(rect_cfg.get('soft_pool', 3)), float(rect_cfg.get('soft_min', 0.0))  # PLGJCL-soft
        fp_cfg, dyn_cfg = plg.get('fp', {}), plg.get('dyn_thresh', {})  # PLGJCL-combo
        sc_cfg, mv_cfg = plg.get('softconf', {}), plg.get('mask_view', {})  # PLGJCL-combo (D), (E)
        pr_cfg = plg.get('propagate', {})  # PLGJCL region propagation
        pr_on = bool(pr_cfg.get('enable', False))
        pr_args = (int(pr_cfg.get('win', 7)), float(pr_cfg.get('p_min', 0.8)), int(pr_cfg.get('topk', 2)))
        sc_on, sc_alpha = bool(sc_cfg.get('enable', False)), float(sc_cfg.get('alpha', 8.0))
        mv_on = bool(mv_cfg.get('enable', False))
        mv_ratio, mv_block = float(mv_cfg.get('ratio', 0.7)), int(mv_cfg.get('block', 32))
        fp_sil = fp_cfg.get('mode', 'fixed') == 'silhouette'
        dyn = {'on': bool(dyn_cfg.get('enable', False)), 'thr': float(dyn_cfg.get('init', 0.85)),
               'm': float(dyn_cfg.get('momentum', 0.999))}
        ct_cfg = plg.get('class_thresh', {})  # class-adaptive thresholds (FlexMatch / FreeMatch idea)
        ct_on = bool(ct_cfg.get('enable', False))
        ct_m, ct_min = float(ct_cfg.get('momentum', 0.999)), float(ct_cfg.get('min', 0.8))
        ct_conf = torch.full((nclass,), float(cfg['conf_thresh']), device=dev)
        sens_cfg = plg.get('sens', {})  # per-sensor supervision, pseudo-label ensemble, sensor dropout
        sens_on = bool(sens_cfg.get('enable', False)) and cfg.get('streams') == 'two'
        sens_agree = sens_on and bool(sens_cfg.get('pl_agree', False))  # PLGJCL-agree (replaces the ensemble)
        sens_ens = sens_on and bool(sens_cfg.get('pl_ensemble', True)) and not sens_agree
        sens_drop = float(sens_cfg.get('dropout', 0.0)) if cfg.get('streams') == 'two' else 0.0
        xs_cfg = plg.get('xs', {})  # cross-sensor PLGJCL
        xs_any = bool(xs_cfg.get('enable', False)) and cfg.get('streams') == 'two'
        xs_keys = xs_any and bool(xs_cfg.get('keys', True))        # cross-sensor class keys
        xs_on = xs_any and bool(xs_cfg.get('pairs', True))         # aligned-cell positives (student heads)
        xs_call = ('keys' if xs_keys else True) if xs_any else False
        wins = [int(w) for w in plg.get('wins', [])]
        hard_frac = float(plg.get('hard_query_frac', 0.0))
        ramp = int(plg.get('rampup_iters', len(trainloader_u)))
        rect_start = int(rect_cfg.get('start', 2 * len(trainloader_u)))
        plg_end_iter = int(float(plg.get('weight_end', 1.0)) * total_iters)  # PLGJCL-lite
        win, stride = int(plg.get('patch_size', 128)), int(plg.get('stride', 64))
        skip = None if plg.get('include_background', True) else 0
        diff_cfg = plg.get('difficulty', {})  # PLGJCL-CD
        use_diff = bool(diff_cfg.get('enable', False))
        ctx_cfg = diff_cfg.get('context', {})
        cdiff = ClassDifficulty(nclass, float(diff_cfg.get('momentum', 0.99)), float(diff_cfg.get('gamma', 1.0)),
                                float(diff_cfg.get('w_max', 3.0)), dev)

        def ctx_regions(lab, max_n):  # PLGJCL-CD: background windows hugging the hard classes
            if not (use_diff and ctx_cfg.get('enable', True)):
                return None
            hard = (cdiff.weights() >= float(ctx_cfg.get('min_weight', 1.5))).nonzero(as_tuple=True)[0]
            ctx = context_ring(lab, hard, int(ctx_cfg.get('radius', 24)))
            if ctx is None:
                return None
            cw = int(ctx_cfg.get('win', 64))
            R = window_regions(ctx, nclass, cw, max(1, cw // 2), 4, plg['min_region_px'],
                               int(ctx_cfg.get('max_per_image', 4)), None, gen_cpu)
            if R['cls'].numel() == 0:
                return None
            return select_regions(R, cap_patches_balanced(R['cls'], max_n, gen_cpu))

        def regions_from(lab):
            if wins:
                return multiscale_regions(lab, nclass, wins, 4, plg['min_region_px'],
                                          plg['max_patches_per_class_per_image'], skip, gen_cpu)
            return window_regions(lab, nclass, win, stride, 4, plg['min_region_px'],
                                  plg['max_patches_per_class_per_image'], skip, gen_cpu)

        def pool4(x):
            return F.avg_pool2d(x.float(), 4, 4, ceil_mode=True)

        def cap(R, max_n, score4=None):
            if hard_frac <= 0 or score4 is None or R['cls'].numel() <= max_n:
                return select_regions(R, cap_patches_balanced(R['cls'], max_n, gen_cpu))
            pooled = region_pool(score4, R['img'], R['weights'])
            conf_r = pooled[:, 0] if pooled.shape[1] == 1 else pooled.gather(1, R['cls'][:, None])[:, 0]
            return select_regions(R, hard_cap(R['cls'], 1.0 - conf_r, max_n, hard_frac, gen_cpu))

        def pixels_from(lab, score4):
            if not dense_cfg.get('enable', False):
                return None
            return pixel_queries(lab, nclass, int(dense_cfg.get('n_per_class', 256)), 4,
                                 float(dense_cfg.get('pure', 0.9)), skip, score4, hard_frac, gen_cpu)

        def pix(P):
            return None if P is None else (P['img'], P['y'], P['x'])

        def dummy_regions(x):
            h, w = -(-x.shape[-2] // 4), -(-x.shape[-1] // 4)
            return {'img': torch.zeros(1, dtype=torch.long, device=x.device),
                    'cls': torch.zeros(1, dtype=torch.long, device=x.device),
                    'frac': torch.ones(1, device=x.device), 'weights': torch.ones(1, h, w, device=x.device)}

        def split_q(z, R, n_real, P):
            nR = R['cls'].numel()
            q, lab = (z[:nR], R['cls']) if n_real else (z[:0], R['cls'][:0])
            grp = torch.zeros(lab.numel(), dtype=torch.long, device=z.device)
            if P is not None and P['cls'].numel():
                q = torch.cat([q, z[nR:]])
                lab = torch.cat([lab, P['cls']])
                grp = torch.cat([grp, torch.ones(P['cls'].numel(), dtype=torch.long, device=z.device)])
            return q, lab, grp

    if os.path.exists(os.path.join(args.save_path, 'latest.pth')):
        try:  # own checkpoint (it holds numpy scalars): full unpickling
            checkpoint = torch.load(os.path.join(args.save_path, 'latest.pth'), map_location='cpu', weights_only=False)
        except TypeError:  # torch without weights_only
            checkpoint = torch.load(os.path.join(args.save_path, 'latest.pth'), map_location='cpu')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        epoch = checkpoint['epoch']
        previous_best = checkpoint['previous_best']
        if use_plg and 'teacher' in checkpoint:  # PLGJCL
            teacher.load_state_dict(checkpoint['teacher'])
            queues.load_state_dict(checkpoint['queues'])
            sa.load_state_dict(checkpoint['sa'])
            uqueue.load_state_dict(checkpoint['uqueue'])
            crit.sil_ema = checkpoint['sil_ema']
            if 'dyn_thr' in checkpoint:  # PLGJCL-combo
                dyn['thr'] = float(checkpoint['dyn_thr'])
            if 'ct_conf' in checkpoint:  # class-adaptive thresholds
                ct_conf.copy_(checkpoint['ct_conf'].to(ct_conf.device))
            if 'cdiff' in checkpoint:  # PLGJCL-CD
                cdiff.load_state_dict(checkpoint['cdiff'])

        if rank == 0:
            logger.info('************ Load from checkpoint at epoch %i\n' % epoch)

    for epoch in range(epoch + 1, cfg['epochs']):
        if rank == 0:
            logger.info('===========> Epoch: {:}, LR: {:.5f}, Previous best: {:.2f}'.format(
                epoch, optimizer.param_groups[0]['lr'], previous_best))

        if use_plg and use_diff and rank == 0:  # PLGJCL-CD
            cwl = cdiff.weights().tolist()
            logger.info('PLGJCL-CD class weights: ' + (', '.join('%s %.2f' % (CLASSES[cfg['dataset']][c], cwl[c])
                        for c in range(nclass) if cwl[c] > 1.0) or 'none above 1 yet'))
        total_loss = AverageMeter()
        total_loss_x = AverageMeter()
        total_loss_s = AverageMeter()
        total_loss_w_fp = AverageMeter()
        total_mask_ratio = AverageMeter()
        plg_meter = {}  # PLGJCL

        trainloader_l.sampler.set_epoch(epoch)
        trainloader_u.sampler.set_epoch(epoch)

        loader = zip(trainloader_l, trainloader_u, trainloader_u)

        for i, ((img_x, mask_x),
                (img_u_w, img_u_s1, img_u_s2, ignore_mask, cutmix_box1, cutmix_box2),
                (img_u_w_mix, img_u_s1_mix, img_u_s2_mix, ignore_mask_mix, _, _)) in enumerate(loader):

            img_x, mask_x = img_x.cuda(), mask_x.cuda()
            img_u_w = img_u_w.cuda()
            img_u_s1, img_u_s2, ignore_mask = img_u_s1.cuda(), img_u_s2.cuda(), ignore_mask.cuda()
            cutmix_box1, cutmix_box2 = cutmix_box1.cuda(), cutmix_box2.cuda()
            img_u_w_mix = img_u_w_mix.cuda()
            img_u_s1_mix, img_u_s2_mix = img_u_s1_mix.cuda(), img_u_s2_mix.cuda()
            ignore_mask_mix = ignore_mask_mix.cuda()

            iters = epoch * len(trainloader_u) + i
            conf_thr = dyn['thr'] if (use_plg and dyn['on']) else cfg['conf_thresh']  # PLGJCL-combo (C)
            if use_plg and fp_sil:  # PLGJCL-combo (B): perturbation strength follows the Silhouette
                net.fp_p = min(0.9, max(0.05, float(fp_cfg.get('p_max', 0.6)) * (crit.sil_ema + 1.0) / 2.0))
            num_lb, num_ulb = img_x.shape[0], img_u_w.shape[0]
            logs = {}
            plg_now = use_plg and iters < plg_end_iter  # PLGJCL-lite: plain UniMatch after weight_end

            # PLGJCL: teacher forward (keys, hardness of labelled regions, rectification)
            do_rect = False
            if plg_now:
                do_rect = rect_cfg.get('enable', False) and iters >= rect_start and \
                    int(queues.valid(plg['min_queue']).sum()) >= int(rect_cfg.get('min_valid_classes', 2))
                with torch.no_grad():
                    tin = [img_x, img_u_w] + ([img_u_w_mix] if do_rect else [])
                    if xs_any:
                        tlogit, tfeat, txs = teacher(torch.cat(tin), feat=True, xs=xs_call)
                    else:
                        tlogit, tfeat = teacher(torch.cat(tin), feat=True)
                    tprob_x4 = pool4(tlogit[:num_lb].softmax(1)) if hard_frac > 0 else None
                    if do_rect:
                        lam_now = crit.lam(iters, total_iters)
                        wgt, alpha = proto_weight_map(teacher, tfeat[num_lb:], queues, plg, lam_now, crit.sil_ema)
                        wgt_w, wgt_mix = wgt[:num_ulb], wgt[num_ulb:]
                        logs['rect_alpha'] = alpha
                        valid_q = queues.valid(plg['min_queue'])

            with torch.no_grad():
                model.eval()

                if plg_now and sens_agree:  # PLGJCL-agree: consensus pseudo-labels on the CutMix source image too
                    pred_u_w_mix = model(img_u_w_mix, ens='agree').detach()
                elif plg_now and sens_ens:  # PLGJCL-sens: ensemble pseudo-labels on the CutMix source image too
                    pred_u_w_mix = model(img_u_w_mix, ens=True).detach()
                else:
                    pred_u_w_mix = model(img_u_w_mix).detach()
                prob_u_w_mix = pred_u_w_mix.softmax(dim=1)
                if do_rect and rect_mode == 'weight':  # PLGJCL
                    prob_u_w_mix = apply_weights(prob_u_w_mix, wgt_mix, alpha)
                conf_u_w_mix = prob_u_w_mix.max(dim=1)[0]
                mask_u_w_mix = prob_u_w_mix.argmax(dim=1)
                if do_rect and rect_mode == 'agree':  # PLGJCL
                    conf_u_w_mix = conf_u_w_mix * gaussian_agrees(prob_u_w_mix, wgt_mix, valid_q)
                sw_mix = gaussian_soft_weight(prob_u_w_mix, wgt_mix, valid_q, alpha, soft_pool, soft_min) \
                    if do_rect and rect_mode == 'soft' else None  # PLGJCL-soft
                if do_rect and pr_on:  # PLGJCL region propagation on the CutMix source image
                    mask_u_w_mix, conf_u_w_mix, add_mix = gaussian_propagate(
                        prob_u_w_mix, wgt_mix, valid_q, conf_u_w_mix, conf_thr, *pr_args)
                    if sw_mix is not None:
                        sw_mix = torch.where(add_mix, torch.ones_like(sw_mix), sw_mix)

            img_u_s1[cutmix_box1.unsqueeze(1).expand(img_u_s1.shape) == 1] = \
                img_u_s1_mix[cutmix_box1.unsqueeze(1).expand(img_u_s1.shape) == 1]
            img_u_s2[cutmix_box2.unsqueeze(1).expand(img_u_s2.shape) == 1] = \
                img_u_s2_mix[cutmix_box2.unsqueeze(1).expand(img_u_s2.shape) == 1]

            model.train()
            if plg_now and sens_drop > 0:  # PLGJCL-sens: sensor dropout on the strong views only
                img_u_s1 = sensor_dropout(img_u_s1, sens_drop, gen)
                img_u_s2 = sensor_dropout(img_u_s2, sens_drop, gen)

            if plg_now:  # PLGJCL: labelled windows and pixel queries in the same forward
                R_lab = regions_from(mask_x)
                Rl = cap(R_lab, plg['max_patches'] // 2, tprob_x4)
                Pl = pixels_from(mask_x, tprob_x4)
                nl_main = Rl['cls'].numel()
                Cl = ctx_regions(mask_x, int(ctx_cfg.get('max_queries', 32)))  # PLGJCL-CD
                if Cl is not None:
                    Rl = cat_regions(Rl, Cl, 0)
                nl_real = Rl['cls'].numel()
                if nl_real == 0:
                    Rl = dummy_regions(img_x)
                sout = model(torch.cat((img_x, img_u_w)), True, regions=(Rl['img'], Rl['weights']), pixels=pix(Pl),
                             xs=xs_on, sens=sens_on)
                preds, preds_fp, z_l = sout[:3]
                sxs = sout[4] if xs_on else None
                sso = sout[-1] if sens_on else None
            else:
                preds, preds_fp = model(torch.cat((img_x, img_u_w)), True)
            pred_x, pred_u_w = preds.split([num_lb, num_ulb])
            pred_u_w_fp = preds_fp[num_lb:]

            pred_u_w = pred_u_w.detach()
            prob_u_w = pred_u_w.softmax(dim=1)
            if plg_now and sens_ens:  # PLGJCL-sens: fused + visible-only + second-sensor-only pseudo-labels
                with torch.no_grad():
                    pl_single = prob_u_w.argmax(1)
                    prob_u_w = ens_logprob(pred_u_w, sso['lv'][num_lb:].detach(), sso['la'][num_lb:].detach(),
                                           sso['valid'][num_lb:]).exp()
                    logs['ens_changed'] = float(((prob_u_w.argmax(1) != pl_single) & (ignore_mask != 255)).float().mean())
            if plg_now and sens_agree:  # PLGJCL-agree: cross-sensor consensus pseudo-labels on the weak view
                with torch.no_grad():
                    lp_ag, ok_ag = agree_logprob(pred_u_w, sso['lv'][num_lb:].detach(), sso['la'][num_lb:].detach(),
                                                 sso['valid'][num_lb:], float(sens_cfg.get('agree_thr', 0.7)))
                    vm = ignore_mask != 255
                    logs['agree_added'] = float((ok_ag & (prob_u_w.max(1)[0] < cfg['conf_thresh']) & vm).float().mean())
                    prob_u_w = lp_ag.exp()
            if do_rect and rect_mode == 'weight':  # PLGJCL
                pl0 = prob_u_w.argmax(dim=1)
                prob_u_w = apply_weights(prob_u_w, wgt_w, alpha)
                logs['rect_changed'] = float(((prob_u_w.argmax(1) != pl0) & (ignore_mask != 255)).float().mean())
            conf_u_w = prob_u_w.max(dim=1)[0]
            mask_u_w = prob_u_w.argmax(dim=1)
            if do_rect and rect_mode == 'agree':  # PLGJCL
                agree_w = gaussian_agrees(prob_u_w, wgt_w, valid_q)
                logs['rect_disagree'] = float(((~agree_w) & (ignore_mask != 255)).float().mean())
                conf_u_w = conf_u_w * agree_w
            sw_w = None
            if do_rect and rect_mode == 'soft':  # PLGJCL-soft: soft reliability weights, labels unchanged
                sw_w = gaussian_soft_weight(prob_u_w, wgt_w, valid_q, alpha, soft_pool, soft_min)
                logs['soft_w_mean'] = float(sw_w[ignore_mask != 255].mean()) if bool((ignore_mask != 255).any()) else 1.0

            if do_rect and pr_on:  # PLGJCL region propagation on the weak view
                mask_u_w, conf_u_w, add_w = gaussian_propagate(prob_u_w, wgt_w, valid_q, conf_u_w, conf_thr, *pr_args)
                add_w = add_w & (ignore_mask != 255)
                if sw_w is not None:
                    sw_w = torch.where(add_w, torch.ones_like(sw_w), sw_w)
                logs['prop_frac'] = float(add_w.float().mean())
            mask_u_w_cutmixed1, conf_u_w_cutmixed1, ignore_mask_cutmixed1 = \
                mask_u_w.clone(), conf_u_w.clone(), ignore_mask.clone()
            mask_u_w_cutmixed2, conf_u_w_cutmixed2, ignore_mask_cutmixed2 = \
                mask_u_w.clone(), conf_u_w.clone(), ignore_mask.clone()

            mask_u_w_cutmixed1[cutmix_box1 == 1] = mask_u_w_mix[cutmix_box1 == 1]
            conf_u_w_cutmixed1[cutmix_box1 == 1] = conf_u_w_mix[cutmix_box1 == 1]
            ignore_mask_cutmixed1[cutmix_box1 == 1] = ignore_mask_mix[cutmix_box1 == 1]

            mask_u_w_cutmixed2[cutmix_box2 == 1] = mask_u_w_mix[cutmix_box2 == 1]
            conf_u_w_cutmixed2[cutmix_box2 == 1] = conf_u_w_mix[cutmix_box2 == 1]
            ignore_mask_cutmixed2[cutmix_box2 == 1] = ignore_mask_mix[cutmix_box2 == 1]
            sw1 = sw2 = None
            if sw_w is not None and sw_mix is not None:  # PLGJCL-soft: weights follow the CutMix boxes
                sw1, sw2 = sw_w.clone(), sw_w.clone()
                sw1[cutmix_box1 == 1] = sw_mix[cutmix_box1 == 1]
                sw2[cutmix_box2 == 1] = sw_mix[cutmix_box2 == 1]
            if use_plg and mv_on:  # PLGJCL-combo (E): masked-context view replaces the 2nd strong view
                with torch.no_grad():
                    Bm, _, Hm, Wm = img_u_w.shape
                    gh, gw = -(-Hm // mv_block), -(-Wm // mv_block)
                    blk = (torch.rand(Bm, 1, gh, gw, device=img_u_w.device) < mv_ratio).float()
                    blk = F.interpolate(blk, size=(gh * mv_block, gw * mv_block), mode='nearest')[:, 0, :Hm, :Wm] > 0
                    cover = blk & (conf_u_w >= conf_thr) & (ignore_mask != 255)
                    img_u_s2 = img_u_w.clone()
                    img_u_s2[cover.unsqueeze(1).expand_as(img_u_s2)] = 0
                mask_u_w_cutmixed2, conf_u_w_cutmixed2, ignore_mask_cutmixed2 = \
                    mask_u_w.clone(), conf_u_w.clone(), ignore_mask.clone()
                sw2 = sw_w.clone() if sw_w is not None else None
                logs['mask_cover'] = float(cover.float().mean())

            if plg_now and cl_on and not cl_uq:  # PLGJCL-clean: no pseudo-labelled queries; a dummy region keeps
                # the projection head in every forward, so DDP sees the same graph each iteration
                Ru, Pu, nu_real, nu_main = dummy_regions(img_u_s1), None, 0, 0
                # xs: the cross-sensor heads join every forward (unused outputs), so DDP sees the same graph
                sres = model(torch.cat((img_u_s1, img_u_s2)), regions=(Ru['img'], Ru['weights']), pixels=None, xs=xs_on)
                preds_s, z_u = sres[0], sres[1]
                pred_u_s1, pred_u_s2 = preds_s.chunk(2)
            elif plg_now:  # PLGJCL: windows and pixel queries on the strong views' confident pseudo-labels
                maps = []
                for mk, cf, ig in ((mask_u_w_cutmixed1, conf_u_w_cutmixed1, ignore_mask_cutmixed1),
                                   (mask_u_w_cutmixed2, conf_u_w_cutmixed2, ignore_mask_cutmixed2)):
                    mm = mk.clone()
                    mm[(cf < plg['pseudo_conf']) | (ig == 255)] = 255
                    maps.append(mm)
                Ru = cat_regions(regions_from(maps[0]), regions_from(maps[1]), num_ulb)
                if sa_cfg.get('enable', True):
                    sa.update(torch.cat([Rl['frac'][:nl_main], Ru['frac']]), torch.cat([Rl['cls'][:nl_main], Ru['cls']]))
                    Ru = select_regions(Ru, sa.qualify(Ru['frac'], Ru['cls']))
                conf_s4 = pool4(torch.cat([conf_u_w_cutmixed1, conf_u_w_cutmixed2])[:, None]) if hard_frac > 0 else None
                Ru = cap(Ru, plg['max_patches'], conf_s4)
                Pu = pixels_from(torch.cat(maps), conf_s4)
                nu_main = Ru['cls'].numel()
                Cu = ctx_regions(torch.cat(maps), 2 * int(ctx_cfg.get('max_queries', 32)))  # PLGJCL-CD
                if Cu is not None:
                    Ru = cat_regions(Ru, Cu, 0)
                nu_real = Ru['cls'].numel()
                if nu_real == 0:
                    Ru = dummy_regions(img_u_s1)
                sres = model(torch.cat((img_u_s1, img_u_s2)), regions=(Ru['img'], Ru['weights']), pixels=pix(Pu),
                             xs=xs_on)
                preds_s, z_u = sres[0], sres[1]
                pred_u_s1, pred_u_s2 = preds_s.chunk(2)
            else:
                pred_u_s1, pred_u_s2 = model(torch.cat((img_u_s1, img_u_s2))).chunk(2)

            if bool((mask_x != 255).any()):
                loss_x = criterion_l(pred_x, mask_x)
            else:  # every labelled pixel of the batch is ignored (rare crop): no supervised term, not NaN
                loss_x = pred_x.sum() * 0.0

            loss_u_s1 = criterion_u(pred_u_s1, mask_u_w_cutmixed1)
            thr1 = thr2 = thrw = conf_thr
            if use_plg and ct_on:  # class-adaptive thresholds: less confident classes get a lower bar
                with torch.no_grad():
                    pv, pc = pred_u_w.softmax(1).max(1)
                    okm = ignore_mask != 255
                    s_c = torch.zeros(nclass, device=pv.device).index_add_(0, pc[okm], pv[okm].float())
                    k_c = torch.zeros(nclass, device=pv.device).index_add_(0, pc[okm], torch.ones_like(pv[okm], dtype=torch.float))
                    seen = k_c > 0
                    ct_conf[seen] = ct_m * ct_conf[seen] + (1 - ct_m) * (s_c[seen] / k_c[seen])
                    tv = (conf_thr * ct_conf / ct_conf.max()).clamp(min=ct_min, max=conf_thr)
                    thr1, thr2, thrw = tv[mask_u_w_cutmixed1], tv[mask_u_w_cutmixed2], tv[mask_u_w]
                logs['ct_min'] = float(tv.min())
                if nclass > 18:
                    logs['ct_chair'], logs['ct_sofa'] = float(tv[9]), float(tv[18])
            if use_plg and dyn['on']:  # PLGJCL-combo (C): CorrMatch-style dynamic threshold
                with torch.no_grad():
                    pv, pc = pred_u_w.softmax(1).max(1)
                    okm = ignore_mask != 255
                    cls_max = [pv[(pc == c) & okm].max() for c in pc[okm].unique()]
                    if cls_max:
                        dyn['thr'] = dyn['m'] * dyn['thr'] + (1 - dyn['m']) * float(torch.stack(cls_max).mean())
                logs['dyn_thr'] = dyn['thr']
            if use_plg and sc_on:  # PLGJCL-combo (D): threshold-free soft confidence weights
                loss_u_s1 = loss_u_s1 * soft_conf_weight(conf_u_w_cutmixed1, ignore_mask_cutmixed1, conf_thr, sc_alpha)
            else:
                loss_u_s1 = loss_u_s1 * ((conf_u_w_cutmixed1 >= thr1) & (ignore_mask_cutmixed1 != 255))
            if sw1 is not None:
                loss_u_s1 = loss_u_s1 * sw1  # PLGJCL-soft
            loss_u_s1 = loss_u_s1.sum() / (ignore_mask_cutmixed1 != 255).sum().item()

            loss_u_s2 = criterion_u(pred_u_s2, mask_u_w_cutmixed2)
            if use_plg and sc_on:  # PLGJCL-combo (D): threshold-free soft confidence weights
                loss_u_s2 = loss_u_s2 * soft_conf_weight(conf_u_w_cutmixed2, ignore_mask_cutmixed2, conf_thr, sc_alpha)
            else:
                loss_u_s2 = loss_u_s2 * ((conf_u_w_cutmixed2 >= thr2) & (ignore_mask_cutmixed2 != 255))
            if sw2 is not None:
                loss_u_s2 = loss_u_s2 * sw2  # PLGJCL-soft
            loss_u_s2 = loss_u_s2.sum() / (ignore_mask_cutmixed2 != 255).sum().item()

            loss_u_w_fp = criterion_u(pred_u_w_fp, mask_u_w)
            if use_plg and sc_on:  # PLGJCL-combo (D): threshold-free soft confidence weights
                loss_u_w_fp = loss_u_w_fp * soft_conf_weight(conf_u_w, ignore_mask, conf_thr, sc_alpha)
            else:
                loss_u_w_fp = loss_u_w_fp * ((conf_u_w >= thrw) & (ignore_mask != 255))
            if sw_w is not None:
                loss_u_w_fp = loss_u_w_fp * sw_w  # PLGJCL-soft
            loss_u_w_fp = loss_u_w_fp.sum() / (ignore_mask != 255).sum().item()

            loss = (loss_x + loss_u_s1 * 0.25 + loss_u_s2 * 0.25 + loss_u_w_fp * 0.5) / 2.0
            if plg_now and sens_on and float(sens_cfg.get('sup_weight', 0.5)) > 0 and bool((mask_x != 255).any()):
                # PLGJCL-sens: each sensor alone must also segment the labelled images (aux: only where it sees)
                m_a = mask_x.clone()
                m_a[sso['valid'][:num_lb, 0] < 0.5] = 255
                l_v = criterion_l(sso['lv'][:num_lb], mask_x)
                l_a = criterion_l(sso['la'][:num_lb], m_a) if bool((m_a != 255).any()) else l_v * 0.0
                loss = loss + float(sens_cfg.get('sup_weight', 0.5)) * (l_v + l_a) / 4.0
                logs.update(loss_sens_v=float(l_v.detach()), loss_sens_a=float(l_a.detach()))

            if plg_now:  # PLGJCL: keys from the EMA teacher, unreliable negatives, contrastive loss
                with torch.no_grad():
                    Rk = select_regions(R_lab, cap_patches_balanced(R_lab['cls'], plg['max_patches'], gen_cpu))
                    if cl_on:  # PLGJCL-clean: labelled keys only where the teacher already predicts the label
                        corr4 = pool4(((tlogit[:num_lb].argmax(1) == mask_x) & (mask_x != 255)).float()[:, None])
                        okk = region_pool(corr4, Rk['img'], Rk['weights'])[:, 0] >= cl_min
                        logs['clean_key_frac'] = float(okk.float().mean()) if okk.numel() else 1.0
                        Rk = select_regions(Rk, okk)
                    keys, klab = [teacher.embed_regions(tfeat[:num_lb], (Rk['img'], Rk['weights']))], [Rk['cls']]
                    if xs_keys and Rk['cls'].numel():  # cross-sensor class keys: the same clean regions seen by
                        # each sensor alone; second-sensor keys only where that sensor sees the region
                        vis_r = region_pool(pool4(txs['valid'][:num_lb]), Rk['img'], Rk['weights'])[:, 0] >= 0.9
                        keys.append(teacher.embed_regions(txs['fv'][:num_lb], (Rk['img'], Rk['weights'])))
                        klab.append(Rk['cls'])
                        Ra = select_regions(Rk, vis_r)
                        keys.append(teacher.embed_regions(txs['fa'][:num_lb], (Ra['img'], Ra['weights'])))
                        klab.append(Ra['cls'])
                        logs['xs_keys_aux_frac'] = float(vis_r.float().mean())
                    tfeat_w = tfeat[num_lb:num_lb + num_ulb]
                    tprob = tlogit[num_lb:num_lb + num_ulb].softmax(1)
                    if do_rect and rect_mode == 'weight':
                        tprob = apply_weights(tprob, wgt_w, alpha)
                    tconf, tpl = tprob.max(1)
                    if do_rect and rect_mode == 'agree':  # disagreeing pixels: no keys, unreliable negatives
                        tconf = tconf * gaussian_agrees(tprob, wgt_w, valid_q)
                    if use_diff:  # PLGJCL-CD: per-class difficulty (unlabelled images only)
                        cdiff.update(tconf, tpl, ignore_mask != 255)
                    kmap = tpl.clone()
                    kmap[(tconf < plg['pseudo_conf']) | (ignore_mask == 255)] = 255
                    if cl_on and cl_uk:  # PLGJCL-clean: unlabelled keys only where teacher is very sure and student agrees
                        kmap[(tconf < cl_ukc) | (pred_u_w.argmax(1) != tpl)] = 255
                    Rk_u = regions_from(kmap)
                    if sa_cfg.get('enable', True):
                        Rk_u = select_regions(Rk_u, sa.qualify(Rk_u['frac'], Rk_u['cls']))
                    Rk_u = select_regions(Rk_u, cap_patches_balanced(Rk_u['cls'], plg['max_patches'], gen_cpu))
                    if not cl_on or cl_uk:  # PLGJCL-clean: no pseudo-labelled keys
                        keys.append(teacher.embed_regions(tfeat_w, (Rk_u['img'], Rk_u['weights'])))
                        klab.append(Rk_u['cls'])
                    if use_diff and ctx_cfg.get('keys', True):  # PLGJCL-CD: confusable background as keys
                        for Ck, fk in ((ctx_regions(mask_x, int(ctx_cfg.get('max_keys', 16))), tfeat[:num_lb]),
                                       (ctx_regions(kmap, int(ctx_cfg.get('max_keys', 16))), tfeat_w)):
                            if Ck is not None:
                                keys.append(teacher.embed_regions(fk, (Ck['img'], Ck['weights'])))
                                klab.append(Ck['cls'])
                    queues.enqueue(torch.cat(keys).float(), torch.cat(klab))
                    inst = None
                    if unrel_cfg.get('enable', True):
                        unrel = (tconf < unrel_cfg.get('conf', plg['pseudo_conf'])) & (ignore_mask != 255)
                        Rr = mask_regions(unrel, win, stride, 4, plg['min_region_px'],
                                          unrel_cfg.get('max_per_image', 4), gen_cpu)
                        if Rr['img'].numel():
                            uqueue.enqueue(teacher.embed_regions(tfeat_w, (Rr['img'], Rr['weights'])).float(),
                                           region_pool(pool4(tprob), Rr['img'], Rr['weights']))
                        inst = uqueue.negatives(unrel_cfg.get('low_rank', 3))
                q_l, lab_l, g_l = split_q(z_l, Rl, nl_real, Pl)
                q_u, lab_u, g_u = split_q(z_u, Ru, nu_real, Pu)
                q, qlab, qgrp = torch.cat([q_l, q_u]), torch.cat([lab_l, lab_u]), torch.cat([g_l, g_u])
                if cl_protect:  # protected classes: negatives only, their own features are not contrasted
                    keep_q = ~torch.isin(qlab, torch.as_tensor(cl_protect, device=qlab.device))
                    q, qlab, qgrp = q[keep_q], qlab[keep_q], qgrp[keep_q]
                qw = None
                if use_diff:  # PLGJCL-CD: hard classes and their context weigh more in the contrastive loss
                    cwt = cdiff.weights()
                    qw = cwt[qlab].clone()
                    ctx_q = torch.zeros(qlab.numel(), dtype=torch.bool, device=qlab.device)
                    if nl_real > nl_main:
                        ctx_q[nl_main:nl_real] = True
                    if nu_real > nu_main:
                        ctx_q[q_l.shape[0] + nu_main:q_l.shape[0] + nu_real] = True
                    qw[ctx_q] = float(ctx_cfg.get('weight', 2.0))
                    logs.update(cd_w_max=float(cwt.max()),
                                cd_n_hard=int((cwt >= float(ctx_cfg.get('min_weight', 1.5))).sum()),
                                cd_n_ctx=int(ctx_q.sum()))
                dense_on = dense_cfg.get('enable', False)
                if qlab.numel():
                    n_neg = unrel_cfg.get('n_neg')
                    loss_plg, info = crit(q, qlab, queues, iters, total_iters, hnm_cfg.get('enable', True), gen,
                                          inst_neg=inst, groups=qgrp if dense_on else None,
                                          group_weights=[1.0, float(dense_cfg.get('weight', 1.0))],
                                          inst_k=int(n_neg) if n_neg else None, query_weights=qw)
                    logs.update(info)
                else:
                    loss_plg = q.sum() * 0.0
                w_plg = plg['weight'] * sigmoid_rampup(iters, ramp) * plg_weight_factor(plg, crit.sil_ema, iters, total_iters)
                ratio = float(plg.get('weight_ratio', 0.0))  # PLGJCL-lite: cap PLGJCL's share of the loss
                if ratio > 0 and float(loss_plg.detach()) > 0:
                    w_plg = min(w_plg, ratio * float(loss.detach()) / float(loss_plg.detach()))
                loss_main = loss.detach()
                loss = loss + w_plg * loss_plg
                logs.update(loss_plg=float(loss_plg.detach()), w_plg=w_plg, n_regions=int((qgrp == 0).sum()),
                            n_pixels=int((qgrp == 1).sum()))
                if xs_on:  # cross-sensor term on aligned cells of the labelled + weak unlabelled images
                    with torch.no_grad():
                        hw = sxs['zv'].shape[-2:]
                        lab_full = torch.cat([mask_x, torch.where(
                            (tlogit[num_lb:num_lb + num_ulb].softmax(1).max(1)[0] >= plg['pseudo_conf']) &
                            (ignore_mask != 255), tlogit[num_lb:num_lb + num_ulb].argmax(1),
                            torch.full_like(ignore_mask, 255))])
                        cls = cell_labels(lab_full, hw, nclass)
                        seen = torch.cat([torch.ones_like(mask_x, dtype=torch.float),
                                          (ignore_mask != 255).float()])[:, None]  # padding is never seen
                        okc = F.interpolate(sxs['valid'] * seen, size=hw, mode='area')[:, 0] >= 0.99
                        txs_s = {k: v[:num_lb + num_ulb] for k, v in txs.items()}
                    loss_xs, xinfo = xs_loss(sxs, txs_s, cls, okc, xs_cfg.get('mode', 'contrastive'),
                                             float(xs_cfg.get('tau', 0.2)), int(xs_cfg.get('cells_per_image', 64)),
                                             float(xs_cfg.get('var_weight', 1.0)), gen)
                    w_xs = float(xs_cfg.get('weight', 0.1)) * sigmoid_rampup(iters, ramp)
                    xr = float(xs_cfg.get('weight_ratio', 0.1))
                    if xr > 0 and float(loss_xs.detach()) > 0:
                        w_xs = min(w_xs, xr * float(loss_main) / float(loss_xs.detach()))
                    loss = loss + w_xs * loss_xs
                    logs.update(loss_xs=float(loss_xs.detach()), w_xs=w_xs, **xinfo)

            torch.distributed.barrier()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if use_plg:  # PLGJCL
                ema_update(teacher, net, ema_momentum(iters, cfg.get('ema_momentum', 0.99)))
                for k, v in logs.items():
                    plg_meter.setdefault(k, AverageMeter()).update(float(v))

            total_loss.update(loss.item())
            total_loss_x.update(loss_x.item())
            total_loss_s.update((loss_u_s1.item() + loss_u_s2.item()) / 2.0)
            total_loss_w_fp.update(loss_u_w_fp.item())

            mask_ratio = ((conf_u_w >= thrw) & (ignore_mask != 255)).sum().item() / \
                (ignore_mask != 255).sum()
            total_mask_ratio.update(mask_ratio.item())

            lr = cfg['lr'] * (1 - iters / total_iters) ** 0.9
            optimizer.param_groups[0]["lr"] = lr
            optimizer.param_groups[1]["lr"] = lr * cfg['lr_multi']

            if rank == 0:
                writer.add_scalar('train/loss_all', loss.item(), iters)
                writer.add_scalar('train/loss_x', loss_x.item(), iters)
                writer.add_scalar('train/loss_s', (loss_u_s1.item() + loss_u_s2.item()) / 2.0, iters)
                writer.add_scalar('train/loss_w_fp', loss_u_w_fp.item(), iters)
                writer.add_scalar('train/mask_ratio', mask_ratio, iters)

            if (i % (len(trainloader_u) // 8) == 0) and (rank == 0):
                logger.info('Iters: {:}, Total loss: {:.3f}, Loss x: {:.3f}, Loss s: {:.3f}, Loss w_fp: {:.3f}, Mask ratio: '
                            '{:.3f}'.format(i, total_loss.avg, total_loss_x.avg, total_loss_s.avg,
                                            total_loss_w_fp.avg, total_mask_ratio.avg)
                            + ''.join(' | %s %.3f' % (k, m.avg) for k, m in plg_meter.items()))  # PLGJCL

        # PLGJCL: evaluate every eval_every epochs and always at the last one (training is unaffected)
        last = epoch == cfg['epochs'] - 1
        if not last and (epoch + 1) % int(cfg.get('eval_every', 1)) != 0:
            if rank == 0:
                checkpoint = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                              'epoch': epoch, 'previous_best': previous_best}
                if use_plg:
                    checkpoint.update(teacher=teacher.state_dict(), queues=queues.state_dict(), sa=sa.state_dict(),
                                      uqueue=uqueue.state_dict(), sil_ema=crit.sil_ema, cdiff=cdiff.state_dict(), dyn_thr=dyn['thr'], ct_conf=ct_conf.detach().cpu())
                torch.save(checkpoint, os.path.join(args.save_path, 'latest.pth.tmp'))
                os.replace(os.path.join(args.save_path, 'latest.pth.tmp'), os.path.join(args.save_path, 'latest.pth'))
            continue

        eval_mode = 'sliding_window' if cfg['dataset'] == 'cityscapes' else 'original'
        mIoU, iou_class = evaluate(model, valloader, eval_mode, cfg)

        if rank == 0:
            for (cls_idx, iou) in enumerate(iou_class):
                logger.info('***** Evaluation ***** >>>> Class [{:} {:}] '
                            'IoU: {:.2f}'.format(cls_idx, CLASSES[cfg['dataset']][cls_idx], iou))
            logger.info('***** Evaluation {} ***** >>>> MeanIoU: {:.2f}\n'.format(eval_mode, mIoU))

            writer.add_scalar('eval/mIoU', mIoU, epoch)
            for i, iou in enumerate(iou_class):
                writer.add_scalar('eval/%s_IoU' % (CLASSES[cfg['dataset']][i]), iou, epoch)

        # PLGJCL: Gaussian classifier fusion and the EMA teacher, reported next to the official number
        if use_plg and eval_mode == 'original':
            fc = plg.get('fuse', {})
            if fc.get('enable', False) and int(queues.valid(plg['min_queue']).sum()) >= 2:
                lam_end = crit.lam(total_iters - 1, total_iters)
                for b, (m, _) in evaluate_fused(net, valloader, cfg, queues, lam_end,
                                                [float(x) for x in fc.get('betas', [1.0])]).items():
                    if rank == 0:
                        logger.info('***** Evaluation Gaussian fusion beta=%g ***** >>>> MeanIoU: %.2f' % (b, m))
                net.train()
            if last:
                t_mIoU, _ = evaluate(teacher, valloader, eval_mode, cfg)
                teacher.eval()
                if rank == 0:
                    logger.info('***** Evaluation EMA teacher ***** >>>> MeanIoU: %.2f' % t_mIoU)
            if rank == 0 and last:
                logger.info('***** FINAL (epoch %d) ***** >>>> MeanIoU: %.2f' % (epoch, mIoU))

        if rank == 0 and last and not (use_plg and eval_mode == 'original'):
            logger.info('***** FINAL (epoch %d) ***** >>>> MeanIoU: %.2f' % (epoch, mIoU))
        if last:
            write_result(args, cfg, model, mIoU, iou_class, eval_mode, rank, logger, epoch)
        is_best = mIoU > previous_best
        previous_best = max(mIoU, previous_best)
        if rank == 0:
            checkpoint = {
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch,
                'previous_best': previous_best,
            }
            if use_plg:  # PLGJCL
                checkpoint.update(teacher=teacher.state_dict(), queues=queues.state_dict(), sa=sa.state_dict(),
                                  uqueue=uqueue.state_dict(), sil_ema=crit.sil_ema, cdiff=cdiff.state_dict(), dyn_thr=dyn['thr'], ct_conf=ct_conf.detach().cpu())
            torch.save(checkpoint, os.path.join(args.save_path, 'latest.pth'))
            if is_best:
                torch.save(checkpoint, os.path.join(args.save_path, 'best.pth'))


if __name__ == '__main__':
    main()
