"""Two-sensor UniMatch V2 (official training loop, commit c05643f) and UniMatch V2 + PLGJCL.

With plg.enable=false this is UniMatch V2 line for line (EMA-teacher pseudo-labels, two strong views with
complementary dropout, AdamW, poly schedule, EMA 0.996), except for the shared changes of the multi-sensor
study that apply to every method: the two-sensor DINOv2-DPT model (v2/dpt_ms.py), the multi-sensor data
(dataset/ms.py), bf16 autocast if supported, evaluation every eval_every epochs on --val-list and ONE test
evaluation of the final model, mIoU over cfg['eval_classes'].
Reported model: the EMA model (UniMatch V2's teacher, which also produces its pseudo-labels); the student is
logged too.

PLGJCL (plg.enable=true) = the final FMB setting "D" of the ResNet runs, on this model:
  PLGJCL-clean (labelled region + pixel queries, labelled keys only where the teacher already predicts the
  label), hard queries, hard negative mining, unreliable negatives, silhouette lambda, cosine fade, and the
  cross-sensor term (JEPA on aligned last-layer token cells + cross-sensor class keys).  The PLGJCL teacher is
  UniMatch V2's EMA model.  Options of the ResNet script that D does not use are rejected (assert) here.
The cross-sensor pairs use the labelled images and the first strong view (cells inside its CutMix box are
excluded), each against the teacher's view of the same image (labelled / weak), which has the same geometry.
"""
import argparse
import json
import logging
import os
import pprint
import random
from copy import deepcopy

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
import yaml
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from dataset.ms import MSSemiDataset
from plgjcl import (ClassQueues, PLGJCLCriterion, SAThresholds, UnreliableQueue, cap_patches_balanced, hard_cap,
                    mask_regions, multiscale_regions, pixel_queries, select_regions, sigmoid_rampup, window_regions)
from plgjcl.xs import xs_loss
from util.classes import CLASSES
from util.dist_helper import setup_distributed
from util.ohem import ProbOhemCrossEntropy2d
from util.utils import AverageMeter, count_params, init_log, intersectionAndUnion
import v2.dpt_ms as dms
from v2.dpt_ms import TwoSensorDPT, region_pool

parser = argparse.ArgumentParser(description='Two-sensor UniMatch V2 (+ PLGJCL)')
parser.add_argument('--config', type=str, required=True)
parser.add_argument('--labeled-id-path', type=str, required=True)
parser.add_argument('--unlabeled-id-path', type=str, required=True)
parser.add_argument('--save-path', type=str, required=True)
parser.add_argument('--val-list', type=str, required=True)
parser.add_argument('--test-list', type=str, default=None)
parser.add_argument('--local_rank', '--local-rank', default=0, type=int)
parser.add_argument('--port', default=None, type=int)


def plg_weight_factor(plg, it, total):  # unimatch_plgjcl.plg_weight_factor, cosine / const modes
    import math
    mode = plg.get('weight_mode', 'const')
    lo = float(plg.get('weight_min', 0.0))
    if mode == 'const':
        return 1.0
    assert mode == 'cosine', mode
    t = min(1.0, it / float(max(1, total)) / max(1e-6, float(plg.get('weight_end', 1.0))))
    return lo + (1.0 - lo) * 0.5 * (1.0 + math.cos(math.pi * t))


def cell_labels(lab, size, nclass, purity=0.7):  # unimatch_plgjcl.cell_labels
    lab = lab.clone()
    lab[(lab < 0) | (lab >= nclass)] = nclass
    oh = F.one_hot(lab, nclass + 1).permute(0, 3, 1, 2).float()[:, :nclass]
    frac = F.interpolate(oh, size=size, mode='area')
    p, c = frac.max(1)
    c[p < purity] = -1
    return c


def check_plg_options(plg):
    """The D options; everything else of the ResNet script must be off (not implemented here)."""
    off = ['difficulty', 'dyn_thresh', 'softconf', 'mask_view', 'propagate', 'class_thresh', 'rectify', 'fuse', 'sens']
    for k in off:
        assert not plg.get(k, {}).get('enable', False), 'plg.%s is not supported by the UniMatch V2 script' % k
    cl = plg.get('clean', {})
    assert cl.get('enable', False) and not cl.get('unlabeled_queries', False) and not cl.get('unlabeled_keys', False), \
        'the UniMatch V2 script implements PLGJCL-clean with labelled queries and keys only (setting D)'
    assert plg.get('fp', {}).get('mode', 'fixed') == 'fixed'
    assert plg.get('weight_mode', 'const') in ('const', 'cosine')


@torch.no_grad()
def evaluate(model, loader, cfg, multiplier=14):
    """UniMatch V2 'original' evaluation (resize to a multiple of 14, predict, resize back); mIoU over
    cfg['eval_classes'] (FMB: all classes present in the test set)."""
    model.eval()
    inter, union = 0, 0
    for img, mask, _ in loader:
        img = img.cuda() if torch.cuda.is_available() else img
        h, w = img.shape[-2:]
        nh, nw = int(h / multiplier + 0.5) * multiplier, int(w / multiplier + 0.5) * multiplier
        pred = model(F.interpolate(img, (nh, nw), mode='bilinear', align_corners=True))
        pred = F.interpolate(pred, (h, w), mode='bilinear', align_corners=True).argmax(1)
        i, u, _ = intersectionAndUnion(pred.cpu().numpy(), mask.numpy(), cfg['nclass'], 255)
        it, ut = torch.from_numpy(i).float(), torch.from_numpy(u).float()
        if torch.cuda.is_available():
            it, ut = it.cuda(), ut.cuda()
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(it)
            torch.distributed.all_reduce(ut)
        inter, union = inter + it.cpu().numpy(), union + ut.cpu().numpy()
    iou = inter / (union + 1e-10) * 100.0
    cls = list(cfg['eval_classes']) if cfg.get('eval_classes') else list(range(cfg['nclass']))
    return float(np.mean(iou[cls])), iou


def amp_check(cfg, logger, rank):
    on = False
    if cfg.get('amp', False):
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        try:
            with torch.autocast(dev, dtype=torch.bfloat16):
                F.conv2d(torch.randn(1, 8, 16, 16, device=dev), torch.randn(8, 8, 3, 3, device=dev)).float().sum().item()
            on = True
        except RuntimeError:
            on = False
    dms.AMP['on'] = on
    if rank == 0:
        logger.info('bf16 autocast: %s' % ('on' if on else 'off (full precision)'))


def main():
    args = parser.parse_args()
    cfg = yaml.load(open(args.config, "r"), Loader=yaml.Loader)
    plg = cfg.get('plg', {'enable': False})
    use_plg = bool(plg.get('enable', False))
    logger = init_log('global', logging.INFO)
    logger.propagate = 0
    rank, world_size = setup_distributed(port=args.port)
    seed = int(cfg.get('seed', 0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if rank == 0:
        logger.info('{}\n'.format(pprint.pformat({**cfg, **vars(args), 'ngpus': world_size})))
        os.makedirs(args.save_path, exist_ok=True)
    amp_check(cfg, logger, rank)
    if use_plg:
        check_plg_options(plg)
    cudnn.enabled = True
    cudnn.benchmark = True

    model = TwoSensorDPT(cfg)
    sd = torch.load(os.path.join('pretrained', '%s.pth' % cfg['backbone']), map_location='cpu')
    model.backbone.load_state_dict(sd)
    if cfg.get('lock_backbone', False):
        for p in model.backbone.parameters():
            p.requires_grad = False
    optimizer = AdamW([
        {'params': [p for p in model.backbone.parameters() if p.requires_grad], 'lr': cfg['lr']},
        {'params': [p for n, p in model.named_parameters() if 'backbone' not in n], 'lr': cfg['lr'] * cfg['lr_multi']},
    ], lr=cfg['lr'], betas=(0.9, 0.999), weight_decay=0.01)
    if rank == 0:
        logger.info('Total params: {:.1f}M, encoder {:.1f}M, decoder {:.1f}M\n'.format(
            count_params(model), count_params(model.backbone), count_params(model.head)))

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    dev = torch.device('cuda', local_rank) if torch.cuda.is_available() else torch.device('cpu')
    model.to(dev)
    model = torch.nn.parallel.DistributedDataParallel(
        model, device_ids=[local_rank] if torch.cuda.is_available() else None, broadcast_buffers=False,
        output_device=local_rank if torch.cuda.is_available() else None, find_unused_parameters=True)
    model_ema = deepcopy(model)
    model_ema.eval()
    for p in model_ema.parameters():
        p.requires_grad = False
    net, teacher = model.module, model_ema.module

    if cfg['criterion']['name'] == 'CELoss':
        criterion_l = nn.CrossEntropyLoss(**cfg['criterion']['kwargs']).to(dev)
    elif cfg['criterion']['name'] == 'OHEM':
        criterion_l = ProbOhemCrossEntropy2d(**cfg['criterion']['kwargs']).to(dev)
    else:
        raise NotImplementedError(cfg['criterion']['name'])
    criterion_u = nn.CrossEntropyLoss(reduction='none').to(dev)

    trainset_u = MSSemiDataset(cfg, 'train_u', cfg['crop_size'], args.unlabeled_id_path)
    trainset_l = MSSemiDataset(cfg, 'train_l', cfg['crop_size'], args.labeled_id_path, nsample=len(trainset_u.ids))
    valset = MSSemiDataset(cfg, 'val', id_path=args.val_list)

    def seed_worker(worker_id):
        np.random.seed((torch.initial_seed() + worker_id) % 2 ** 32)

    nw = int(cfg.get('num_workers', 4))
    trainloader_l = DataLoader(trainset_l, batch_size=cfg['batch_size'], pin_memory=True, num_workers=nw,
                               drop_last=True, sampler=torch.utils.data.distributed.DistributedSampler(trainset_l),
                               worker_init_fn=seed_worker)
    trainloader_u = DataLoader(trainset_u, batch_size=cfg['batch_size'], pin_memory=True, num_workers=nw,
                               drop_last=True, sampler=torch.utils.data.distributed.DistributedSampler(trainset_u),
                               worker_init_fn=seed_worker)
    valloader = DataLoader(valset, batch_size=1, pin_memory=True, num_workers=1, drop_last=False,
                           sampler=torch.utils.data.distributed.DistributedSampler(valset))
    total_iters = len(trainloader_u) * cfg['epochs']
    nclass = cfg['nclass']

    # PLGJCL state (setting D) ------------------------------------------------------------------
    if use_plg:
        gen = torch.Generator(device=dev).manual_seed(seed)
        gen_cpu = torch.Generator().manual_seed(seed)
        queues = ClassQueues(nclass, plg['proj_dim'], plg['queue_len']).to(dev)
        sa_cfg = plg.get('sa', {})
        sa = SAThresholds(nclass, sa_cfg.get('target_frac', 0.8), sa_cfg.get('a0', 0.1), sa_cfg.get('power', 0.6),
                          sa_cfg.get('init', 'random'), seed=seed).to(dev)  # kept for state; unused under clean
        hnm_cfg = plg.get('hnm', {})
        crit = PLGJCLCriterion(tau=plg['tau'], lambda_max=plg['lambda_max'], psi=plg.get('psi', 1),
                               min_queue=plg['min_queue'], queue_len=plg['queue_len'],
                               hnm_r=hnm_cfg.get('r', 3), hnm_shrink=hnm_cfg.get('shrink', 'oas'),
                               hnm_min_survivors=hnm_cfg.get('min_survivors', 8),
                               hnm_discard=hnm_cfg.get('discard', 'auto'),
                               lambda_mode=plg.get('lambda_mode', 'silhouette'))
        unrel_cfg = plg.get('unreliable', {})
        uqueue = UnreliableQueue(unrel_cfg.get('queue_len', 1024), plg['proj_dim'], nclass).to(dev)
        dense_cfg = plg.get('dense', {})
        cl_min = float(plg['clean'].get('key_min_correct', 0.9))
        xs_cfg = plg.get('xs', {})
        xs_any = bool(xs_cfg.get('enable', False)) and cfg.get('streams') == 'two'
        xs_keys = xs_any and bool(xs_cfg.get('keys', True))
        xs_on = xs_any and bool(xs_cfg.get('pairs', True))
        xs_call = ('keys' if xs_keys else True) if xs_any else False
        wins = [int(w) for w in plg.get('wins', [])]
        hard_frac = float(plg.get('hard_query_frac', 0.0))
        ramp = int(plg.get('rampup_iters', len(trainloader_u)))
        plg_end_iter = int(float(plg.get('weight_end', 1.0)) * total_iters)
        win, stride = int(plg.get('patch_size', 128)), int(plg.get('stride', 64))
        skip = None if plg.get('include_background', True) else 0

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

    epoch, previous_best = -1, 0.0
    ck_path = os.path.join(args.save_path, 'latest.pth')
    if os.path.exists(ck_path):
        try:
            ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        except TypeError:
            ck = torch.load(ck_path, map_location='cpu')
        model.load_state_dict(ck['model'])
        model_ema.load_state_dict(ck['model_ema'])
        optimizer.load_state_dict(ck['optimizer'])
        epoch, previous_best = ck['epoch'], ck['previous_best']
        if use_plg and 'queues' in ck:
            queues.load_state_dict(ck['queues'])
            uqueue.load_state_dict(ck['uqueue'])
            crit.sil_ema = ck['sil_ema']
        if rank == 0:
            logger.info('************ Load from checkpoint at epoch %i\n' % epoch)

    for epoch in range(epoch + 1, cfg['epochs']):
        if rank == 0:
            logger.info('===========> Epoch: {:}, LR: {:.7f}, Previous best: {:.2f}'.format(
                epoch, optimizer.param_groups[0]['lr'], previous_best))
        meters = {k: AverageMeter() for k in ('loss', 'loss_x', 'loss_s', 'mask')}
        plg_meter = {}
        trainloader_l.sampler.set_epoch(epoch)
        trainloader_u.sampler.set_epoch(epoch)
        model.train()

        for i, ((img_x, mask_x), (img_u_w, img_u_s1, img_u_s2, ignore_mask, cutmix_box1, cutmix_box2)) in \
                enumerate(zip(trainloader_l, trainloader_u)):
            img_x, mask_x = img_x.to(dev), mask_x.to(dev)
            img_u_w, img_u_s1, img_u_s2 = img_u_w.to(dev), img_u_s1.to(dev), img_u_s2.to(dev)
            ignore_mask, cutmix_box1, cutmix_box2 = ignore_mask.to(dev), cutmix_box1.to(dev), cutmix_box2.to(dev)
            iters = epoch * len(trainloader_u) + i
            num_lb, num_ulb = img_x.shape[0], img_u_w.shape[0]
            plg_now = use_plg and iters < plg_end_iter
            logs = {}

            with torch.no_grad():
                if plg_now:  # one teacher pass on labelled + weak images: pseudo-labels, keys, cross-sensor targets
                    tres = model_ema(torch.cat((img_x, img_u_w)), feat=True, xs=xs_call)
                    tlogit, tfeat = tres[0], tres[1]
                    txs = tres[2] if xs_any else None
                    pred_u_w = tlogit[num_lb:].detach()
                    tprob_x4 = pool4(tlogit[:num_lb].softmax(1)) if hard_frac > 0 else None
                else:  # official
                    pred_u_w = model_ema(img_u_w).detach()
                conf_u_w = pred_u_w.softmax(dim=1).max(dim=1)[0]
                mask_u_w = pred_u_w.argmax(dim=1)

            box1 = cutmix_box1.unsqueeze(1).expand(img_u_s1.shape) == 1
            box2 = cutmix_box2.unsqueeze(1).expand(img_u_s2.shape) == 1
            img_u_s1[box1] = img_u_s1.flip(0)[box1]
            img_u_s2[box2] = img_u_s2.flip(0)[box2]

            if plg_now:  # labelled region + pixel queries in the same forward as the labelled images
                R_lab = regions_from(mask_x)
                Rl = cap(R_lab, plg['max_patches'] // 2, tprob_x4)
                Pl = pixels_from(mask_x, tprob_x4)
                nl_real = Rl['cls'].numel()
                if nl_real == 0:
                    Rl = dummy_regions(img_x)
                pix = None if Pl is None else (Pl['img'], Pl['y'], Pl['x'])
                sres = model(img_x, regions=(Rl['img'], Rl['weights']), pixels=pix, xs=xs_on)
                pred_x, z_l = sres[0], sres[1]
                sxs_l = sres[3] if xs_on else None
                # PLGJCL-clean has no pseudo-labelled queries; a dummy region keeps the projection head in this
                # forward too, so DDP sees every PLGJCL parameter in both forwards (as in the ResNet script)
                Ru = dummy_regions(img_u_s1)
                sres_u = model(torch.cat((img_u_s1, img_u_s2)), comp_drop=True, regions=(Ru['img'], Ru['weights']),
                               xs=xs_on)
                preds_u = sres_u[0]
                sxs_u = sres_u[3] if xs_on else None
                pred_u_s1, pred_u_s2 = preds_u.chunk(2)
            else:  # official
                pred_x = model(img_x)
                pred_u_s1, pred_u_s2 = model(torch.cat((img_u_s1, img_u_s2)), comp_drop=True).chunk(2)

            mask1, conf1, ign1 = mask_u_w.clone(), conf_u_w.clone(), ignore_mask.clone()
            mask2, conf2, ign2 = mask_u_w.clone(), conf_u_w.clone(), ignore_mask.clone()
            mask1[cutmix_box1 == 1] = mask_u_w.flip(0)[cutmix_box1 == 1]
            conf1[cutmix_box1 == 1] = conf_u_w.flip(0)[cutmix_box1 == 1]
            ign1[cutmix_box1 == 1] = ignore_mask.flip(0)[cutmix_box1 == 1]
            mask2[cutmix_box2 == 1] = mask_u_w.flip(0)[cutmix_box2 == 1]
            conf2[cutmix_box2 == 1] = conf_u_w.flip(0)[cutmix_box2 == 1]
            ign2[cutmix_box2 == 1] = ignore_mask.flip(0)[cutmix_box2 == 1]

            loss_x = criterion_l(pred_x, mask_x) if bool((mask_x != 255).any()) else pred_x.sum() * 0.0
            loss_u_s1 = criterion_u(pred_u_s1, mask1) * ((conf1 >= cfg['conf_thresh']) & (ign1 != 255))
            loss_u_s1 = loss_u_s1.sum() / (ign1 != 255).sum().item()
            loss_u_s2 = criterion_u(pred_u_s2, mask2) * ((conf2 >= cfg['conf_thresh']) & (ign2 != 255))
            loss_u_s2 = loss_u_s2.sum() / (ign2 != 255).sum().item()
            loss_u_s = (loss_u_s1 + loss_u_s2) / 2.0
            loss = (loss_x + loss_u_s) / 2.0

            if plg_now:  # PLGJCL: clean labelled keys (+ cross-sensor keys), unreliable negatives, loss
                with torch.no_grad():
                    Rk = select_regions(R_lab, cap_patches_balanced(R_lab['cls'], plg['max_patches'], gen_cpu))
                    corr4 = pool4(((tlogit[:num_lb].argmax(1) == mask_x) & (mask_x != 255)).float()[:, None])
                    okk = region_pool(corr4, Rk['img'], Rk['weights'])[:, 0] >= cl_min
                    logs['clean_key_frac'] = float(okk.float().mean()) if okk.numel() else 1.0
                    Rk = select_regions(Rk, okk)
                    keys, klab = [teacher.embed_regions(tfeat[:num_lb], (Rk['img'], Rk['weights']))], [Rk['cls']]
                    if xs_keys and Rk['cls'].numel():
                        vis_r = region_pool(pool4(txs['valid'][:num_lb]), Rk['img'], Rk['weights'])[:, 0] >= 0.9
                        keys.append(teacher.embed_regions(txs['fv'][:num_lb], (Rk['img'], Rk['weights'])))
                        klab.append(Rk['cls'])
                        Ra = select_regions(Rk, vis_r)
                        keys.append(teacher.embed_regions(txs['fa'][:num_lb], (Ra['img'], Ra['weights'])))
                        klab.append(Ra['cls'])
                    queues.enqueue(torch.cat(keys).float(), torch.cat(klab))
                    inst = None
                    if unrel_cfg.get('enable', True):
                        tprob = tlogit[num_lb:].softmax(1)
                        tconf = tprob.max(1)[0]
                        unrel = (tconf < unrel_cfg.get('conf', plg['pseudo_conf'])) & (ignore_mask != 255)
                        Rr = mask_regions(unrel, win, stride, 4, plg['min_region_px'],
                                          unrel_cfg.get('max_per_image', 4), gen_cpu)
                        if Rr['img'].numel():
                            uqueue.enqueue(teacher.embed_regions(tfeat[num_lb:], (Rr['img'], Rr['weights'])).float(),
                                           region_pool(pool4(tprob), Rr['img'], Rr['weights']))
                        inst = uqueue.negatives(unrel_cfg.get('low_rank', 3))
                q, qlab, qgrp = split_q(z_l, Rl, nl_real, Pl)
                if qlab.numel():
                    n_neg = unrel_cfg.get('n_neg')
                    loss_plg, info = crit(q, qlab, queues, iters, total_iters, hnm_cfg.get('enable', True), gen,
                                          inst_neg=inst, groups=qgrp if dense_cfg.get('enable', False) else None,
                                          group_weights=[1.0, float(dense_cfg.get('weight', 1.0))],
                                          inst_k=int(n_neg) if n_neg else None)
                    logs.update(info)
                else:
                    loss_plg = z_l.sum() * 0.0
                w_plg = plg['weight'] * sigmoid_rampup(iters, ramp) * plg_weight_factor(plg, iters, total_iters)
                ratio = float(plg.get('weight_ratio', 0.0))
                if ratio > 0 and float(loss_plg.detach()) > 0:
                    w_plg = min(w_plg, ratio * float(loss.detach()) / float(loss_plg.detach()))
                loss_main = loss.detach()
                loss = loss + w_plg * loss_plg
                logs.update(loss_plg=float(loss_plg.detach()), w_plg=w_plg, n_regions=int((qgrp == 0).sum()),
                            n_pixels=int((qgrp == 1).sum()))
                if xs_on:  # cross-sensor pairs: labelled images and strong view 1 vs the teacher's labelled / weak
                    with torch.no_grad():
                        hw = sxs_l['zv'].shape[-2:]
                        tconf_u, tpl_u = tlogit[num_lb:].softmax(1).max(1)
                        pl = torch.where((tconf_u >= plg['pseudo_conf']) & (ignore_mask != 255), tpl_u,
                                         torch.full_like(ignore_mask, 255))
                        cls = cell_labels(torch.cat([mask_x, pl]), hw, nclass)
                        seen = torch.cat([torch.ones_like(mask_x, dtype=torch.float),
                                          ((ignore_mask != 255) & (cutmix_box1 != 1)).float()])[:, None]
                        valid = torch.cat([sxs_l['valid'], sxs_u['valid'][:num_ulb]])
                        okc = F.interpolate(valid * seen, size=hw, mode='area')[:, 0] >= 0.99
                    sxs = {k: torch.cat([sxs_l[k], sxs_u[k][:num_ulb]]) for k in ('zv', 'za', 'pv', 'pa') if k in sxs_l}
                    txs_s = {k: txs[k] for k in ('zv', 'za')}
                    loss_xs, xinfo = xs_loss(sxs, txs_s, cls, okc, xs_cfg.get('mode', 'jepa'),
                                             float(xs_cfg.get('tau', 0.2)), int(xs_cfg.get('cells_per_image', 64)),
                                             float(xs_cfg.get('var_weight', 1.0)), gen)
                    w_xs = float(xs_cfg.get('weight', 0.1)) * sigmoid_rampup(iters, ramp)
                    xr = float(xs_cfg.get('weight_ratio', 0.0))
                    if xr > 0 and float(loss_xs.detach()) > 0:
                        w_xs = min(w_xs, xr * float(loss_main) / float(loss_xs.detach()))
                    loss = loss + w_xs * loss_xs
                    logs.update(loss_xs=float(loss_xs.detach()), w_xs=w_xs, **xinfo)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            meters['loss'].update(loss.item())
            meters['loss_x'].update(loss_x.item())
            meters['loss_s'].update(loss_u_s.item())
            meters['mask'].update(float(((conf_u_w >= cfg['conf_thresh']) & (ignore_mask != 255)).sum().item()
                                        / max(1, (ignore_mask != 255).sum().item())))
            for k, v in logs.items():
                plg_meter.setdefault(k, AverageMeter()).update(float(v))

            lr = cfg['lr'] * (1 - iters / total_iters) ** 0.9
            optimizer.param_groups[0]["lr"] = lr
            optimizer.param_groups[1]["lr"] = lr * cfg['lr_multi']
            ema_ratio = min(1 - 1 / (iters + 1), float(cfg.get('ema_v2', 0.996)))
            with torch.no_grad():
                for p, pe in zip(model.parameters(), model_ema.parameters()):
                    pe.copy_(pe * ema_ratio + p.detach() * (1 - ema_ratio))
                for b, be in zip(model.buffers(), model_ema.buffers()):
                    be.copy_(be * ema_ratio + b.detach() * (1 - ema_ratio))

            if (i % max(1, len(trainloader_u) // 8) == 0) and rank == 0:
                logger.info('Iters: {:}, LR: {:.7f}, Total loss: {:.3f}, Loss x: {:.3f}, Loss s: {:.3f}, Mask ratio: '
                            '{:.3f}'.format(i, optimizer.param_groups[0]['lr'], meters['loss'].avg,
                                            meters['loss_x'].avg, meters['loss_s'].avg, meters['mask'].avg)
                            + ''.join(' | %s %.3f' % (k, m.avg) for k, m in plg_meter.items()))

        last = epoch == cfg['epochs'] - 1
        if last or (epoch + 1) % int(cfg.get('eval_every', 10)) == 0:
            miou_s, _ = evaluate(model, valloader, cfg)
            miou_e, iou_e = evaluate(model_ema, valloader, cfg)
            if rank == 0:
                logger.info('***** Evaluation original ***** >>>> MeanIoU: %.2f' % miou_e)
                logger.info('***** Evaluation student ***** >>>> MeanIoU: %.2f' % miou_s)
            previous_best = max(previous_best, miou_e)
            if last:
                if rank == 0:
                    logger.info('***** FINAL (epoch %d) ***** >>>> MeanIoU: %.2f' % (epoch, miou_e))
                write_result(args, cfg, model, model_ema, miou_e, iou_e, miou_s, rank, logger, epoch)
        if rank == 0:
            ck = {'model': model.state_dict(), 'model_ema': model_ema.state_dict(),
                  'optimizer': optimizer.state_dict(), 'epoch': epoch, 'previous_best': previous_best}
            if use_plg:
                ck.update(queues=queues.state_dict(), uqueue=uqueue.state_dict(), sil_ema=crit.sil_ema)
            torch.save(ck, ck_path + '.tmp')
            os.replace(ck_path + '.tmp', ck_path)


def write_result(args, cfg, model, model_ema, val_miou, val_iou, val_student, rank, logger, epoch):
    res = {'epoch': epoch, 'reported_model': 'ema', 'val_list': args.val_list, 'val_miou': float(val_miou),
           'val_iou': [float(x) for x in val_iou], 'val_miou_student': float(val_student)}
    if args.test_list:
        testset = MSSemiDataset(cfg, 'val', id_path=args.test_list)
        loader = DataLoader(testset, batch_size=1, pin_memory=True, num_workers=1, drop_last=False,
                            sampler=torch.utils.data.distributed.DistributedSampler(testset))
        t_e, t_iou = evaluate(model_ema, loader, cfg)
        t_s, _ = evaluate(model, loader, cfg)
        res.update(test_list=args.test_list, test_miou=float(t_e), test_iou=[float(x) for x in t_iou],
                   test_miou_student=float(t_s))
        if rank == 0:
            for c, iou in enumerate(t_iou):
                logger.info('***** TEST ***** >>>> Class [{:} {:}] IoU: {:.2f}'.format(c, CLASSES[cfg['dataset']][c], iou))
            logger.info('***** TEST FINAL (epoch %d) ***** >>>> MeanIoU: %.2f' % (epoch, t_e))
            logger.info('***** TEST student (epoch %d) ***** >>>> MeanIoU: %.2f' % (epoch, t_s))
    if rank == 0:
        json.dump(res, open(os.path.join(args.save_path, 'result.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
    if torch.distributed.is_initialized():  # exit cleanly (a process left behind keeps GPU memory)
        torch.distributed.destroy_process_group()
