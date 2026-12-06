"""MixPL for two sensors (visible + infrared), with PLGJCL added (M3FD detection).

TwoSensorResNet   ONE ResNet-50 (shared weights, the official MSRA caffe ImageNet weights of the MixPL configs)
                  encodes each sensor; at every stage the two maps are fused by a 1x1 convolution initialised to
                  their average; FPN, RPN and RoI head are the official ones.  The detection counterpart of the
                  two-stream models used for FMB and of the Unbiased Teacher M3FD runs.
TwoSensorDetDataPreprocessor   the official DetDataPreprocessor with 6 mean / std values.
MSMixPL           the official MixPL loss (pseudo Mixup, pseudo Mosaic, erasing, cache), unchanged except that
                  its image buffers hold 6 channels, plus, when enabled in semi_train_cfg.plg:
                    * PLGJCL on ground-truth box patches of the labelled batch (PLGJCL-clean), with the settings
                      of the Unbiased Teacher M3FD runs (hard negative mining, area threshold, cosine fade, cap
                      at 0.2 of the detection loss);
                    * the cross-sensor JEPA term on aligned res5 cells of the unlabelled (pseudo-Mixup) student
                      batch: the student's embedding of one sensor predicts the EMA teacher's embedding of the
                      other sensor at the same cell (weight 0.5, the FMB setting).
                  With plg disabled the model is the official MixPL (on two sensors).
"""
import copy
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from mmdet.models.backbones import ResNet
from mmdet.models.data_preprocessors import DetDataPreprocessor
from mmdet.models.utils import filter_gt_instances, rename_loss_dict, reweight_loss_dict
from mmdet.registry import MODELS
from mmdet.structures import DetDataSample
from projects.MixPL.mixpl import MixPL

from plgjcl import (ClassQueues, PLGJCLCriterion, ProjectionHead, SAThresholds, cap_patches_balanced,
                    extract_box_patches, make_key_views, sigmoid_rampup)
from plgjcl.patches import select
from plgjcl.xs import xs_heads, xs_loss


@MODELS.register_module()
class TwoSensorResNet(ResNet):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.fuse = nn.ModuleList()
        for i in self.out_indices:
            c = self.base_channels * self.block.expansion * 2 ** i
            conv = nn.Conv2d(2 * c, c, 1, bias=False)
            with torch.no_grad():
                eye = torch.eye(c).view(c, c, 1, 1) * 0.5
                conv.weight.copy_(torch.cat([eye, eye], 1))
            self.fuse.append(conv)
        self.keep_last = False
        self.last = None

    def forward(self, x):
        n = x.shape[0]
        outs = super().forward(torch.cat([x[:, :3], x[:, 3:6]], 0))
        if self.keep_last:  # last-stage map of each sensor, for the cross-sensor term
            self.last = (outs[-1][:n], outs[-1][n:])
        return tuple(f(torch.cat([o[:n], o[n:]], 1)) for f, o in zip(self.fuse, outs))


@MODELS.register_module()
class TwoSensorDetDataPreprocessor(DetDataPreprocessor):
    def __init__(self, mean, std, **kwargs):
        assert len(mean) == 6 and len(std) == 6, 'two sensors: 6 mean and 6 std values (visible, infrared)'
        super().__init__(mean=mean[:3], std=std[:3], **kwargs)
        self.register_buffer('mean', torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1), False)
        self.register_buffer('std', torch.tensor(std, dtype=torch.float32).view(-1, 1, 1), False)


def _sum_losses(losses):
    tot = 0.0
    for k, v in losses.items():
        if 'loss' not in k:
            continue
        if isinstance(v, (list, tuple)):
            tot = tot + sum(float(x.detach()) for x in v)
        else:
            tot = tot + float(v.detach())
    return tot if math.isfinite(tot) else 0.0


@MODELS.register_module()
class MSMixPL(MixPL):
    def __init__(self, detector, semi_train_cfg=None, semi_test_cfg=None, data_preprocessor=None, init_cfg=None):
        super().__init__(detector=detector, semi_train_cfg=semi_train_cfg, semi_test_cfg=semi_test_cfg,
                         data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        pc = dict(semi_train_cfg.get('plg', {}) or {})
        self.plg_on = bool(pc.get('enabled', False))
        self.xs_on = bool(pc.get('xs_enabled', False))
        self.pc = pc
        self.register_buffer('plg_iter', torch.zeros((), dtype=torch.long))  # saved with the checkpoint
        res5 = self.student.backbone.base_channels * self.student.backbone.block.expansion * 2 ** 3
        if self.plg_on:
            C = self.student.roi_head.bbox_head.num_classes
            for m in (self.student, self.teacher):
                m.plg_proj = ProjectionHead(res5, pc['proj_hidden'], pc['proj_dim'])
            self.teacher.plg_proj.load_state_dict(self.student.plg_proj.state_dict())
            self.plg_queues = ClassQueues(C, pc['proj_dim'], pc['queue_len'])
            self.plg_sa = SAThresholds(C, pc['sa_target'], pc['sa_a0'], pc['sa_power'], 'random', seed=pc['seed'])
            self.plg_crit = PLGJCLCriterion(
                tau=pc['tau'], lambda_max=pc['lambda_max'], psi='auto', min_queue=pc['min_queue'],
                queue_len=pc['queue_len'], hnm_r=pc['hnm_r'], hnm_shrink=pc['hnm_shrink'],
                hnm_min_survivors=pc['hnm_min_survivors'], hnm_discard=pc['hnm_discard'])
        if self.xs_on:
            for m in (self.student, self.teacher):
                m.xs_head, m.xs_pred = xs_heads(res5, pc['xs_dim'], pc['xs_hidden'], 'jepa')
                m.backbone.keep_last = True
            self.teacher.xs_head.load_state_dict(self.student.xs_head.state_dict())
            self.teacher.xs_pred.load_state_dict(self.student.xs_pred.state_dict())
        if self.semi_train_cfg.get('freeze_teacher', True):
            self.freeze(self.teacher)
        self._gen = None

    def loss_by_pseudo_instances(self, batch_inputs, batch_data_samples, batch_info=None):
        """Official, plus one fix (baseline and PLGJCL alike): pseudo-boxes that became degenerate after the cache
        resize / clamping of Mixup and Mosaic are removed with MixPL's own min_pseudo_bbox_wh rule (the official
        code applies it only before mixing; a zero-height box makes the box-regression target -inf)."""
        batch_data_samples = filter_gt_instances(
            batch_data_samples, wh_thr=self.semi_train_cfg.get('min_pseudo_bbox_wh', (1e-2, 1e-2)))
        return super().loss_by_pseudo_instances(batch_inputs, batch_data_samples, batch_info)

    # ------------------------------------------------------------------ official MixPL, 6-channel buffers
    def merge(self, inputs_list, batch_data_samples):
        batch_size = len(inputs_list)
        C = inputs_list[0].shape[0]
        h, w = 0, 0
        for i in range(batch_size):
            img_h, img_w = batch_data_samples[i].img_shape
            h, w = max(h, img_h), max(w, img_w)
        h, w = max(h, math.ceil(h / 32) * 32), max(w, math.ceil(w / 32) * 32)
        batch_inputs = torch.zeros((batch_size, C, h, w)).to(self.data_preprocessor.device)
        for i in range(batch_size):
            img_h, img_w = batch_data_samples[i].img_shape
            batch_inputs[i, :, :img_h, :img_w] = inputs_list[i]
            batch_data_samples[i].set_metainfo({'batch_input_shape': (h, w)})
            batch_data_samples[i].set_metainfo({'pad_shape': (h, w)})
        return batch_inputs, batch_data_samples

    def mixup(self, dst_inputs_list, batch_dst_data_samples, src_inputs_list, batch_src_data_samples):
        batch_size = len(dst_inputs_list)
        mixup_inputs_list, batch_mixup_data_samples = [], []
        for i in range(batch_size):
            dst_inputs, dst_data_samples = dst_inputs_list[i], batch_dst_data_samples[i]
            src_inputs, src_data_samples = src_inputs_list[i], batch_src_data_samples[i]
            dst_shape, src_shape = dst_inputs.shape[-2:], src_inputs.shape[-2:]
            mixup_shape = (max(dst_shape[0], src_shape[0]), max(dst_shape[1], src_shape[1]))
            d_x1 = np.random.randint(mixup_shape[1] - dst_shape[1] + 1)
            d_y1 = np.random.randint(mixup_shape[0] - dst_shape[0] + 1)
            d_x2, d_y2 = d_x1 + dst_shape[1], d_y1 + dst_shape[0]
            s_x1 = np.random.randint(mixup_shape[1] - src_shape[1] + 1)
            s_y1 = np.random.randint(mixup_shape[0] - src_shape[0] + 1)
            s_x2, s_y2 = s_x1 + src_shape[1], s_y1 + src_shape[0]
            mixup_inputs = dst_inputs.new_zeros((dst_inputs.shape[0], mixup_shape[0], mixup_shape[1]))
            mixup_inputs[:, d_y1:d_y2, d_x1:d_x2] += dst_inputs * 0.5
            mixup_inputs[:, s_y1:s_y2, s_x1:s_x2] += src_inputs * 0.5
            img_meta = dst_data_samples.metainfo
            img_meta['img_shape'] = mixup_shape
            mixup_data_samples = DetDataSample(metainfo=img_meta)
            dst_gt_instances = copy.deepcopy(dst_data_samples.gt_instances)
            dst_gt_instances.bboxes[:, ::2] += d_x1
            dst_gt_instances.bboxes[:, 1::2] += d_y1
            src_gt_instances = copy.deepcopy(src_data_samples.gt_instances)
            src_gt_instances.bboxes[:, ::2] += s_x1
            src_gt_instances.bboxes[:, 1::2] += s_y1
            mixup_data_samples.gt_instances = dst_gt_instances.cat([dst_gt_instances, src_gt_instances])
            mixup_inputs_list.append(mixup_inputs)
            batch_mixup_data_samples.append(mixup_data_samples)
        return mixup_inputs_list, batch_mixup_data_samples

    def mosaic(self, inputs_list, batch_data_samples):
        batch_size = len(inputs_list)
        h, w = 0, 0
        for i in range(batch_size):
            img_h, img_w = batch_data_samples[i].img_shape
            h, w = max(h, img_h), max(w, img_w)
        h, w = max(h, math.ceil(h / 16) * 16), max(w, math.ceil(w / 16) * 16)
        mosaic_inputs = inputs_list[0].new_zeros((1, inputs_list[0].shape[0], h * 2, w * 2))
        img_meta = batch_data_samples[0].metainfo
        img_meta['batch_input_shape'] = (h * 2, w * 2)
        img_meta['img_shape'] = (h * 2, w * 2)
        img_meta['pad_shape'] = (h * 2, w * 2)
        mosaic_data_samples = [DetDataSample(metainfo=img_meta)]
        mosaic_instances = []
        for i in range(batch_size):
            data_samples_i = copy.deepcopy(batch_data_samples[i])
            gt_instances_i = data_samples_i.gt_instances
            h_i, w_i = data_samples_i.img_shape
            if i == 0:
                mosaic_inputs[0, :, h - h_i:h, w - w_i:w] += inputs_list[i]
                gt_instances_i.bboxes[:, ::2] += w - w_i
                gt_instances_i.bboxes[:, 1::2] += h - h_i
            elif i == 1:
                mosaic_inputs[0, :, h - h_i:h, w:w + w_i] += inputs_list[i]
                gt_instances_i.bboxes[:, ::2] += w
                gt_instances_i.bboxes[:, 1::2] += h - h_i
            elif i == 2:
                mosaic_inputs[0, :, h:h + h_i, w - w_i:w] += inputs_list[i]
                gt_instances_i.bboxes[:, ::2] += w - w_i
                gt_instances_i.bboxes[:, 1::2] += h
            else:
                mosaic_inputs[0, :, h:h + h_i, w:w + w_i] += inputs_list[i]
                gt_instances_i.bboxes[:, ::2] += w
                gt_instances_i.bboxes[:, 1::2] += h
            mosaic_instances.append(gt_instances_i)
        mosaic_data_samples[0].gt_instances = mosaic_instances[0].cat(mosaic_instances)
        return mosaic_inputs, mosaic_data_samples

    # ------------------------------------------------------------------ loss = official MixPL.loss + PLGJCL terms
    def loss(self, multi_batch_inputs, multi_batch_data_samples):
        it = int(self.plg_iter)
        losses = dict()
        losses.update(**self.loss_by_gt_instances(multi_batch_inputs['sup'], multi_batch_data_samples['sup']))
        origin_batch_pseudo_data_samples, batch_info = self.get_pseudo_instances(
            multi_batch_inputs['unsup_teacher'], multi_batch_data_samples['unsup_teacher'])
        multi_batch_data_samples['unsup_student'] = self.project_pseudo_instances(
            origin_batch_pseudo_data_samples, multi_batch_data_samples['unsup_student'])

        batch_unsup_inputs = copy.deepcopy(multi_batch_inputs['unsup_student'])
        batch_unsup_data_samples = copy.deepcopy(multi_batch_data_samples['unsup_student'])
        batch_unsup_inputs, batch_unsup_data_samples = self.merge(
            *zip(*list(map(self.erase, *self.split(batch_unsup_inputs, batch_unsup_data_samples)))))

        sample_size = len(multi_batch_data_samples['unsup_student'])
        mixup_idxs = np.random.choice(range(sample_size), sample_size, replace=False)
        mosaic_idxs = np.random.choice(range(4), 4, replace=False) + sample_size
        if self.semi_train_cfg.mixup and len(self.cache_inputs) == self.semi_train_cfg.cache_size:
            dst_inputs_list, batch_dst_data_samples = self.split(batch_unsup_inputs, batch_unsup_data_samples)
            img_shapes = [tuple(batch_unsup_inputs.shape[-2:])] * batch_unsup_inputs.shape[0]
            src_inputs_list, batch_src_data_samples = self.get_batch(mixup_idxs, img_shapes)
            batch_unsup_inputs, batch_unsup_data_samples = self.merge(*self.mixup(
                dst_inputs_list, batch_dst_data_samples, src_inputs_list, batch_src_data_samples))

        if self.semi_train_cfg.mixup:
            losses.update(**rename_loss_dict('mixup_', self.loss_by_pseudo_instances(
                batch_unsup_inputs, batch_unsup_data_samples)))
        else:
            losses.update(**self.loss_by_pseudo_instances(batch_unsup_inputs, batch_unsup_data_samples))

        if self.xs_on:  # student res5 of this forward; teacher on the same (mixed) images
            losses.update(self._xs_term(batch_unsup_inputs, batch_unsup_data_samples, it))

        if self.semi_train_cfg.mosaic and len(self.cache_inputs) == self.semi_train_cfg.cache_size:
            if len(self.semi_train_cfg.mosaic_shape) == 1:
                img_shapes = [self.semi_train_cfg.mosaic_shape[0]] * 4
            else:
                mosaic_shape = self.semi_train_cfg.mosaic_shape
                mosaic_h = np.random.randint(
                    min(mosaic_shape[0][0], mosaic_shape[1][0]), max(mosaic_shape[0][0], mosaic_shape[1][0]))
                mosaic_w = np.random.randint(
                    min(mosaic_shape[0][1], mosaic_shape[1][1]), max(mosaic_shape[0][1], mosaic_shape[1][1]))
                img_shapes = [(mosaic_h, mosaic_w)] * 4
            src_inputs_list, batch_src_data_samples = self.get_batch(mosaic_idxs, img_shapes)
            mosaic_inputs, mosaic_data_samples = self.mosaic(src_inputs_list, batch_src_data_samples)
            mosaic_losses = self.loss_by_pseudo_instances(mosaic_inputs, mosaic_data_samples)
            losses.update(**rename_loss_dict('mosaic_', reweight_loss_dict(
                mosaic_losses, self.semi_train_cfg.mosaic_weight)))
        self.update_cache(multi_batch_inputs['unsup_student'], multi_batch_data_samples['unsup_student'])

        if self.plg_on:
            losses.update(self._plgjcl_term(multi_batch_inputs['sup'], multi_batch_data_samples['sup'], it, losses))
        self.plg_iter += 1
        return losses

    # ------------------------------------------------------------------ PLGJCL components
    def _generator(self, dev):
        if self._gen is None:
            self._gen = torch.Generator(device=dev).manual_seed(int(self.pc.get('seed', 0)))
        return self._gen

    def _xs_term(self, inputs, data_samples, it):
        pc = self.pc
        sv, sa = self.student.backbone.last
        with torch.no_grad():
            self.teacher.backbone(inputs)
            tv, ta = self.teacher.backbone.last
            for hs, ht in ((self.student.xs_head, self.teacher.xs_head), (self.student.xs_pred, self.teacher.xs_pred)):
                for bs, bt in zip(hs.buffers(), ht.buffers()):  # BN statistics: the EMA hook skips buffers
                    bt.copy_(bs)
            txs = {'zv': self.teacher.xs_head(tv.float()), 'za': self.teacher.xs_head(ta.float())}
        zv, za = self.student.xs_head(sv.float()), self.student.xs_head(sa.float())
        sxs = {'zv': zv, 'za': za, 'pv': self.student.xs_pred(zv), 'pa': self.student.xs_pred(za)}
        B, _, h, w = sv.shape
        ok = torch.zeros(B, h, w, dtype=torch.bool, device=sv.device)
        for b, ds in enumerate(data_samples):  # cells inside each image, not padding
            ih, iw = ds.img_shape
            ok[b, :max(1, -(-int(ih) // 32)), :max(1, -(-int(iw) // 32))] = True
        cls = torch.full((B, h, w), -1, dtype=torch.long, device=sv.device)
        loss, info = xs_loss(sxs, txs, cls, ok, 'jepa', pc['xs_tau'], pc['xs_cells'], pc['xs_var_weight'],
                             self._generator(sv.device))
        wgt = pc['xs_weight'] * sigmoid_rampup(it, pc['xs_rampup'])
        out = {'loss_xs': loss * wgt}
        if 'xs_std' in info:
            out['xs_std'] = torch.tensor(info['xs_std'], device=sv.device)
        return out

    def _embed(self, net, patches):
        z = net.plg_proj(net.backbone(patches)[-1].float().mean((2, 3)))
        return F.normalize(z, dim=1)

    def _plgjcl_term(self, inputs, data_samples, it, losses):
        pc = self.pc
        dev = inputs.device
        boxes = [ds.gt_instances.bboxes for ds in data_samples]
        boxes = [b.tensor if hasattr(b, 'tensor') else b for b in boxes]
        labels = [ds.gt_instances.labels for ds in data_samples]
        sizes = [tuple(int(x) for x in ds.img_shape) for ds in data_samples]
        P = extract_box_patches(inputs, boxes, labels, sizes, pc['patch_size'])
        warm = it < pc['burn_iters']  # area threshold and hard negative mining after the warm-up, as in UT runs
        if not warm and P['labels'].numel():
            self.plg_sa.update(P['fracs'], P['labels'])
            P = select(P, self.plg_sa.qualify(P['fracs'], P['labels']))
        gen = self._generator(dev)
        P = select(P, cap_patches_balanced(P['labels'], pc['max_patches'], torch.Generator().manual_seed(
            int(pc.get('seed', 0)) * 100003 + it)))
        n_real = int(P['labels'].numel())
        if n_real == 0:
            return {'loss_plgjcl': inputs.sum() * 0.0}
        mean = [m / 255.0 for m in self.student.data_preprocessor.mean.view(-1).tolist()]
        std = [s / 255.0 for s in self.student.data_preprocessor.std.view(-1).tolist()]
        with torch.no_grad():
            views, _ = make_key_views(P['patches'], P['masks'], pc['n_key_views'], mean, std, gen,
                                      channel_order='bgr')
            k = self._embed(self.teacher, views).view(pc['n_key_views'], n_real, -1).mean(0)
            self.plg_queues.enqueue(k, P['labels'])
        q = self._embed(self.student, P['patches'])
        max_it = int(pc['max_iters'])
        loss, info = self.plg_crit(q, P['labels'], self.plg_queues, it, max_it, (not warm) and pc['hnm'], gen)
        w = pc['weight'] * sigmoid_rampup(it, pc['rampup'])
        if pc['fade_end'] > 0:  # cosine fade to 0 at fade_end x max_iters
            t = min(1.0, it / max(1.0, pc['fade_end'] * max_it))
            w = w * 0.5 * (1.0 + math.cos(math.pi * t))
        lp = float(loss.detach())
        if pc['weight_ratio'] > 0 and lp > 0 and _sum_losses(losses) > 0:  # cap PLGJCL's share of the detection losses
            w = min(w, pc['weight_ratio'] * _sum_losses(losses) / lp)
        return {'loss_plgjcl': loss * w, 'plg_patches': torch.tensor(float(n_real), device=dev)}
