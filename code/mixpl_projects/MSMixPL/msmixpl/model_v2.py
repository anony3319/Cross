"""MixPL + PLGJCL for detection, v2 (see plgjcl/det_v2.py for the method).

TwoSensorResNetMS   TwoSensorResNet that also keeps every stage of each sensor (identical weights and output).
MSMixPLv2           MSMixPL with PLGJCL v2 instead of the patch / res5 version:
                      * cross-sensor JEPA on the trainable backbone stages C3-C5 of the pseudo-Mixup student batch (the batch
                        the patch version also used), EMA teacher on the same images;
                      * object-level class-Gaussian contrast on box-head RoI features (labelled GT boxes, keys
                        filtered by the teacher; variant 'pseudo' adds confident pseudo-boxes).
                    Weights, ramps, temperature, queues and hard negative mining are those of the current
                    detection PLGJCL (semi_train_cfg.plg).  With plg.v2 off it is the official MixPL.
"""
import torch
import torch.nn.functional as F

from mmdet.models.backbones import ResNet
from mmdet.models.utils import filter_gt_instances
from mmdet.registry import MODELS
from mmdet.structures.bbox import bbox2roi

from plgjcl import ClassQueues, PLGJCLCriterion, sigmoid_rampup
from plgjcl.det_v2 import MultiScaleXS, clean_keys, ms_xs_loss, object_class_term, object_proj

from .model import MSMixPL, TwoSensorResNet, _sum_losses


@MODELS.register_module()
class TwoSensorResNetMS(TwoSensorResNet):
    """Same weights and output as TwoSensorResNet; with keep_all it also keeps each sensor's stage maps."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.keep_all = False
        self.sensor_stages = None

    def forward(self, x):
        n = x.shape[0]
        outs = ResNet.forward(self, torch.cat([x[:, :3], x[:, 3:6]], 0))
        if self.keep_all:
            self.sensor_stages = [(o[:n], o[n:]) for o in outs]
        return tuple(f(torch.cat([o[:n], o[n:]], 1)) for f, o in zip(self.fuse, outs))


def _boxes(ds):
    b = ds.gt_instances.bboxes
    return b.tensor if hasattr(b, 'tensor') else b


@MODELS.register_module()
class MSMixPLv2(MSMixPL):
    def __init__(self, detector, semi_train_cfg=None, semi_test_cfg=None, data_preprocessor=None, init_cfg=None):
        super().__init__(detector=detector, semi_train_cfg=semi_train_cfg, semi_test_cfg=semi_test_cfg,
                         data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        pc = self.pc
        self.v2 = bool(pc.get('v2', False))
        self.v2_pseudo = bool(pc.get('v2_pseudo', False))
        assert not (self.v2 and (self.plg_on or self.xs_on)), 'v2 replaces the patch / res5 PLGJCL: turn those off'
        if not self.v2:
            return
        bb = self.student.backbone
        chans = [bb.base_channels * bb.block.expansion * 2 ** i for i in bb.out_indices][1:]  # C3-C5 (C2 frozen)
        fc = self.student.roi_head.bbox_head.fc_out_channels
        for m in (self.student, self.teacher):
            m.xs_ms = MultiScaleXS(chans, pc['xs_dim'], pc['xs_hidden'])
            m.plg_obj = object_proj(fc, pc['proj_hidden'], pc['proj_dim'])
            m.backbone.keep_all = True
        self.teacher.xs_ms.load_state_dict(self.student.xs_ms.state_dict())
        self.teacher.plg_obj.load_state_dict(self.student.plg_obj.state_dict())
        self.num_classes = self.student.roi_head.bbox_head.num_classes
        self.plg_queues = ClassQueues(self.num_classes, pc['proj_dim'], pc['queue_len'])
        self.plg_crit = PLGJCLCriterion(
            tau=pc['tau'], lambda_max=pc['lambda_max'], psi='auto', min_queue=pc['min_queue'],
            queue_len=pc['queue_len'], hnm_r=pc['hnm_r'], hnm_shrink=pc['hnm_shrink'],
            hnm_min_survivors=pc['hnm_min_survivors'], hnm_discard=pc['hnm_discard'])
        self.freeze(self.teacher)
        # the parent's loss calls _xs_term / _plgjcl_term when these are on; here they run the v2 terms
        self.xs_on = self.plg_on = True
        self._mb = None
        self._origin_pseudo = None

    # ------------------------------------------------------------------ hooks into the official MixPL loss
    def loss(self, multi_batch_inputs, multi_batch_data_samples):
        if self.v2:
            self._mb = (multi_batch_inputs, multi_batch_data_samples)
        losses = super().loss(multi_batch_inputs, multi_batch_data_samples)
        if self.v2:  # cap each PLGJCL term at a fraction of the detection losses (as in the UT runs)
            det = _sum_losses({k: v for k, v in losses.items() if k not in ('loss_xs', 'loss_plgjcl')})
            for k, r in (('loss_xs', float(self.pc.get('xs_weight_ratio', 0.0))),
                         ('loss_plgjcl', float(self.pc.get('weight_ratio', 0.0)))):
                if k in losses and r > 0 and det > 0:
                    v = float(losses[k].detach())
                    if v > r * det:
                        losses[k] = losses[k] * (r * det / v)
        return losses

    def _started(self, it):  # PLGJCL starts after the warm-up (as after the burn-in in Unbiased Teacher)
        return it >= int(self.pc.get('v2_start', 0))

    def get_pseudo_instances(self, batch_inputs, batch_data_samples):
        res = super().get_pseudo_instances(batch_inputs, batch_data_samples)
        if self.v2:
            self._origin_pseudo = res[0]
        return res

    def _sync_teacher_buffers(self):  # BN statistics of the training-only heads (the EMA hook skips buffers)
        for ms, mt in ((self.student.xs_ms, self.teacher.xs_ms),):
            for bs, bt in zip(ms.buffers(), mt.buffers()):
                bt.copy_(bs)

    # ------------------------------------------------------------------ component 1: multi-scale cross-sensor JEPA
    def _xs_term(self, inputs, data_samples, it):
        pc = self.pc
        if not self._started(it):
            return {'loss_xs': inputs.sum() * 0.0}
        s_stages = self.student.backbone.sensor_stages[1:]  # C3-C5 of the student forward of the pseudo-Mixup loss
        with torch.no_grad():
            self._sync_teacher_buffers()
            self.teacher.backbone(inputs)
            t_stages = self.teacher.backbone.sensor_stages[1:]
        sizes = [tuple(int(v) for v in ds.img_shape) for ds in data_samples]
        loss, info = ms_xs_loss(self.student.xs_ms, self.teacher.xs_ms, s_stages, t_stages, sizes,
                                pc['xs_tau'], pc['xs_cells'], pc['xs_var_weight'], self._generator(inputs.device),
                                tuple(pc.get('xs_stage_weights', (1.0, 1.0, 1.0))))
        wgt = pc['xs_weight'] * sigmoid_rampup(it, pc['xs_rampup'])
        out = {'loss_xs': loss * wgt}
        out.update({k: torch.tensor(v, device=inputs.device) for k, v in info.items()})
        return out

    # ------------------------------------------------------------------ component 2: object-level class contrast
    def _roi(self, det, feats, boxes_list):
        """Box-head RoI features [N, 1024] and class logits [N, C + 1] of the given boxes."""
        rois = bbox2roi(boxes_list)
        ext = det.roi_head.bbox_roi_extractor
        x = ext(feats[:ext.num_inputs], rois)
        bh = det.roi_head.bbox_head
        x = x.flatten(1)
        for fc in bh.shared_fcs:
            x = bh.relu(fc(x))
        return x, bh.fc_cls(x)

    def _plgjcl_term(self, inputs, data_samples, it, losses):
        pc = self.pc
        if not self._started(it):
            self._mb = self._origin_pseudo = None
            return {'loss_plgjcl': inputs.sum() * 0.0}
        dev = inputs.device
        warm = it < pc['burn_iters']
        # labelled images: ground-truth boxes
        gt_boxes = [_boxes(ds) for ds in data_samples]
        gt_labels = torch.cat([ds.gt_instances.labels for ds in data_samples]) if gt_boxes else \
            torch.zeros(0, dtype=torch.long, device=dev)
        q_feats, q_labels, k_feats, k_labels, k_clean = [], [], [], [], []
        if gt_labels.numel():
            xs, _ = self._roi(self.student, self.student.extract_feat(inputs), gt_boxes)
            q_feats.append(F.normalize(self.student.plg_obj(xs), dim=1))
            q_labels.append(gt_labels)
            with torch.no_grad():
                xt, lt = self._roi(self.teacher, self.teacher.extract_feat(inputs), gt_boxes)
                k_feats.append(F.normalize(self.teacher.plg_obj(xt), dim=1))
                k_labels.append(gt_labels)
                k_clean.append(clean_keys(lt, gt_labels, self.num_classes))
        # variant 'pseudo': confident teacher pseudo-boxes of the unlabelled images
        if self.v2_pseudo and self._mb is not None and self._origin_pseudo is not None:
            mbi, mbs = self._mb
            thr = self.semi_train_cfg.cls_pseudo_thr
            t_ds, s_ds = self._origin_pseudo, mbs['unsup_student']
            tb, sb, pl = [], [], []
            for td, sd in zip(t_ds, s_ds):
                keep = td.gt_instances.scores >= thr
                bs = _boxes(sd)
                if bs.shape[0] == keep.shape[0]:  # projected student boxes, same order
                    keep = keep & ((bs[:, 2] - bs[:, 0]) >= 1) & ((bs[:, 3] - bs[:, 1]) >= 1)
                    sb.append(bs[keep])
                else:
                    keep = keep & False
                    sb.append(bs[:0])
                tb.append(_boxes(td)[keep])
                pl.append(td.gt_instances.labels[keep])
            plabels = torch.cat(pl) if pl else torch.zeros(0, dtype=torch.long, device=dev)
            if plabels.numel():
                xs, _ = self._roi(self.student, self.student.extract_feat(mbi['unsup_student']), sb)
                q_feats.append(F.normalize(self.student.plg_obj(xs), dim=1))
                q_labels.append(plabels)
                with torch.no_grad():
                    xt, lt = self._roi(self.teacher, self.teacher.extract_feat(mbi['unsup_teacher']), tb)
                    k_feats.append(F.normalize(self.teacher.plg_obj(xt), dim=1))
                    k_labels.append(plabels)
                    k_clean.append(clean_keys(lt, plabels, self.num_classes))
        self._mb = self._origin_pseudo = None
        if not q_labels:
            return {'loss_plgjcl': inputs.sum() * 0.0}
        q, ql = torch.cat(q_feats), torch.cat(q_labels)
        k, kl, kc = torch.cat(k_feats), torch.cat(k_labels), torch.cat(k_clean)
        cap_gen = torch.Generator().manual_seed(int(pc.get('seed', 0)) * 100003 + it)
        loss, info = object_class_term(self.plg_crit, self.plg_queues, q, ql, k, kl, kc, it, int(pc['max_iters']),
                                       (not warm) and pc['hnm'], self._generator(dev), pc['max_patches'], cap_gen)
        w = pc['weight'] * sigmoid_rampup(it, pc['rampup'])
        if pc['fade_end'] > 0:
            import math
            t = min(1.0, it / max(1.0, pc['fade_end'] * pc['max_iters']))
            w = w * 0.5 * (1.0 + math.cos(math.pi * t))
        lp = float(loss.detach())
        if pc['weight_ratio'] > 0 and lp > 0 and _sum_losses(losses) > 0:
            w = min(w, pc['weight_ratio'] * _sum_losses(losses) / lp)
        out = {'loss_plgjcl': loss * w}
        out.update({'plg_' + k: torch.tensor(float(v), device=dev) for k, v in info.items()
                    if isinstance(v, (int, float))})
        return out
