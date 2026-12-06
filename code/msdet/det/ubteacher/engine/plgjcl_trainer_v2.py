"""Unbiased Teacher + PLGJCL v2 (added; the method is described in plgjcl/det_v2.py).

The Unbiased Teacher step is the upstream one (as in PLGJCLTrainer with PLGJCL off); after the burn-in two terms
are added, with the weights / ramps / queues / hard negative mining of the current detection PLGJCL:
  * cross-sensor JEPA on the stages C3-C5 of each sensor: student on the unlabelled strong view, EMA teacher on
    the weak view (same geometry in Unbiased Teacher), weight PLGJCL.XS.WEIGHT with its ramp after the burn-in;
  * object-level class-Gaussian contrast on box-head RoI features: queries = student features of the ground-truth
    boxes of the labelled weak view; keys = teacher features of the same boxes, enqueued when the teacher
    classifies the box as its label; PLGJCL.V2.PSEUDO adds the confident pseudo-boxes of the unlabelled images
    (student strong view / teacher weak view).  Weight PLGJCL.WEIGHT, ramp, cosine fade, cap at
    PLGJCL.WEIGHT_RATIO of the detection losses.
During the burn-in the step is plain supervised Unbiased Teacher (the teacher that filters the keys is the
burn-in student copied at the end of the burn-in).  With PLGJCL.V2.ENABLED False this is Unbiased Teacher.
"""
import math

import torch
import torch.nn.functional as F

from detectron2.structures import Boxes

from ubteacher.engine.plgjcl_trainer import PLGJCLTrainer
import ubteacher.modeling.backbone_ms_v2  # noqa: F401  (registers build_two_sensor_resnet_fpn_backbone_ms)

from plgjcl import sigmoid_rampup
from plgjcl.dist import gather_varlen
from plgjcl.det_v2 import MultiScaleXS, clean_keys, ms_xs_loss, object_class_term, object_proj


def _roi(det, feats, boxes, detach_head=False):
    """Box-head RoI features [N, 1024] and class logits [N, C + 1] of the given boxes (one tensor per image).
    detach_head: the box head's weights are used without receiving gradient from this term (its layers are shared
    with box regression, which then stays trained by the detection losses only); the gradient still reaches the
    backbone / FPN features through the pooled RoI features."""
    rh = det.roi_heads
    x = rh.box_pooler([feats[f] for f in rh.box_in_features], [Boxes(b.to(feats[rh.box_in_features[0]].device)) for b in boxes])
    if detach_head:
        for m in rh.box_head:
            if isinstance(m, torch.nn.Linear):
                x = F.linear(x, m.weight.detach(), None if m.bias is None else m.bias.detach())
            elif isinstance(m, torch.nn.Conv2d):
                x = F.conv2d(x, m.weight.detach(), None if m.bias is None else m.bias.detach(), m.stride, m.padding)
            else:
                x = m(x)
        return x, None
    x = rh.box_head(x)
    scores, _ = rh.box_predictor(x)
    return x, scores


class PLGJCLv2Trainer(PLGJCLTrainer):
    def __init__(self, cfg):
        super().__init__(cfg)
        nb = int(cfg.PLGJCL.V2.SCALE_BUCKETS)
        self.plg_queues_s = None
        if cfg.PLGJCL.V2.ENABLED and nb > 1:  # one set of class queues per object scale (FPN level of the box)
            from plgjcl import ClassQueues
            pc = cfg.PLGJCL
            self.plg_queues_s = torch.nn.ModuleList(
                [ClassQueues(cfg.MODEL.ROI_HEADS.NUM_CLASSES, pc.PROJ_DIM, pc.QUEUE_LEN) for _ in range(nb)]
            ).to(self.model_teacher.device)
            self.checkpointer.add_checkpointable("plg_queues_s", self.plg_queues_s)

    def resume_or_load(self, resume=True):
        super().resume_or_load(resume)
        # started from a plain Unbiased Teacher checkpoint (tools/start_from_ut.py): its scheduler state has one base LR
        # per parameter of the plain detector; keep its iteration (closed-form schedule) and refresh the base LRs
        s = self.scheduler
        if len(getattr(s, "base_lrs", [])) != len(self.optimizer.param_groups):
            s.base_lrs = [g["initial_lr"] for g in self.optimizer.param_groups]
            for g, lr in zip(self.optimizer.param_groups, s.get_lr()):
                g["lr"] = lr
            s._last_lr = [g["lr"] for g in self.optimizer.param_groups]

    @classmethod
    def build_model(cls, cfg):
        model = super().build_model(cfg)
        if cfg.PLGJCL.V2.ENABLED:
            assert not cfg.PLGJCL.ENABLED and not cfg.PLGJCL.XS.ENABLED, "V2 replaces the patch / res5 terms"
            assert not cfg.SEMISUPNET.MIX_UNMIX
            bu = model.backbone.bottom_up
            assert hasattr(bu, "keep_all"), "PLGJCL.V2 needs MODEL.BACKBONE.NAME build_two_sensor_resnet_fpn_backbone_ms"
            chans = [bu.output_shape()[k].channels for k in ("res3", "res4", "res5")]
            xc = cfg.PLGJCL.XS
            model.xs_ms = MultiScaleXS(chans, xc.DIM, xc.HIDDEN).to(model.device)
            model.plg_obj = object_proj(model.roi_heads.box_head.output_shape.channels, cfg.PLGJCL.PROJ_HIDDEN,
                                        cfg.PLGJCL.PROJ_DIM).to(model.device)
            bu.keep_all = True
        return model

    def _micro_losses(self, data, burn):
        cfg, pc = self.cfg, self.cfg.PLGJCL
        if burn or not pc.V2.ENABLED:
            return super()._micro_losses(data, burn)
        student, teacher = self._student(), self.model_teacher
        label_data_q, label_data_k, unlabel_data_q, unlabel_data_k = data
        unlabel_data_q = self.remove_label(unlabel_data_q)
        unlabel_data_k = self.remove_label(unlabel_data_k)

        # ---- upstream Unbiased Teacher step (identical to PLGJCLTrainer with PLGJCL off)
        record_dict = {}
        with torch.no_grad():
            _, proposals_rpn_unsup_k, proposals_roih_unsup_k, _ = teacher(unlabel_data_k, branch="unsup_data_weak")
            t_stages = teacher.backbone.bottom_up.sensor_stages
        pseudo_roih, _ = self.process_pseudo_label(
            proposals_roih_unsup_k, cfg.SEMISUPNET.BBOX_THRESHOLD, "roih", "thresholding")
        unlabel_data_q = self.add_label(unlabel_data_q, pseudo_roih)
        unlabel_data_k = self.add_label(unlabel_data_k, pseudo_roih)
        record_all_label_data, _, _, _ = self.model(label_data_q + label_data_k, branch="supervised")
        record_dict.update(record_all_label_data)
        record_all_unlabel_data, _, _, _ = self.model(unlabel_data_q, branch="supervised")
        record_dict.update({k + "_pseudo": v for k, v in record_all_unlabel_data.items()})
        s_stages = student.backbone.bottom_up.sensor_stages
        loss_dict = {}
        for key in record_dict.keys():
            if key[:4] == "loss":
                if key == "loss_rpn_loc_pseudo" or key == "loss_box_reg_pseudo":
                    loss_dict[key] = record_dict[key] * 0
                elif key[-6:] == "pseudo":
                    loss_dict[key] = record_dict[key] * cfg.SEMISUPNET.UNSUP_LOSS_WEIGHT
                else:
                    loss_dict[key] = record_dict[key] * 1
        record_dict["bbox_num/pseudo"] = sum(len(p) for p in pseudo_roih) / max(len(pseudo_roih), 1)
        it_semi = self.iter - cfg.SEMISUPNET.BURN_UP_STEP
        det_sum = float(sum(v.detach() for v in loss_dict.values()))  # detection losses only (caps below)

        # ---- v2 component 1: cross-sensor JEPA on C3-C5
        xc = pc.XS
        sizes = [tuple(d["image"].shape[-2:]) for d in unlabel_data_q]
        loss_xs, xinfo = ms_xs_loss(student.xs_ms, teacher.xs_ms, s_stages, t_stages, sizes,
                                    xc.TAU, xc.CELLS_PER_IMAGE, xc.VAR_WEIGHT, self.plg_gen, tuple(pc.V2.XS_STAGE_WEIGHTS))
        w_xs = xc.WEIGHT * sigmoid_rampup(it_semi, xc.RAMPUP_ITERS)
        lx = float(loss_xs.detach())
        if xc.WEIGHT_RATIO > 0 and lx > 0 and math.isfinite(det_sum) and det_sum > 0:  # cap its share, as the class term
            w_xs = min(w_xs, xc.WEIGHT_RATIO * det_sum / lx)
        loss_dict["loss_xs"] = loss_xs * w_xs
        record_dict["loss_xs"] = loss_xs
        record_dict["xs/weight"] = w_xs
        record_dict.update({"xs/" + k: float(v) for k, v in xinfo.items()})

        # ---- v2 component 2: object-level class-Gaussian contrast
        C = cfg.MODEL.ROI_HEADS.NUM_CLASSES
        # (student input, teacher input, second teacher view for the key, boxes, labels); the two views of an image
        # share its geometry in Unbiased Teacher, so the same boxes apply to both
        groups = [(label_data_k, label_data_k, label_data_q, [d["instances"].gt_boxes.tensor for d in label_data_k],
                   [d["instances"].gt_classes for d in label_data_k])]
        if pc.V2.PSEUDO:
            groups.append((unlabel_data_q, unlabel_data_k, unlabel_data_q, [p.gt_boxes.tensor for p in pseudo_roih],
                           [p.gt_classes for p in pseudo_roih]))
        q_feats, q_labels, k_feats, k_labels, k_clean, fracs, areas = [], [], [], [], [], [], []
        for s_data, t_data, t2_data, boxes, labels in groups:
            lab = torch.cat(labels) if labels else torch.zeros(0, dtype=torch.long)
            if lab.numel() == 0:
                continue
            for d, b in zip(s_data, boxes):  # object size: box area / image area
                H, W = d["image"].shape[-2:]
                ar = ((b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0)).float().cpu()
                areas.append(ar)
                fracs.append(ar / float(H * W))
            s_img = student.preprocess_image(s_data)
            xs, _ = _roi(student, student.backbone(s_img.tensor), boxes, detach_head=pc.V2.DETACH_HEAD)
            q_feats.append(F.normalize(student.plg_obj(xs), dim=1))
            q_labels.append(lab.to(xs.device))
            with torch.no_grad():
                t_img = teacher.preprocess_image(t_data)
                xt, lt = _roi(teacher, teacher.backbone(t_img.tensor), boxes)
                kf = F.normalize(teacher.plg_obj(xt), dim=1)
                if pc.V2.KEY_VIEWS >= 2:  # key = mean over two augmented views (as in JCL)
                    xt2, _ = _roi(teacher, teacher.backbone(teacher.preprocess_image(t2_data).tensor), boxes)
                    kf = F.normalize(kf + F.normalize(teacher.plg_obj(xt2), dim=1), dim=1)
                k_feats.append(kf)
                k_labels.append(lab.to(xt.device))
                k_clean.append(clean_keys(lt, lab.to(xt.device), C))
        sa_info = {}
        if q_labels and pc.V2.SA:  # class-wise self-adaptive size thresholds (keep each class represented)
            ql, fr = torch.cat(q_labels), torch.cat(fracs).to(q_labels[0].device)
            self.plg_sa.update(gather_varlen(fr), gather_varlen(ql))
            m = self.plg_sa.qualify(fr, ql)
            sa_info = {"sa_qualified": float(m.float().mean()), "sa_gamma_mean": float(self.plg_sa.gamma.mean())}
            cat = lambda xs: [torch.cat(xs)[m.to(xs[0].device)]]  # noqa: E731
            q_feats, q_labels, k_feats, k_labels, k_clean, areas = (cat(q_feats), cat(q_labels), cat(k_feats),
                                                                    cat(k_labels), cat(k_clean), cat(areas))
        if q_labels and self.plg_queues_s is not None:  # scale-aware class term: contrast within each object scale
            q, ql, k, kl, kc = (torch.cat(q_feats), torch.cat(q_labels), torch.cat(k_feats), torch.cat(k_labels),
                                torch.cat(k_clean))
            lvl = torch.floor(4 + torch.log2(torch.cat(areas).clamp(min=1.0).sqrt() / 224.0)).clamp(2, 5) - 2
            bucket = lvl.clamp(max=len(self.plg_queues_s) - 1).long().to(q.device)  # 0 = P2 (small objects)
            loss_plg, n_tot, info = q.sum() * 0.0, 0, {}
            for bi, queues in enumerate(self.plg_queues_s):
                sel = bucket == bi
                if not bool(sel.any()):
                    continue
                lb, ib = object_class_term(self.plg_crit, queues, q[sel], ql[sel], k[sel], kl[sel], kc[sel], self.iter,
                                           self.max_iter, pc.HNM_ENABLED, self.plg_gen, pc.MAX_PATCHES, self.plg_gen_cpu)
                nq = int(sel.sum())
                loss_plg, n_tot = loss_plg + lb * nq, n_tot + nq
                info["obj_queries_s%d" % bi] = float(nq)
                info["obj_keys_s%d" % bi] = ib.get("obj_keys", 0.0)
            loss_plg = loss_plg / max(n_tot, 1)
        elif q_labels:
            loss_plg, info = object_class_term(
                self.plg_crit, self.plg_queues, torch.cat(q_feats), torch.cat(q_labels), torch.cat(k_feats),
                torch.cat(k_labels), torch.cat(k_clean), self.iter, self.max_iter, pc.HNM_ENABLED, self.plg_gen,
                pc.MAX_PATCHES, self.plg_gen_cpu)
        else:
            loss_plg, info = sum(v.sum() * 0.0 for v in loss_dict.values()), {}
        w = pc.WEIGHT * sigmoid_rampup(it_semi, pc.RAMPUP_ITERS)
        if pc.FADE_END > 0:  # cosine fade to 0 at FADE_END x MAX_ITER
            t = min(1.0, self.iter / max(1.0, pc.FADE_END * self.max_iter))
            w = w * 0.5 * (1.0 + math.cos(math.pi * t))
        lp = float(loss_plg.detach())
        if pc.WEIGHT_RATIO > 0 and lp > 0:  # cap PLGJCL's share of the loss
            if math.isfinite(det_sum) and det_sum > 0:
                w = min(w, pc.WEIGHT_RATIO * det_sum / lp)
        loss_dict["loss_plgjcl"] = loss_plg * w
        record_dict["plg/weight"] = w
        record_dict["loss_plgjcl"] = loss_dict["loss_plgjcl"]
        record_dict.update({"plg/" + k: float(v) for k, v in info.items() if isinstance(v, (int, float))})
        record_dict.update({"plg/" + k: v for k, v in sa_info.items()})
        return loss_dict, record_dict
