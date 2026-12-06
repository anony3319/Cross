"""Unbiased Teacher + the class-level contrast of CroSS for object detection.

Warm-up (= Unbiased Teacher's burn-in): supervised detection losses on labeled images
plus PLGJCL on patches cropped from ground-truth boxes (Q = P). The key encoder is an
EMA of the student during this phase.

Semi-supervised: Unbiased Teacher's losses (pseudo-boxes from the EMA teacher at
confidence 0.7; RPN cross-entropy + ROI focal loss on pseudo-labels) plus PLGJCL
on patches cropped from ground-truth boxes and teacher pseudo-boxes. Patches qualify by
a stochastic-approximation threshold on box area / image area (applied to
l x b), and negatives are hard-mined.
"""

import json
import math
import os
import sys
import time
from contextlib import nullcontext

import torch
from torch.nn.parallel import DistributedDataParallel

import detectron2.utils.comm as comm

from ubteacher.engine.trainer import UBTeacherTrainer

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from plgjcl import (ClassQueues, PLGJCLCriterion, ProjectionHead, SAThresholds,  # noqa: E402
                    cap_patches_balanced, extract_box_patches, make_key_views, sigmoid_rampup)
from plgjcl.dist import gather_varlen  # noqa: E402
from plgjcl.patches import select  # noqa: E402
from plgjcl.xs import xs_heads, xs_loss  # noqa: E402  (two sensors, added for M3FD)
from detectron2.data import build_detection_test_loader  # noqa: E402
from ubteacher.data.build import build_detection_semisup_train_loader_two_crops  # noqa: E402
from ubteacher.data.dataset_mapper_ms import TwoSensorTestMapper, TwoSensorTwoCropMapper  # noqa: E402
import ubteacher.modeling.backbone_ms  # noqa: E402,F401  (registers build_two_sensor_resnet_fpn_backbone)


class PLGJCLTrainer(UBTeacherTrainer):
    def __init__(self, cfg):
        super().__init__(cfg)
        pc = cfg.PLGJCL
        dev = self.model_teacher.device
        C = cfg.MODEL.ROI_HEADS.NUM_CLASSES
        self.plg_queues = ClassQueues(C, pc.PROJ_DIM, pc.QUEUE_LEN).to(dev)
        self.plg_sa = SAThresholds(C, pc.SA_TARGET, pc.SA_A0, pc.SA_POWER, "random", seed=pc.SEED).to(dev)
        self.plg_crit = PLGJCLCriterion(
            tau=pc.TAU, lambda_max=pc.LAMBDA_MAX, psi="auto" if pc.PSI <= 0 else pc.PSI,
            min_queue=pc.MIN_QUEUE, queue_len=pc.QUEUE_LEN, hnm_r=pc.HNM_R,
            hnm_shrink=pc.HNM_SHRINK, hnm_min_survivors=pc.HNM_MIN_SURVIVORS,
            hnm_discard=pc.HNM_DISCARD)
        seed = pc.SEED * 1000 + comm.get_rank()
        self.plg_gen = torch.Generator(device=dev).manual_seed(seed)
        self.plg_gen_cpu = torch.Generator().manual_seed(seed)
        # pixel statistics in [0, 1] units for the key-view colour jitter
        self.plg_mean = tuple(m / 255.0 for m in cfg.MODEL.PIXEL_MEAN)
        self.plg_std = tuple(s / 255.0 for s in cfg.MODEL.PIXEL_STD)
        self.plg_order = "bgr" if cfg.INPUT.FORMAT == "BGR" else "rgb"
        # queues and thresholds are saved and resumed with the model
        self.checkpointer.add_checkpointable("plg_queues", self.plg_queues)
        self.checkpointer.add_checkpointable("plg_sa", self.plg_sa)
        # mixed precision as in detectron2's AMPTrainer (fp16 autocast + GradScaler); the upstream
        # Unbiased Teacher step ignores SOLVER.AMP.ENABLED, this trainer honours it
        self.plg_amp = bool(cfg.SOLVER.AMP.ENABLED) and dev.type == "cuda"
        self.plg_scaler = torch.amp.GradScaler("cuda") if self.plg_amp else None

    @classmethod
    def build_model(cls, cfg):
        model = super().build_model(cfg)
        if cfg.PLGJCL.ENABLED:
            in_dim = model.backbone.bottom_up.output_shape()["res5"].channels
            model.plg_proj = ProjectionHead(in_dim, cfg.PLGJCL.PROJ_HIDDEN, cfg.PLGJCL.PROJ_DIM).to(model.device)
        if cfg.PLGJCL.XS.ENABLED:  # cross-sensor term (two sensors only)
            assert cfg.INPUT.TWO_SENSOR, "PLGJCL.XS needs INPUT.TWO_SENSOR True and the two-sensor backbone"
            xc = cfg.PLGJCL.XS
            in_dim = model.backbone.bottom_up.output_shape()["res5"].channels
            head, pred = xs_heads(in_dim, xc.DIM, xc.HIDDEN, xc.MODE)
            model.xs_head = head.to(model.device)
            if pred is not None:
                model.xs_pred = pred.to(model.device)
            model.backbone.bottom_up.keep_last = True
        return model

    @classmethod
    def build_train_loader(cls, cfg):
        if cfg.INPUT.TWO_SENSOR:
            return build_detection_semisup_train_loader_two_crops(cfg, TwoSensorTwoCropMapper(cfg, True))
        return super().build_train_loader(cfg)

    @classmethod
    def build_test_loader(cls, cfg, dataset_name):
        if cfg.INPUT.TWO_SENSOR:
            return build_detection_test_loader(cfg, dataset_name, mapper=TwoSensorTestMapper(cfg))
        return super().build_test_loader(cfg, dataset_name)

    # ------------------------------------------------------------------ cross-sensor term
    def _xs_step(self, s_feats, t_feats, image_sizes):
        """Cross-sensor JEPA / contrastive term on aligned res5 cells: student embedding of one sensor
        (strong view) against the EMA teacher's embedding of the other sensor (weak view, same geometry)."""
        xc = self.cfg.PLGJCL.XS
        student = self._student()
        sv, sa = s_feats
        tv, ta = t_feats
        sxs = {"zv": student.xs_head(sv), "za": student.xs_head(sa)}
        if xc.MODE == "jepa":
            sxs["pv"], sxs["pa"] = student.xs_pred(sxs["zv"]), student.xs_pred(sxs["za"])
        with torch.no_grad():
            txs = {"zv": self.model_teacher.xs_head(tv), "za": self.model_teacher.xs_head(ta)}
        B, _, h, w = sv.shape
        # cells inside each image (not padding)
        ok = torch.zeros(B, h, w, dtype=torch.bool, device=sv.device)
        for b, (ih, iw) in enumerate(image_sizes):
            ok[b, :max(1, -(-ih // 32)), :max(1, -(-iw // 32))] = True
        cls = torch.full((B, h, w), -1, dtype=torch.long, device=sv.device)
        return xs_loss(sxs, txs, cls, ok, xc.MODE, xc.TAU, xc.CELLS_PER_IMAGE, xc.VAR_WEIGHT, self.plg_gen)

    def train(self):
        """As upstream, plus the final teacher/student evaluation written to final_results.json
        (detectron2's JSON writer skips evaluations that run after the last periodic write)."""
        self.train_loop(self.start_iter, self.max_iter)
        if comm.is_main_process():
            res = {"iter": self.max_iter,
                   "teacher": getattr(self, "_last_eval_results_teacher", None),
                   "student": getattr(self, "_last_eval_results_student", None)}
            with open(os.path.join(self.cfg.OUTPUT_DIR, "final_results.json"), "w") as f:
                json.dump(res, f, indent=2, default=float)
            return res
        return None

    # ------------------------------------------------------------------ PLGJCL
    def _student(self):
        return self.model.module if isinstance(self.model, DistributedDataParallel) else self.model

    def _plgjcl_step(self, groups, use_sa, use_hnm):
        pc = self.cfg.PLGJCL
        student = self._student()
        dev = self.model_teacher.device
        parts = []
        for data, insts in groups:
            images = student.preprocess_image(data)
            parts.append(extract_box_patches(
                images.tensor, [i.gt_boxes.tensor for i in insts], [i.gt_classes for i in insts],
                images.image_sizes, pc.PATCH_SIZE))
        P = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        if use_sa:
            self.plg_sa.update(gather_varlen(P["fracs"]), gather_varlen(P["labels"]))
            P = select(P, self.plg_sa.qualify(P["fracs"], P["labels"]))
        P = select(P, cap_patches_balanced(P["labels"], pc.MAX_PATCHES, self.plg_gen_cpu))
        n_real = int(P["labels"].numel())
        if n_real == 0:  # all ranks must run the same forwards under DDP
            s = pc.PATCH_SIZE
            P = {"patches": torch.zeros(1, 6 if self.cfg.INPUT.TWO_SENSOR else 3, s, s, device=dev), "masks": torch.ones(1, 1, s, s, device=dev),
                 "labels": torch.zeros(1, dtype=torch.long, device=dev)}

        with torch.no_grad():
            views, vmasks = make_key_views(P["patches"], P["masks"], pc.N_KEY_VIEWS, self.plg_mean,
                                           self.plg_std, self.plg_gen, channel_order=self.plg_order)
            k = self.model_teacher(views, branch="embed").float()
            k = k.view(pc.N_KEY_VIEWS, -1, k.shape[-1]).mean(0)
            self.plg_queues.enqueue(gather_varlen(k[:n_real]), gather_varlen(P["labels"][:n_real]))

        q = self.model(P["patches"], branch="embed")
        loss, info = self.plg_crit(q, P["labels"], self.plg_queues, self.iter, self.max_iter,
                                   use_hnm, self.plg_gen)
        if n_real == 0:
            loss = loss * 0.0
        info["plg_n_patches"] = n_real
        return loss, info

    # ------------------------------------------------------------------ training step
    def _micro_losses(self, data, burn):
        """Weighted losses and logged values of one micro-batch (upstream logic + PLGJCL)."""
        cfg, pc = self.cfg, self.cfg.PLGJCL
        # label_strong, label_weak, unlabeled_strong, unlabeled_weak
        label_data_q, label_data_k, unlabel_data_q, unlabel_data_k = data
        unlabel_data_q = self.remove_label(unlabel_data_q)
        unlabel_data_k = self.remove_label(unlabel_data_k)

        if burn:
            record_dict, _, _, _ = self.model(label_data_q + label_data_k, branch="supervised")
            loss_dict = {k: v for k, v in record_dict.items() if k[:4] == "loss"}
            groups = [(label_data_k, [d["instances"] for d in label_data_k])]
        else:
            record_dict = {}
            with torch.no_grad():
                _, proposals_rpn_unsup_k, proposals_roih_unsup_k, _ = self.model_teacher(
                    unlabel_data_k, branch="unsup_data_weak")
                xs_t = self.model_teacher.backbone.bottom_up.last if pc.XS.ENABLED else None
            pseudo_roih, _ = self.process_pseudo_label(
                proposals_roih_unsup_k, cfg.SEMISUPNET.BBOX_THRESHOLD, "roih", "thresholding")
            unlabel_data_q = self.add_label(unlabel_data_q, pseudo_roih)
            unlabel_data_k = self.add_label(unlabel_data_k, pseudo_roih)

            record_all_label_data, _, _, _ = self.model(label_data_q + label_data_k, branch="supervised")
            record_dict.update(record_all_label_data)
            if cfg.SEMISUPNET.MIX_UNMIX:
                record_all_unlabel_data, _, _, _ = self.model(
                    unlabel_data_q, branch="supervised_mix_unmix",
                    nt=cfg.SEMISUPNET.NT, ng=cfg.SEMISUPNET.NG)
            else:
                record_all_unlabel_data, _, _, _ = self.model(unlabel_data_q, branch="supervised")
            record_dict.update({k + "_pseudo": v for k, v in record_all_unlabel_data.items()})
            xs_s = self._student().backbone.bottom_up.last if pc.XS.ENABLED else None

            loss_dict = {}
            for key in record_dict.keys():
                if key[:4] == "loss":
                    if key == "loss_rpn_loc_pseudo" or key == "loss_box_reg_pseudo":
                        loss_dict[key] = record_dict[key] * 0  # no pseudo box regression
                    elif key[-6:] == "pseudo":
                        loss_dict[key] = record_dict[key] * cfg.SEMISUPNET.UNSUP_LOSS_WEIGHT
                    else:
                        loss_dict[key] = record_dict[key] * 1
            groups = [(label_data_k, [d["instances"] for d in label_data_k])]
            if not pc.CLEAN:  # PLGJCL-clean: pseudo-boxes train the detector (as in Unbiased Teacher) but are not contrasted
                groups.append((unlabel_data_k, pseudo_roih))
            record_dict["bbox_num/pseudo"] = sum(len(p) for p in pseudo_roih) / max(len(pseudo_roih), 1)
            if pc.XS.ENABLED:  # cross-sensor term on the unlabelled pair (student strong, teacher weak)
                sizes = [tuple(d["image"].shape[-2:]) for d in unlabel_data_q]
                loss_xs, xinfo = self._xs_step(xs_s, xs_t, sizes)
                w_xs = pc.XS.WEIGHT * sigmoid_rampup(self.iter - cfg.SEMISUPNET.BURN_UP_STEP, pc.XS.RAMPUP_ITERS)
                loss_dict["loss_xs"] = loss_xs * w_xs
                record_dict["loss_xs"] = loss_xs
                record_dict["xs/weight"] = w_xs
                record_dict.update({"xs/" + k: float(v) for k, v in xinfo.items()})

        if pc.ENABLED:
            loss_plg, info = self._plgjcl_step(
                groups, use_sa=(not burn) and pc.SA_ENABLED, use_hnm=(not burn) and pc.HNM_ENABLED)
            w = pc.WEIGHT * sigmoid_rampup(self.iter, pc.RAMPUP_ITERS)
            if pc.FADE_END > 0:  # cosine fade to 0 at FADE_END x MAX_ITER
                t = min(1.0, self.iter / max(1.0, pc.FADE_END * self.max_iter))
                w = w * 0.5 * (1.0 + math.cos(math.pi * t))
            if pc.WEIGHT_RATIO > 0 and float(loss_plg.detach()) > 0:  # cap PLGJCL's share of the loss
                det = float(sum(v.detach() for v in loss_dict.values())) if loss_dict else 0.0
                w = min(w, pc.WEIGHT_RATIO * det / float(loss_plg.detach()))
            loss_dict["loss_plgjcl"] = loss_plg * w
            record_dict["plg/weight"] = w
            record_dict["loss_plgjcl"] = loss_dict["loss_plgjcl"]
            record_dict.update({"plg/" + k: float(v) for k, v in info.items()})
        return loss_dict, record_dict

    def run_step_full_semisup(self):
        self._trainer.iter = self.iter
        assert self.model.training, "[PLGJCLTrainer] model was changed to eval mode!"
        cfg, pc = self.cfg, self.cfg.PLGJCL
        burn = self.iter < cfg.SEMISUPNET.BURN_UP_STEP

        # teacher update once per optimizer step, before the forward passes (as upstream)
        if burn:
            if pc.ENABLED:
                # the key encoder starts from the (ImageNet-initialised) student and follows it by EMA
                self._update_teacher_model(keep_rate=0.0 if self.iter == 0 else pc.KEY_EMA_DURING_BURNIN)
        elif self.iter == cfg.SEMISUPNET.BURN_UP_STEP:
            self._update_teacher_model(keep_rate=0.00)
        elif (self.iter - cfg.SEMISUPNET.BURN_UP_STEP) % cfg.SEMISUPNET.TEACHER_UPDATE_ITER == 0:
            keep = cfg.SEMISUPNET.EMA_KEEP_RATE
            if self.iter < cfg.SEMISUPNET.DYNAMIC_EMA:  # MUM's linear EMA ramp from 0.5
                keep = (keep - 0.5) / cfg.SEMISUPNET.DYNAMIC_EMA * self.iter + 0.5
            self._update_teacher_model(keep_rate=keep)

        accum = max(1, int(cfg.SOLVER.ACCUM_STEPS))
        self.optimizer.zero_grad()
        logged, data_time = {}, 0.0
        for a in range(accum):
            start = time.perf_counter()
            data = next(self._trainer._data_loader_iter)
            data_time += time.perf_counter() - start
            last = a == accum - 1
            sync = (self.model.no_sync() if isinstance(self.model, DistributedDataParallel) and not last
                    else nullcontext())
            with sync:
                with torch.autocast("cuda", dtype=torch.float16) if self.plg_amp else nullcontext():
                    loss_dict, record_dict = self._micro_losses(data, burn)
                losses = sum(loss_dict.values()) / accum
                if self.plg_scaler is not None:
                    self.plg_scaler.scale(losses).backward()
                else:
                    losses.backward()
            for k, v in record_dict.items():
                logged.setdefault(k, []).append(float(v.detach()) if isinstance(v, torch.Tensor) else float(v))

        metrics_dict = {k: sum(v) / len(v) for k, v in logged.items()}
        metrics_dict["data_time"] = data_time
        self._write_metrics(metrics_dict)  # as upstream: logs the unweighted losses

        if self.plg_scaler is not None:
            self.plg_scaler.step(self.optimizer)
            self.plg_scaler.update()
        else:
            # numerical safeguard (every run, baseline included): a step whose gradients are not finite is
            # skipped, as AMP's GradScaler did before the switch to fp32; it never triggers in a healthy run
            from detectron2.utils.events import get_event_storage
            grads = [p.grad.detach() for p in self.model.parameters() if p.grad is not None]
            gnorm = torch.norm(torch.stack([g.float().norm() for g in grads])) if grads else torch.zeros(())
            storage = get_event_storage()
            storage.put_scalar("grad_norm", float(gnorm))
            if not bool(torch.isfinite(gnorm)):
                self.plg_skipped = getattr(self, "plg_skipped", 0) + 1
                storage.put_scalar("skipped_steps", float(self.plg_skipped))
                self.optimizer.zero_grad()
                return
            clip = float(self.cfg.SOLVER.SPIKE_CLIP_NORM)
            if clip > 0 and float(gnorm) > clip:  # a gradient spike (healthy norms here are about 2-7): scale it back
                for g in grads:
                    g.mul_(clip / float(gnorm))
                self.plg_clipped = getattr(self, "plg_clipped", 0) + 1
                storage.put_scalar("clipped_steps", float(self.plg_clipped))
            self.optimizer.step()
