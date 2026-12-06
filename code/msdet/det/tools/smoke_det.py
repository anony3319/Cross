#!/usr/bin/env python3
"""CPU smoke test of the detection pipeline on synthetic boxes (no VOC needed).
Runs a few burn-in (warm-up) and semi-supervised iterations, a checkpoint and an evaluation."""

import argparse
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from detectron2.config import get_cfg  # noqa: E402
from detectron2.data import DatasetCatalog, MetadataCatalog  # noqa: E402
from detectron2.structures import BoxMode  # noqa: E402

from ubteacher import add_ubteacher_config  # noqa: E402
import ubteacher.data.datasets.builtin  # noqa: E402,F401
from ubteacher.modeling.meta_arch.rcnn import TwoStagePseudoLabGeneralizedRCNN  # noqa: E402,F401
from ubteacher.modeling.proposal_generator.rpn import PseudoLabRPN  # noqa: E402,F401
from ubteacher.modeling.roi_heads.roi_heads import StandardROIHeadsPseudoLab  # noqa: E402,F401
from ubteacher.engine.plgjcl_trainer import PLGJCLTrainer  # noqa: E402

CLASSES = ["c%d" % i for i in range(20)]


def make_split(root, name, n, seed):
    rng = np.random.default_rng(seed)
    os.makedirs(root, exist_ok=True)
    out = []
    for i in range(n):
        h, w = 160, 200
        img = rng.normal(110, 15, (h, w, 3))
        anns = []
        for _ in range(int(rng.integers(1, 4))):
            c = int(rng.integers(0, 20))
            x0, y0 = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 40))
            x1, y1 = x0 + int(rng.integers(20, 40)), y0 + int(rng.integers(20, 40))
            img[y0:y1, x0:x1] = [(c * 37) % 255, (c * 91) % 255, (c * 53) % 255]
            anns.append({"bbox": [x0, y0, x1, y1], "bbox_mode": BoxMode.XYXY_ABS, "category_id": c, "iscrowd": 0})
        fn = os.path.join(root, "%s_%03d.jpg" % (name, i))
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(fn)
        out.append({"file_name": fn, "image_id": i, "height": h, "width": w, "annotations": anns})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/tmp/plgjcl_smoke_det")
    p.add_argument("--iters", type=int, default=8)
    p.add_argument("--burn", type=int, default=4)
    p.add_argument("--thresh", type=float, default=0.05)
    p.add_argument("--no-plg", action="store_true", help="PLGJCL off: the Unbiased Teacher baseline path")
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--mum", action="store_true", help="MUM mix/unmix on (groups of 2 in the smoke test)")
    a = p.parse_args()
    for name, n, seed in (("syn_l", 8, 0), ("syn_u", 8, 1), ("syn_test", 4, 2)):
        dicts = make_split(os.path.join(a.out, "images"), name, n, seed)
        DatasetCatalog.register(name, lambda d=dicts: d)
        MetadataCatalog.get(name).set(thing_classes=CLASSES, evaluator_type="coco")

    cfg = get_cfg()
    add_ubteacher_config(cfg)
    cfg.merge_from_file(os.path.join(HERE, "configs/voc/voc07_voc12_plgjcl.yaml"))
    cfg.merge_from_list([
        "MODEL.DEVICE", "cpu", "MODEL.WEIGHTS", "",
        "DATASETS.TRAIN_LABEL", ("syn_l",), "DATASETS.TRAIN_UNLABEL", ("syn_u",),
        "DATASETS.TRAIN", ("syn_l",), "DATASETS.TEST", ("syn_test",),
        "INPUT.MIN_SIZE_TRAIN", (128,), "INPUT.MAX_SIZE_TRAIN", 200,
        "INPUT.MIN_SIZE_TEST", 128, "INPUT.MAX_SIZE_TEST", 200,
        "SOLVER.MAX_ITER", a.iters, "SOLVER.STEPS", (1000,), "SOLVER.BASE_LR", 0.001,
        "SOLVER.IMG_PER_BATCH_LABEL", 2, "SOLVER.IMG_PER_BATCH_UNLABEL", 2,
        "SOLVER.CHECKPOINT_PERIOD", a.iters, "TEST.EVAL_PERIOD", a.iters,
        "SEMISUPNET.BURN_UP_STEP", a.burn, "SEMISUPNET.BBOX_THRESHOLD", a.thresh,
        # random-init FrozenBN is an identity and activations explode without ImageNet weights
        "MODEL.RESNETS.NORM", "GN",
        "DATALOADER.NUM_WORKERS", 0,
        "PLGJCL.MIN_QUEUE", 2, "PLGJCL.QUEUE_LEN", 32, "PLGJCL.PATCH_SIZE", 32,
        "OUTPUT_DIR", os.path.join(a.out, "output"),
    ])
    if a.no_plg:
        cfg.merge_from_list(["PLGJCL.ENABLED", False])
    cfg.merge_from_list(["SOLVER.ACCUM_STEPS", a.accum, "SEMISUPNET.MIX_UNMIX", a.mum,
                         "SEMISUPNET.NG", 2, "SEMISUPNET.DYNAMIC_EMA", 0, "PLGJCL.RAMPUP_ITERS", 2])
    cfg.freeze()
    trainer = PLGJCLTrainer(cfg)
    trainer.resume_or_load(resume=False)
    trainer.train()
    hist = trainer.storage.histories()
    for k in ("loss_cls", "loss_plgjcl", "loss_cls_pseudo", "bbox_num/pseudo", "plg/plg_n_patches",
              "plg/plg_used", "plg/hnm_mined_frac"):
        if k in hist:
            print("HIST", k, [round(v, 3) for v, _ in hist[k].values()])
    print("SMOKE_EVAL_TEACHER", getattr(trainer, "_last_eval_results_teacher", None))
    print("queue counts", trainer.plg_queues.count.tolist())
    print("Gamma_c", [round(g, 2) for g in trainer.plg_sa.gamma.tolist()])


if __name__ == "__main__":
    main()
