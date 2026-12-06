#!/usr/bin/env python3
"""Login-node check of the M3FD detection setup (CPU, about 1 minute, no training).
Checks: detectron2 / plgjcl import, the split files and that every visible + infrared file exists, the
two-sensor mappers on real images (shapes, boxes), the model with the R-50 weights (fusion layers new,
everything else loaded), and one forward pass.
usage (inside det/):  M3FD_ROOT=... R50=... python tools/check_m3fd.py
"""
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import torch  # noqa: E402
import detectron2  # noqa: E402
from detectron2.config import get_cfg  # noqa: E402
from detectron2.checkpoint import DetectionCheckpointer  # noqa: E402
from detectron2.data import DatasetCatalog  # noqa: E402

from ubteacher import add_ubteacher_config  # noqa: E402
import ubteacher.data.datasets.builtin  # noqa: E402,F401
from ubteacher.modeling.meta_arch.rcnn import TwoStagePseudoLabGeneralizedRCNN  # noqa: E402,F401
from ubteacher.modeling.proposal_generator.rpn import PseudoLabRPN  # noqa: E402,F401
from ubteacher.modeling.roi_heads.roi_heads import StandardROIHeadsPseudoLab  # noqa: E402,F401
from ubteacher.engine.plgjcl_trainer import PLGJCLTrainer  # noqa: E402
from ubteacher.data.dataset_mapper_ms import TwoSensorTestMapper, TwoSensorTwoCropMapper  # noqa: E402


def main():
    try:
        from detectron2 import _C  # noqa: F401
        c = "compiled ops found"
    except ImportError:
        c = "pure Python (no compiled ops; fine for Faster R-CNN, COCO evaluation uses pycocotools)"
    print("torch %s, detectron2 %s from %s: %s" % (torch.__version__, detectron2.__version__,
                                                   os.path.dirname(detectron2.__file__), c))
    root = os.environ["M3FD_ROOT"]
    names = [n for n in DatasetCatalog.list() if n.startswith("m3fd_")]
    print("registered: %s" % " ".join(sorted(names)))
    for need in ("m3fd_val", "m3fd_test", "m3fd_l_p10_s0", "m3fd_u_p10_s0"):
        assert need in names, "%s not registered: check M3FD_ROOT / M3FD_SEMI" % need
    for n in sorted(names):
        d = DatasetCatalog.get(n)
        miss = sum(not os.path.exists(x["file_name"]) or not os.path.exists(x["aux_file_name"]) for x in d)
        nb = sum(len(x.get("annotations", [])) for x in d)
        print("  %-16s %5d images, %6d boxes, missing files: %d" % (n, len(d), nb, miss))
        assert miss == 0, "missing image files in %s" % n

    cfg = get_cfg()
    add_ubteacher_config(cfg)
    cfg.merge_from_file(os.path.join(HERE, "configs/m3fd/m3fd_plgjcl.yaml"))
    cfg.MODEL.DEVICE = "cpu"
    cfg.MODEL.WEIGHTS = os.environ["R50"]
    lab = DatasetCatalog.get("m3fd_l_p10_s0")
    q, k = TwoSensorTwoCropMapper(cfg, True)(lab[0])
    print("train mapper: strong %s %s, weak %s, %d boxes" % (tuple(q["image"].shape), q["image"].dtype,
                                                             tuple(k["image"].shape), len(q["instances"])))
    t = TwoSensorTestMapper(cfg)(DatasetCatalog.get("m3fd_test")[0])
    print("test mapper: %s" % (tuple(t["image"].shape),))
    model = PLGJCLTrainer.build_model(cfg)
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
    model.eval()
    with torch.no_grad():
        out = model([t])
    print("forward OK: %d boxes from the untrained heads; backbone input channels = %d"
          % (len(out[0]["instances"]), len(cfg.MODEL.PIXEL_MEAN)))
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
