"""Sensor-corruption robustness of finished M3FD detectors (added; evaluation only, no training).

Evaluates the EMA teacher of each checkpoint on the M3FD test set, once clean and once per corruption of one sensor
(channels 0-2 = visible, 3-5 = infrared).  The corruptions model sensor failure / degradation at test time:
  vis_black / ir_black   the sensor's frames are black (failed / disconnected sensor)
  vis_noise / ir_noise   additive Gaussian noise, sigma 30 grey levels (noisy sensor)
  vis_dark               visible frames darkened to 25 % (night / under-exposure)
  vis_fog                visible frames blended 60 % toward light grey (fog / haze)
Every model sees exactly the same corrupted images (fixed seed per image).  Results are written after every
evaluation, so a stopped run keeps what it finished.  "clean" must reproduce the run's recorded test AP / AP50.

usage (inside msdet/det, env ltp, a GPU node):
  python tools/eval_robust.py --out robust_s0.json --split p10_s0 \
      UT=output/m3fd_base_p10_s0/model_final.pth PLGJCL=output/m3fd_v2pseudo_full_p10_s0/model_final.pth
"""
import argparse
import json
import os
import sys
import zlib

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from detectron2.config import get_cfg  # noqa: E402
from detectron2.evaluation import COCOEvaluator, inference_on_dataset  # noqa: E402

from ubteacher import add_ubteacher_config  # noqa: E402
import ubteacher.data.datasets.builtin  # noqa: E402,F401
from ubteacher.modeling.meta_arch.rcnn import TwoStagePseudoLabGeneralizedRCNN  # noqa: E402,F401
from ubteacher.modeling.proposal_generator.rpn import PseudoLabRPN  # noqa: E402,F401
from ubteacher.modeling.roi_heads.roi_heads import StandardROIHeadsPseudoLab  # noqa: E402,F401
from ubteacher.engine.plgjcl_trainer import PLGJCLTrainer  # noqa: E402


def _noise(x, sigma, key):
    g = torch.Generator().manual_seed(key)
    return x + torch.randn(x.shape, generator=g) * sigma


CORR = {
    "clean": lambda x, k: x,
    "vis_black": lambda x, k: torch.cat([torch.zeros_like(x[:3]), x[3:]]),
    "ir_black": lambda x, k: torch.cat([x[:3], torch.zeros_like(x[3:])]),
    "vis_noise": lambda x, k: torch.cat([_noise(x[:3], 30.0, k), x[3:]]),
    "ir_noise": lambda x, k: torch.cat([x[:3], _noise(x[3:], 30.0, k)]),
    "vis_dark": lambda x, k: torch.cat([x[:3] * 0.25, x[3:]]),
    "vis_fog": lambda x, k: torch.cat([x[:3] * 0.4 + 0.6 * 200.0, x[3:]]),
}


class Corrupt(torch.nn.Module):
    def __init__(self, model, fn):
        super().__init__()
        self.model, self.fn = model, fn

    def forward(self, batched):
        out = []
        for d in batched:
            img = d["image"]
            key = zlib.crc32(str(d.get("file_name", d.get("image_id", ""))).encode())
            x = self.fn(img.float().cpu(), key).clamp(0, 255).to(img.dtype)
            out.append(dict(d, image=x))
        return self.model(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", help="name=checkpoint.pth")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="p10_s0", help="only sets the (unused) train datasets of the config")
    ap.add_argument("--corruptions", default=",".join(CORR))
    ap.add_argument("--opts", nargs="*", default=[], help="extra config options (e.g. MODEL.DEVICE cpu)")
    a = ap.parse_args()

    cfg = get_cfg()
    add_ubteacher_config(cfg)
    cfg.merge_from_file("configs/m3fd/m3fd_ubteacher.yaml")
    cfg.merge_from_list(["DATASETS.TRAIN", '("m3fd_l_%s",)' % a.split, "DATASETS.TRAIN_LABEL", '("m3fd_l_%s",)' % a.split,
                         "DATASETS.TRAIN_UNLABEL", '("m3fd_u_%s",)' % a.split, "DATASETS.TEST", '("m3fd_test",)',
                         "MODEL.WEIGHTS", ""] + a.opts)
    cfg.freeze()
    loader = PLGJCLTrainer.build_test_loader(cfg, "m3fd_test")
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}

    for spec in a.models:
        name, ck = spec.split("=", 1)
        model = PLGJCLTrainer.build_model(cfg)
        sd = torch.load(ck, map_location="cpu", weights_only=False)["model"]
        t = {k[len("modelTeacher."):]: v for k, v in sd.items() if k.startswith("modelTeacher.")}
        r = model.load_state_dict(t, strict=False)
        assert not r.missing_keys, "detector weights missing in %s: %s" % (ck, r.missing_keys[:5])
        model.eval()
        for c in a.corruptions.split(","):
            if c in res.get(name, {}):
                continue
            ev = COCOEvaluator("m3fd_test", output_dir=None)
            with torch.no_grad():
                out = inference_on_dataset(Corrupt(model, CORR[c]), loader, ev)
            b = out["bbox"]
            res.setdefault(name, {})[c] = {k: round(float(v), 2) for k, v in b.items()}
            json.dump(res, open(a.out, "w"), indent=1)
            print("ROBUST %-10s %-10s AP %.2f AP50 %.2f" % (name, c, b["AP"], b["AP50"]), flush=True)

    cs = a.corruptions.split(",")
    print("\nAP / AP50 per corruption")
    print("%-10s" % "model" + "".join("%-14s" % c for c in cs))
    for name in res:
        print("%-10s" % name + "".join("%-14s" % ("%.2f/%.2f" % (res[name][c]["AP"], res[name][c]["AP50"])
                                                  if c in res[name] else "-") for c in cs))


if __name__ == "__main__":
    main()
