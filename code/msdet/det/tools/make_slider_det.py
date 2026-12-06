"""Synchronised comparison videos for the project page slider (M3FD detection, finished runs, no training).

For the M3FD TEST images (file order) it renders five aligned streams of identical size:
    vis  visible image as the model sees it (darkened in 'dark' mode)    ir  infrared image
    a    detections of model A (baseline) on the visible image           b   detections of model B (ours)
    gt   ground-truth boxes
Detections: the EMA teacher (the reported model), score >= --thr, drawn in class colours.  frames.csv holds per image
the matched objects / false positives / F1 at IoU 0.5 of A and B, the gain and the visible brightness; H.264 videos
(<out>/<mode>/<stream>.mp4) if ffmpeg exists; stills of the top / worst / random frames for the paper figure.
usage (GPU node, env ltp, inside msdet/det, M3FD_ROOT and PYTHONPATH set as for robust_all.sh):
  python tools/make_slider_det.py --out slider_det_s1 \
      UT=output/m3fd_base_p10_s1/model_final.pth PLGJCL=output/m3fd_v2pseudo_full_p10_s1/model_final.pth
"""
import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import sys

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from detectron2.data import DatasetCatalog, MetadataCatalog  # noqa: E402
from detectron2.structures import BoxMode  # noqa: E402

import eval_robust as ER  # noqa: E402  (config, model loading and corruptions shared with the robustness study)

COLORS = [(0, 200, 255), (255, 120, 0), (60, 220, 60), (255, 230, 0), (230, 40, 230), (40, 80, 255)]  # BGR


def load_teacher(cfg, ck):
    model = ER.PLGJCLTrainer.build_model(cfg)
    sd = torch.load(ck, map_location="cpu", weights_only=False)["model"]
    t = {k[len("modelTeacher."):]: v for k, v in sd.items() if k.startswith("modelTeacher.")}
    r = model.load_state_dict(t, strict=False)
    assert not r.missing_keys, "detector weights missing in %s" % ck
    return model.eval()


def iou(a, b):
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])  # noqa: E731
    return inter / (ar(a)[:, None] + ar(b)[None, :] - inter + 1e-9)


def match(pb, pc, gb, gc, thr=0.5):
    """Greedy class-aware matching (predictions sorted by score): matched GT, false positives, F1."""
    if len(gb) == 0 or len(pb) == 0:
        tp = 0
    else:
        m = iou(pb, gb)
        used, tp = set(), 0
        for i in range(len(pb)):
            cand = [j for j in np.argsort(-m[i]) if m[i, j] >= thr and gc[j] == pc[i] and j not in used]
            if cand:
                used.add(cand[0])
                tp += 1
    fp, fn = len(pb) - tp, len(gb) - tp
    f1 = 2 * tp / max(2 * tp + fp + fn, 1) if (len(gb) or len(pb)) else 1.0
    return tp, fp, 100.0 * f1


def draw(img, boxes, cls, names, scores=None, th=2):
    out = img.copy()
    for k, (b, c) in enumerate(zip(boxes, cls)):
        x1, y1, x2, y2 = [int(round(v)) for v in b]
        col = COLORS[int(c) % len(COLORS)]
        cv2.rectangle(out, (x1, y1), (x2, y2), col, th, cv2.LINE_AA)
        txt = names[int(c)] + ("" if scores is None else " %.2f" % scores[k])
        fs, ft = 0.4 * th, max(1, th // 2)
        (tw, tht), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, ft)
        cv2.rectangle(out, (x1, max(0, y1 - tht - 6)), (x1 + tw + 4, y1), col, -1)
        cv2.putText(out, txt, (x1 + 2, max(tht, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), ft, cv2.LINE_AA)
    return out


def encode(fdir, mp4, fps):
    exe = shutil.which("ffmpeg")
    if not exe:
        try:  # pip install imageio-ffmpeg ships a static ffmpeg
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:  # noqa: BLE001
            return False
    r = subprocess.run([exe, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", os.path.join(fdir, "%05d.jpg"),
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", mp4])
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs=2, help="A=baseline.pth B=ours.pth")
    ap.add_argument("--out", default="slider_det")
    ap.add_argument("--modes", nargs="+", default=["full", "dark"])
    ap.add_argument("--thr", type=float, default=0.5, help="score threshold of the drawn / counted detections")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--fps", type=float, default=4)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--stills", type=int, default=8)
    ap.add_argument("--split", default="p10_s0")
    ap.add_argument("--opts", nargs="*", default=[])
    a = ap.parse_args()

    cfg = ER.get_cfg()
    ER.add_ubteacher_config(cfg)
    cfg.merge_from_file("configs/m3fd/m3fd_ubteacher.yaml")
    cfg.merge_from_list(["DATASETS.TRAIN", '("m3fd_l_%s",)' % a.split, "DATASETS.TRAIN_LABEL", '("m3fd_l_%s",)' % a.split,
                         "DATASETS.TRAIN_UNLABEL", '("m3fd_u_%s",)' % a.split, "DATASETS.TEST", '("m3fd_test",)',
                         "MODEL.WEIGHTS", ""] + a.opts)
    cfg.freeze()
    gt = {d["image_id"]: d for d in DatasetCatalog.get("m3fd_test")}  # loading the json also sets the class names
    names = MetadataCatalog.get("m3fd_test").thing_classes
    (na, ca), (nb, cb) = [m.split("=", 1) for m in a.models]
    ma, mb = load_teacher(cfg, ca), load_teacher(cfg, cb)
    loader = ER.PLGJCLTrainer.build_test_loader(cfg, "m3fd_test")
    corr = {"full": ER.CORR["clean"], "dark": ER.CORR["vis_dark"]}
    os.makedirs(a.out, exist_ok=True)
    json.dump({"a": na, "b": nb, "ckpt_a": ca, "ckpt_b": cb, "thr": a.thr, "fps": a.fps, "classes": list(names)},
              open(os.path.join(a.out, "info.json"), "w"), indent=1)
    streams = ["vis", "ir", "a", "b", "gt"]
    for mode in a.modes:
        md = os.path.join(a.out, mode)
        for s in streams:
            os.makedirs(os.path.join(md, s), exist_ok=True)
        rows = []
        for i, batch in enumerate(loader):
            if a.max_frames and i >= a.max_frames:
                break
            d = batch[0]
            with torch.no_grad():
                oa = ER.Corrupt(ma, corr[mode])([d])[0]["instances"].to("cpu")
                ob = ER.Corrupt(mb, corr[mode])([d])[0]["instances"].to("cpu")
            g = gt[d["image_id"]]
            anns = [x for x in g.get("annotations", []) if not x.get("iscrowd", 0)]
            gb = np.array([BoxMode.convert(x["bbox"], x["bbox_mode"], BoxMode.XYXY_ABS) for x in anns], np.float32).reshape(-1, 4)
            gc = np.array([x["category_id"] for x in anns], int)
            res = {}
            for tag, o in (("a", oa), ("b", ob)):
                k = o.scores.numpy() >= a.thr
                res[tag] = (o.pred_boxes.tensor.numpy()[k], o.pred_classes.numpy()[k], o.scores.numpy()[k])
            vis = cv2.imread(g["file_name"])
            ir = cv2.imread(g["aux_file_name"])
            if ir.shape[:2] != vis.shape[:2]:
                ir = cv2.resize(ir, (vis.shape[1], vis.shape[0]))
            bright = float(vis.mean())
            if mode == "dark":
                vis = (vis.astype(np.float32) * 0.25).astype(np.uint8)
            th = max(2, int(round(vis.shape[1] / 400)))
            frames = {"vis": vis, "ir": ir, "gt": draw(vis, gb, gc, names, None, th),
                      "a": draw(vis, *res["a"][:2], names, res["a"][2], th),
                      "b": draw(vis, *res["b"][:2], names, res["b"][2], th)}
            h = int(round(vis.shape[0] * a.width / vis.shape[1])) // 2 * 2
            for s, im in frames.items():
                cv2.imwrite(os.path.join(md, s, "%05d.jpg" % i), cv2.resize(im, (a.width, h), interpolation=cv2.INTER_AREA),
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
            ta, fa, f1a = match(*res["a"][:2], gb, gc)
            tb, fb, f1b = match(*res["b"][:2], gb, gc)
            rows.append([i, os.path.basename(g["file_name"]), len(gb), ta, fa, round(f1a, 1), tb, fb, round(f1b, 1),
                         round(f1b - f1a, 1), round(bright, 1)])
        with open(os.path.join(md, "frames.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["index", "frame", "gt", "tp_a", "fp_a", "f1_a", "tp_b", "fp_b", "f1_b", "gain", "visible_brightness"])
            w.writerows(rows)
        ok = all(encode(os.path.join(md, s), os.path.join(md, s + ".mp4"), a.fps) for s in streams)
        top = [r[0] for r in sorted(rows, key=lambda r: -r[9])[:a.stills]]
        worst = [r[0] for r in sorted(rows, key=lambda r: r[9])[:max(1, a.stills // 2)]]
        rnd = random.Random(0).sample([r[0] for r in rows], min(len(rows), max(1, a.stills // 2)))
        for tag, idx in {"top": top, "worst": worst, "random": rnd}.items():
            os.makedirs(os.path.join(md, "stills", tag), exist_ok=True)
            for i in idx:
                for s in streams:
                    shutil.copy(os.path.join(md, s, "%05d.jpg" % i), os.path.join(md, "stills", tag, "%05d_%s.jpg" % (i, s)))
        if ok:
            for s in streams:
                shutil.rmtree(os.path.join(md, s))
        print("SLIDER %s %s: %d images, matched objects A %d B %d, false positives A %d B %d, B better on %d / %d, videos %s"
              % (a.out, mode, len(rows), sum(r[3] for r in rows), sum(r[6] for r in rows), sum(r[4] for r in rows),
                 sum(r[7] for r in rows), sum(r[9] > 0 for r in rows), len(rows), "H.264" if ok else "NOT made (frames kept)"),
              flush=True)


if __name__ == "__main__":
    main()
