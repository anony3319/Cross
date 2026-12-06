#!/usr/bin/env python3
"""Visual check of the prepared data: for a few labeled training images of each dataset, one row of
   visible | second sensor | visible + labels (segmentation colours or detection boxes) | second sensor + labels
Misaligned sensors or wrong label ids are obvious here.  Writes one JPEG per dataset.

usage:
  python viz_samples.py --fmb /path/FMB --m3fd /path/M3FD --muses /path/MUSES/prep --out viz --n 4
"""
import argparse
import json
import os
import random

import numpy as np
from PIL import Image, ImageDraw

rng = np.random.RandomState(3)
PAL = rng.randint(40, 255, (256, 3)).astype(np.uint8)
PAL[255] = 0


def aux_vis(img):
    a = np.array(img.convert("RGB")).astype(np.float32)
    if a[..., 2].max() == 0 and a[..., :2].max() > 0:  # event image (pos, neg, 0): log-scaled for display
        e = np.log1p(a[..., :2]) / np.log1p(max(1.0, a[..., :2].max()))
        a = np.stack([e[..., 0], e[..., 1] * 0.3 + e[..., 0] * 0.3, e[..., 1]], -1) * 255
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def blend_mask(img, mask):
    m = np.array(mask)
    col = PAL[m]
    a = np.array(img.convert("RGB")).astype(np.float32)
    keep = (m == 255)[..., None]
    out = np.where(keep, a, 0.45 * a + 0.55 * col)
    return Image.fromarray(out.astype(np.uint8))


def boxes(img, anns, names):
    im = img.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    for an in anns:
        x, y, w, h = an["bbox"]
        c = tuple(int(v) for v in PAL[an["category_id"] * 7 % 250])
        d.rectangle([x, y, x + w, y + h], outline=c, width=2)
        d.text((x + 2, y + 1), names[an["category_id"]], fill=c)
    return im


def grid(rows, path, tile_w=480):
    rs = []
    for row in rows:
        t = [r.resize((tile_w, int(r.size[1] * tile_w / r.size[0]))) for r in row]
        h = max(x.size[1] for x in t)
        canvas = Image.new("RGB", (tile_w * len(t), h))
        for j, x in enumerate(t):
            canvas.paste(x, (j * tile_w, 0))
        rs.append(canvas)
    H = sum(r.size[1] for r in rs)
    out = Image.new("RGB", (rs[0].size[0], H))
    y = 0
    for r in rs:
        out.paste(r, (0, y))
        y += r.size[1]
    out.save(path, quality=90)
    print("wrote", path)


def seg_rows(root, list_file, n):
    lines = open(list_file).read().split("\n")
    lines = [l for l in lines if l.strip()]
    rows = []
    for l in random.Random(0).sample(lines, min(n, len(lines))):
        v, m, x = l.split()
        img, mask, aux = Image.open(os.path.join(root, v)), Image.open(os.path.join(root, m)), Image.open(os.path.join(root, x))
        av = aux_vis(aux)
        rows.append([img.convert("RGB"), av, blend_mask(img, mask), blend_mask(av, mask)])
    return rows


def det_rows(img_root, coco, n):
    d = json.load(open(coco))
    names = {c["id"]: c["name"] for c in d["categories"]}
    by = {}
    for an in d["annotations"]:
        by.setdefault(an["image_id"], []).append(an)
    ims = [im for im in d["images"] if by.get(im["id"])]
    rows = []
    for im in random.Random(0).sample(ims, min(n, len(ims))):
        img = Image.open(os.path.join(img_root, im["file_name"]))
        av = aux_vis(Image.open(os.path.join(img_root, im["aux_file_name"])))
        rows.append([img.convert("RGB"), av, boxes(img, by[im["id"]], names), boxes(av, by[im["id"]], names)])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmb", default="")
    ap.add_argument("--m3fd", default="")
    ap.add_argument("--muses", default="", help="the --out folder of prep_muses.py")
    ap.add_argument("--out", default="viz")
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.fmb:
        grid(seg_rows(a.fmb, os.path.join(a.fmb, "splits", "s0", "labeled.txt"), a.n), os.path.join(a.out, "viz_fmb.jpg"))
    if a.m3fd:
        grid(det_rows(a.m3fd, os.path.join(a.m3fd, "semi", "labeled_p10_s0.json"), a.n), os.path.join(a.out, "viz_m3fd.jpg"))
    if a.muses:
        grid(seg_rows(a.muses, os.path.join(a.muses, "splits", "s0", "labeled.txt"), a.n), os.path.join(a.out, "viz_muses_seg.jpg"))
        grid(det_rows(a.muses, os.path.join(a.muses, "det", "labeled_s0.json"), a.n), os.path.join(a.out, "viz_muses_det.jpg"))


if __name__ == "__main__":
    main()
