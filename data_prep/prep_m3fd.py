#!/usr/bin/env python3
"""M3FD (CVPR 2022, visible + infrared, 6 classes): VOC XML -> COCO, scene-level split, semi-supervised splits.

M3FD has no official detection split and its 4,200 pairs are frames of driving sequences, so neighbouring
frames are near-duplicates.  A random split would leak them between train and test.  Therefore:
  * if a TarDAL-style meta/scenario.json is found, its scene split (train / val) is used;
  * otherwise frames are cut into contiguous blocks of --block frames, --test-frac of the blocks become the
    test set (fixed --split-seed), and --guard frames on each side of every test block are dropped from
    training.  The split is accepted only if every class has at least --min-test-boxes test boxes.
Semi-supervised splits come from the training part only (every class covered by >= 1 labeled image).

COCO image entries carry  file_name = <visible dir>/<name>  and  aux_file_name = <infrared dir>/<name>.

writes into --out:  train.json  test.json  labeled_p<P>_s<S>.json  unlabeled_p<P>_s<S>.json
                    split_p<P>_s<S>.txt  test_split.txt  excluded_guard.txt
usage:  python prep_m3fd.py --root /path/M3FD --out /path/M3FD/semi --percent 10 --seeds 0 1
"""
import argparse
import glob
import json
import math
import os
import random
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

from PIL import Image

CLASSES = ["People", "Car", "Bus", "Lamp", "Motorcycle", "Truck"]  # TarDAL order
ALIASES = {"person": "People", "people": "People", "motorbike": "Motorcycle"}


def find_dir(root, names):
    for d in sorted(os.listdir(root)):
        if d.lower() in names and os.path.isdir(os.path.join(root, d)):
            return d
    return None


def find_xml_dir(root):
    best = None
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d)
        if os.path.isdir(p):
            n = len(glob.glob(os.path.join(p, "*.xml")))
            if n and (best is None or n > best[1]):
                best = (d, n)
    return best[0] if best else None


def frame_index(stem):
    digits = "".join(ch for ch in stem if ch.isdigit())
    return int(digits) if digits else None


def xml_size_and_max(path):
    root = ET.parse(path).getroot()
    sz = root.find("size")
    xw = xh = 0.0
    if sz is not None:
        try:
            xw, xh = float(sz.findtext("width")), float(sz.findtext("height"))
        except (TypeError, ValueError):
            pass
    mx = max([float(b.findtext("xmax")) for b in root.iter("bndbox")] or [0.0])
    my = max([float(b.findtext("ymax")) for b in root.iter("bndbox")] or [0.0])
    return xw, xh, mx, my


def parse_xml(path, w, h, cat_id, unknown, sx=1.0, sy=1.0):
    out = []
    for ob in ET.parse(path).getroot().findall("object"):
        name = ob.findtext("name", "").strip()
        name = ALIASES.get(name.lower(), name)
        if name not in cat_id:
            unknown[name] += 1
            continue
        bb = ob.find("bndbox")
        x1, y1, x2, y2 = (float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2, y1, y2 = x1 * sx, x2 * sx, y1 * sy, y2 * sy
        x1, y1, x2, y2 = max(0.0, x1), max(0.0, y1), min(float(w), x2), min(float(h), y2)
        if x2 - x1 < 1 or y2 - y1 < 1:
            unknown["<degenerate box>"] += 1
            continue
        out.append(dict(category_id=cat_id[name], bbox=[x1, y1, x2 - x1, y2 - y1], area=(x2 - x1) * (y2 - y1), iscrowd=0))
    return out


def scenario_split(root):
    f = glob.glob(os.path.join(root, "**", "scenario.json"), recursive=True)
    if not f:
        return None
    tr, te = set(), set()
    for sc in json.load(open(f[0])):
        for scene in sc["scene"]:
            for r in scene["range"]:
                (tr if scene["mode"] == "train" else te).update(range(r["min"], r["max"] + 1))
    print("using scene split from %s: %d train, %d test frames" % (f[0], len(tr), len(te)))
    return tr, te


def block_split(idx, block, frac, guard, seed, boxes_of, min_boxes, tries=200):
    idx = sorted(idx)
    lo, hi = idx[0], idx[-1]
    nb = math.ceil((hi - lo + 1) / block)
    nt = max(1, round(frac * nb))
    for k in range(tries):
        rng = random.Random(seed + k)
        tb = set(rng.sample(range(nb), nt))
        te = {i for i in idx if (i - lo) // block in tb}
        cnt = Counter(c for i in te for c in boxes_of.get(i, []))
        if all(cnt[c] >= min_boxes for c in range(1, len(CLASSES) + 1)):
            near = set()
            for b in tb:
                s, e = lo + b * block, lo + (b + 1) * block - 1
                near.update(range(s - guard, s))
                near.update(range(e + 1, e + 1 + guard))
            guard_set = {i for i in idx if i in near and i not in te}
            tr = {i for i in idx if i not in te and i not in guard_set}
            print("block split: %d blocks of %d frames, %d test blocks, split seed %d (attempt %d)"
                  % (nb, block, nt, seed + k, k + 1))
            return tr, te, guard_set
    raise SystemExit("no block split gives every class >= %d test boxes; lower --min-test-boxes" % min_boxes)


def dump(path, images, anns, cats):
    for j, an in enumerate(anns, 1):
        an["id"] = j
    json.dump(dict(images=images, annotations=anns, categories=cats), open(path, "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--percent", type=float, nargs="+", default=[10.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--block", type=int, default=100)
    ap.add_argument("--guard", type=int, default=10)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument("--min-test-boxes", type=int, default=20)
    a = ap.parse_args()

    vis = find_dir(a.root, ("vis", "visible", "vi", "rgb"))
    ir = find_dir(a.root, ("ir", "infrared", "thermal"))
    ann = find_xml_dir(a.root)
    print("folders: visible=%s infrared=%s annotations=%s" % (vis, ir, ann))
    if not (vis and ir and ann):
        raise SystemExit("could not find the visible / infrared / XML folders in %s" % a.root)

    cats = [dict(id=i + 1, name=n) for i, n in enumerate(CLASSES)]
    cat_id = {n: i + 1 for i, n in enumerate(CLASSES)}
    images, anns_of, unknown, size_mismatch, missing = {}, {}, Counter(), 0, 0
    sizes, recs = Counter(), []
    for xp in sorted(glob.glob(os.path.join(a.root, ann, "*.xml"))):
        stem = os.path.splitext(os.path.basename(xp))[0]
        cand = [f for f in glob.glob(os.path.join(a.root, vis, stem + ".*"))]
        if not cand or not os.path.exists(os.path.join(a.root, ir, os.path.basename(cand[0]))):
            missing += 1
            continue
        name = os.path.basename(cand[0])
        w, h = Image.open(cand[0]).size
        if Image.open(os.path.join(a.root, ir, name)).size != (w, h):
            size_mismatch += 1
        sizes[(w, h)] += 1
        recs.append((xp, stem, name, w, h) + xml_size_and_max(xp))
    # XML <size> may differ from the real image size.  Decide per (xml size, image size) pair, over ALL its files:
    # if any box exceeds the XML size, boxes are in image pixels (keep); otherwise they were drawn on an image
    # of the XML size (rescale).  The viz check confirms the decision.
    groups = defaultdict(list)
    for r in recs:
        xw, xh, w, h = r[5], r[6], r[3], r[4]
        if xw > 0 and xh > 0 and (abs(xw - w) > 1 or abs(xh - h) > 1):
            groups[(int(xw), int(xh), w, h)].append(r)
    rescale = {}
    for g, rs in groups.items():
        exceed = sum(1 for r in rs if r[7] > g[0] + 2 or r[8] > g[1] + 2)
        rescale[g] = exceed == 0
        print("XML size %dx%d vs image %dx%d in %d files: %d of them have boxes beyond the XML size -> %s"
              % (g[0], g[1], g[2], g[3], len(rs), exceed, "boxes RESCALED to the image" if rescale[g] else "boxes KEPT (already image pixels)"))
    for xp, stem, name, w, h, xw, xh, mx, my in recs:
        g = (int(xw), int(xh), w, h)
        sx, sy = (w / xw, h / xh) if rescale.get(g) else (1.0, 1.0)
        i = frame_index(stem)
        images[i] = dict(id=i, file_name="%s/%s" % (vis, name), aux_file_name="%s/%s" % (ir, name), width=w, height=h)
        anns_of[i] = parse_xml(xp, w, h, cat_id, unknown, sx, sy)
        for an in anns_of[i]:
            an["image_id"] = i
    print("%d image pairs with annotations, %d boxes; %d XML files without both images; %d pairs whose "
          "infrared size differs from visible" % (len(images), sum(map(len, anns_of.values())), missing, size_mismatch))
    print("image sizes (w, h): count = %s" % dict(sizes.most_common()))
    if unknown:
        print("skipped objects: %s" % dict(unknown))

    boxes_of = {i: [an["category_id"] for an in v] for i, v in anns_of.items()}
    sc = scenario_split(a.root)
    if sc:
        tr = {i for i in images if i in sc[0]}
        te = {i for i in images if i in sc[1]}
        guard = set()
    else:
        tr, te, guard = block_split(images.keys(), a.block, a.test_frac, a.guard, a.split_seed, boxes_of, a.min_test_boxes)
    os.makedirs(a.out, exist_ok=True)

    def subset(ids, with_ann=True):
        ims = [images[i] for i in sorted(ids)]
        an = [dict(x) for i in sorted(ids) for x in anns_of[i]] if with_ann else []
        return ims, an

    for name, ids in (("train", tr), ("test", te)):
        dump(os.path.join(a.out, name + ".json"), *subset(ids), cats)
        c = Counter(x for i in ids for x in boxes_of[i])
        print("%s: %d images, boxes per class: %s" % (name, len(ids), ", ".join("%s %d" % (CLASSES[k - 1], c[k]) for k in range(1, 7))))
    open(os.path.join(a.out, "test_split.txt"), "w").writelines(images[i]["file_name"] + "\n" for i in sorted(te))
    open(os.path.join(a.out, "excluded_guard.txt"), "w").writelines(images[i]["file_name"] + "\n" for i in sorted(guard))
    print("guard frames dropped from training: %d" % len(guard))

    imgs_of_cat = defaultdict(set)
    for i in tr:
        for c in boxes_of[i]:
            imgs_of_cat[c].add(i)
    trl = sorted(tr)
    for p in a.percent:
        for s in a.seeds:
            rng = random.Random(s)
            target = max(1, round(len(trl) * p / 100.0))
            chosen = set()
            for c in sorted(imgs_of_cat, key=lambda c: len(imgs_of_cat[c])):
                if not imgs_of_cat[c] & chosen:
                    chosen.add(rng.choice(sorted(imgs_of_cat[c])))
            rest = [i for i in trl if i not in chosen]
            rng.shuffle(rest)
            chosen.update(rest[:max(0, target - len(chosen))])
            tag = ("p%g_s%d" % (p, s)).replace(".", "_")
            dump(os.path.join(a.out, "labeled_%s.json" % tag), *subset(chosen), cats)
            dump(os.path.join(a.out, "unlabeled_%s.json" % tag), *subset(set(trl) - chosen, False), cats)
            open(os.path.join(a.out, "split_%s.txt" % tag), "w").writelines(
                "%d\t%s\n" % (i, images[i]["file_name"]) for i in sorted(chosen))
            c = Counter(x for i in chosen for x in boxes_of[i])
            print("%s: %d labeled, %d unlabeled; labeled boxes per class: %s" % (
                tag, len(chosen), len(trl) - len(chosen), ", ".join("%s %d" % (CLASSES[k - 1], c[k]) for k in range(1, 7))))
    print("wrote %s" % a.out)


if __name__ == "__main__":
    main()
