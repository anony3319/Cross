#!/usr/bin/env python3
"""FMB (ICCV 2023, visible + infrared, 14 classes): label conversion and semi-supervised splits.

Official split = the two zips: train/ (1220 pairs) and test/ (280 pairs), each with Visible/, Infrared/, Label/.
Label/ values: 0 = unlabeled, 1..14 = classes.  We write LabelTid/ with 255 = ignore and 0..13 = classes.

Splits (all from train/ only; test/ is only used for the final evaluation):
  holdout  : --val images, fixed by --val-seed and the same for every run seed.  Used ONLY to choose
             PLGJCL's own weight and temperature; excluded from training in every method.
  labeled  : --labeled images per run seed, making sure every class is present at least once.
  unlabeled: all remaining train images.
List format (one line per image, paths relative to --root):  visible  label  infrared

usage:  python prep_fmb.py --root /path/FMB --out /path/FMB/splits --labeled 122 --val 122 --seeds 0 1
"""
import argparse
import os
import random
from collections import Counter

import numpy as np
from PIL import Image

N_CLS = 14


def find_dir(base, names):
    for d in sorted(os.listdir(base)):
        if d.lower() in names and os.path.isdir(os.path.join(base, d)):
            return d
    raise SystemExit("no folder named %s in %s (found: %s)" % ("/".join(names), base, ", ".join(sorted(os.listdir(base)))))


def convert(root, split):
    vis = find_dir(os.path.join(root, split), ("visible", "vis", "vi", "rgb"))
    ir = find_dir(os.path.join(root, split), ("infrared", "ir", "thermal"))
    lab = find_dir(os.path.join(root, split), ("label", "labels"))
    out = os.path.join(root, split, "LabelTid")
    os.makedirs(out, exist_ok=True)
    names = sorted(f for f in os.listdir(os.path.join(root, split, lab)) if f.endswith(".png"))
    keep, classes_of, pix, ypos, bad = [], {}, Counter(), Counter(), Counter()
    for n in names:
        if not (os.path.exists(os.path.join(root, split, vis, n)) and os.path.exists(os.path.join(root, split, ir, n))):
            print("  skip %s/%s: missing visible or infrared image" % (split, n))
            continue
        a = np.array(Image.open(os.path.join(root, split, lab, n)))
        if a.ndim == 3:
            raise SystemExit("%s/%s/%s is a colour image, expected class indices" % (split, lab, n))
        t = np.full(a.shape, 255, np.uint8)
        m = (a >= 1) & (a <= N_CLS)
        t[m] = a[m] - 1
        for v in np.unique(a[(a > N_CLS)]):
            bad[int(v)] += 1
        Image.fromarray(t).save(os.path.join(out, n))
        u, c = np.unique(t[t != 255], return_counts=True)
        classes_of[n] = set(int(x) for x in u)
        for k, cnt in zip(u, c):
            pix[int(k)] += int(cnt)
            ys = np.nonzero(t == k)[0]
            ypos[int(k)] += float(ys.mean()) / t.shape[0] * cnt
        keep.append(n)
    tot = sum(pix.values())
    print("%s: %d pairs, %.2f%% of pixels labeled" % (split, len(keep), 100.0 * tot / max(1, len(keep) * a.size)))
    if bad:
        print("  WARNING: values above %d found (value: images): %s -> treated as ignore" % (N_CLS, dict(bad)))
    print("  class (new id): pixel share, mean vertical position (0 = top, 1 = bottom), images containing it")
    for k in range(N_CLS):
        nimg = sum(k in s for s in classes_of.values())
        print("   %2d: %6.2f%%  y=%.2f  %d" % (k, 100.0 * pix[k] / max(1, tot), ypos[k] / max(1, pix[k]), nimg))
    return keep, classes_of, (vis, ir)


def line(split, n, dirs):
    vis, ir = dirs
    return "%s/%s/%s %s/LabelTid/%s %s/%s/%s" % (split, vis, n, split, n, split, ir, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labeled", type=int, default=122, help="labeled training images per seed (122 = 10%% of 1220)")
    ap.add_argument("--val", type=int, default=122, help="held-out images for PLGJCL hyperparameter choice")
    ap.add_argument("--val-seed", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()

    train, cls_tr, d_tr = convert(a.root, "train")
    test, _, d_te = convert(a.root, "test")
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "test.txt"), "w") as f:
        f.writelines(line("test", n, d_te) + "\n" for n in test)

    hold = sorted(random.Random(a.val_seed).sample(train, a.val))
    with open(os.path.join(a.out, "holdout.txt"), "w") as f:
        f.writelines(line("train", n, d_tr) + "\n" for n in hold)
    pool = [n for n in train if n not in set(hold)]

    for s in a.seeds:
        rng = random.Random(s)
        chosen = set()
        for k in sorted(range(N_CLS), key=lambda k: sum(k in cls_tr[n] for n in pool)):  # rarest first
            if any(k in cls_tr[n] for n in chosen):
                continue
            cand = sorted(n for n in pool if k in cls_tr[n] and n not in chosen)
            if cand:
                chosen.add(rng.choice(cand))
        rest = sorted(n for n in pool if n not in chosen)
        rng.shuffle(rest)
        chosen.update(rest[:max(0, a.labeled - len(chosen))])
        lab = sorted(chosen)
        unl = sorted(n for n in pool if n not in chosen)
        d = os.path.join(a.out, "s%d" % s)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "labeled.txt"), "w") as f:
            f.writelines(line("train", n, d_tr) + "\n" for n in lab)
        with open(os.path.join(d, "unlabeled.txt"), "w") as f:
            f.writelines(line("train", n, d_tr) + "\n" for n in unl)
        per = Counter(k for n in lab for k in cls_tr[n])
        print("seed %d: %d labeled, %d unlabeled, %d holdout, %d test; labeled images per class: %s"
              % (s, len(lab), len(unl), len(hold), len(test), " ".join("%d:%d" % (k, per[k]) for k in range(N_CLS))))
    print("wrote %s" % a.out)


if __name__ == "__main__":
    main()
