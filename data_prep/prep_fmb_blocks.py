#!/usr/bin/env python3
"""FMB validation split built like the official test split (contiguous segments), plus new labelled splits.

The official FMB test set is made of contiguous frame segments (about 6-15 consecutive frames each) cut out of
the driving sequences.  A validation set of RANDOM training frames has a training frame next to every frame
(near-duplicates), so it rewards memorising scenes and does not track the test set.  This script cuts validation
segments out of the training sequences with the same length distribution as the test segments (fixed seed), and
draws the labelled / unlabelled sets from the remaining frames only.  It does NOT modify any image or label file
(it reads the LabelTid/ masks written by prep_fmb.py).

writes  <out>/holdout.txt  <out>/test.txt  <out>/s<S>/labeled.txt  <out>/s<S>/unlabeled.txt
usage:  python prep_fmb_blocks.py --root FMB --out FMB/splits_blk --labeled 122 --seeds 0 1 2
        python prep_fmb_blocks.py --root FMB --out FMB/splits_blk_p5 --labeled 61 --seeds 0
        python prep_fmb_blocks.py --root FMB --out FMB/splits_blk_full --labeled 100000 --seeds 0
(the validation segments depend only on --val-seed, so they are identical in all three folders)
"""
import argparse
import os
import random
from collections import Counter

import numpy as np
from PIL import Image

N_CLS = 14


def idx(name):
    return int(os.path.splitext(name)[0])


def runs(sorted_ids):
    out, start = [], sorted_ids[0]
    for a, b in zip(sorted_ids, sorted_ids[1:] + [None]):
        if b is None or b != a + 1:
            out.append((start, a))
            start = b
    return out


def line(split, n):
    return "%s/Visible/%s %s/LabelTid/%s %s/Infrared/%s" % (split, n, split, n, split, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--labeled", type=int, default=122)
    ap.add_argument("--val-frames", type=int, default=122)
    ap.add_argument("--val-seed", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    R = a.root
    for sp in ("train", "test"):
        if not os.path.isdir(os.path.join(R, sp, "LabelTid")):
            raise SystemExit("%s/%s/LabelTid missing: run prep_fmb.py first" % (R, sp))
    names = {sp: sorted(f for f in os.listdir(os.path.join(R, sp, "LabelTid")) if f.endswith(".png"))
             for sp in ("train", "test")}
    tr_ids = sorted(idx(n) for n in names["train"])
    te_ids = sorted(idx(n) for n in names["test"])
    name_of = {idx(n): n for n in names["train"]}
    te_runs = runs(te_ids)
    lens = [e - s + 1 for s, e in te_runs]
    print("test: %d frames in %d segments, segment length min %d / median %d / max %d"
          % (len(te_ids), len(te_runs), min(lens), int(np.median(lens)), max(lens)))

    # cut validation segments out of the training sequences (inside a training run, never touching another one)
    rng = random.Random(a.val_seed)
    tr_runs = runs(tr_ids)
    taken, val = set(), []
    tries = 0
    while len(val) < a.val_frames and tries < 100000:
        tries += 1
        L = min(rng.choice(lens), a.val_frames - len(val)) if a.val_frames - len(val) >= min(lens) else a.val_frames - len(val)
        s, e = rng.choice(tr_runs)
        if e - s + 1 < L + 2:
            continue
        st = rng.randint(s + 1, e - L)  # keep a training frame on both sides, as the test segments have
        seg = list(range(st, st + L))
        if any(i in taken or i - 1 in taken or i + 1 in taken for i in seg):
            continue
        val += seg
        taken.update(seg)
    val = sorted(val)
    pool = [i for i in tr_ids if i not in taken]
    vruns = runs(val)
    print("validation: %d frames in %d segments (lengths %s)" % (len(val), len(vruns), [e - s + 1 for s, e in vruns]))

    # neighbour check: share of frames that have a training-pool frame right next to them
    ps, ts = set(pool), set(te_ids)
    trs = set(tr_ids)
    nb_val = sum((i - 1 in ps) or (i + 1 in ps) for i in val) / len(val)
    nb_test = sum((i - 1 in trs) or (i + 1 in trs) for i in te_ids) / len(te_ids)
    print("frames with a training frame next to them: validation %.0f%%, test %.0f%% (random held-out was 100%%)"
          % (100 * nb_val, 100 * nb_test))

    cls = {}
    for i in tr_ids:
        a_ = np.array(Image.open(os.path.join(R, "train", "LabelTid", name_of[i])))
        cls[i] = set(int(c) for c in np.unique(a_) if c != 255)
    vc = Counter(c for i in val for c in cls[i])
    print("validation images per class: %s" % " ".join("%d:%d" % (k, vc[k]) for k in range(N_CLS)))

    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "holdout.txt"), "w").writelines(line("train", name_of[i]) + "\n" for i in val)
    open(os.path.join(a.out, "test.txt"), "w").writelines(line("test", n) + "\n" for n in names["test"])
    for s in a.seeds:
        r = random.Random(s)
        chosen = set()
        if a.labeled < len(pool):
            for k in sorted(range(N_CLS), key=lambda k: sum(k in cls[i] for i in pool)):  # rarest class first
                if any(k in cls[i] for i in chosen):
                    continue
                cand = sorted(i for i in pool if k in cls[i] and i not in chosen)
                if cand:
                    chosen.add(r.choice(cand))
            rest = sorted(i for i in pool if i not in chosen)
            r.shuffle(rest)
            chosen.update(rest[:max(0, a.labeled - len(chosen))])
        else:
            chosen = set(pool)
        lab = sorted(chosen)
        unl = [i for i in pool if i not in chosen]
        d = os.path.join(a.out, "s%d" % s)
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "labeled.txt"), "w").writelines(line("train", name_of[i]) + "\n" for i in lab)
        open(os.path.join(d, "unlabeled.txt"), "w").writelines(line("train", name_of[i]) + "\n" for i in unl)
        per = Counter(c for i in lab for c in cls[i])
        print("seed %d: %d labeled, %d unlabeled, %d validation, %d test; labeled images per class: %s"
              % (s, len(lab), len(unl), len(val), len(te_ids), " ".join("%d:%d" % (k, per[k]) for k in range(N_CLS))))
    print("wrote %s" % a.out)


if __name__ == "__main__":
    main()
