#!/usr/bin/env python3
"""M3FD validation split built like the test split, plus labelled / unlabelled splits from the rest (added).

Input: the folder written by rwdata/prep_m3fd.py (train.json, test.json).  Its test set is made of whole
blocks of consecutive frames, with guard frames around each block removed from training.  This script does
the same INSIDE the training part: whole blocks of --block consecutive frames become the validation set
(fixed --val-seed), --guard frames on each side are dropped, and the labelled / unlabelled sets are drawn from
the remaining frames only (every class covered by >= 1 labelled image).  Test and validation are never used
for training.  No image or annotation is modified.

writes into --out:  val.json  test.json (copy)  labeled_p<P>_s<S>.json  unlabeled_p<P>_s<S>.json  split_*.txt
usage:  python tools/make_m3fd_val.py --semi /path/M3FD/semi --out /path/M3FD/semi_val --percent 10 --seeds 0 1
"""
import argparse
import json
import os
import random
import shutil
from collections import Counter, defaultdict

CLASSES = ["People", "Car", "Bus", "Lamp", "Motorcycle", "Truck"]


def dump(path, images, anns, cats):
    anns = [dict(a) for a in anns]
    for j, an in enumerate(anns, 1):
        an["id"] = j
    json.dump(dict(images=images, annotations=anns, categories=cats), open(path, "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--semi", required=True, help="folder with train.json / test.json from prep_m3fd.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--percent", type=float, nargs="+", default=[10.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--block", type=int, default=100)
    ap.add_argument("--guard", type=int, default=10)
    ap.add_argument("--val-frac", type=float, default=0.1, help="share of the training frames used for validation")
    ap.add_argument("--val-seed", type=int, default=100)
    ap.add_argument("--min-val-boxes", type=int, default=10)
    a = ap.parse_args()
    tr = json.load(open(os.path.join(a.semi, "train.json")))
    cats = tr["categories"]
    images = {im["id"]: im for im in tr["images"]}
    anns_of = defaultdict(list)
    for an in tr["annotations"]:
        anns_of[an["image_id"]].append(an)
    ids = sorted(images)
    cls_of = {i: [an["category_id"] for an in anns_of[i]] for i in ids}
    print("training part: %d frames (ids %d..%d)" % (len(ids), ids[0], ids[-1]))

    # blocks of consecutive frames inside the training part (a block never spans a gap left by the test set)
    blocks, cur = [], [ids[0]]
    for i in ids[1:]:
        if i == cur[-1] + 1 and len(cur) < a.block:
            cur.append(i)
        else:
            blocks.append(cur)
            cur = [i]
    blocks.append(cur)
    full = [k for k, b in enumerate(blocks) if len(b) >= a.block // 2]
    want = round(a.val_frac * len(ids))
    idset = set(ids)
    for t in range(500):
        rng = random.Random(a.val_seed + t)
        order = full[:]
        rng.shuffle(order)
        val, chosen = set(), []
        for k in order:
            if len(val) >= want:
                break
            val.update(blocks[k])
            chosen.append(k)
        cnt = Counter(c for i in val for c in cls_of[i])
        if all(cnt[c["id"]] >= a.min_val_boxes for c in cats):
            break
    else:
        raise SystemExit("no block choice gives every class >= %d validation boxes; lower --min-val-boxes" % a.min_val_boxes)
    guard = set()
    for k in chosen:
        s, e = blocks[k][0], blocks[k][-1]
        guard.update(i for i in range(s - a.guard, s) if i in idset and i not in val)
        guard.update(i for i in range(e + 1, e + 1 + a.guard) if i in idset and i not in val)
    pool = [i for i in ids if i not in val and i not in guard]
    print("validation: %d frames in %d blocks of <= %d (val seed %d, attempt %d); %d guard frames dropped; "
          "%d frames left for labelled + unlabelled" % (len(val), len(chosen), a.block, a.val_seed + t, t + 1,
                                                        len(guard), len(pool)))
    print("validation boxes per class: %s" % ", ".join("%s %d" % (c["name"], cnt[c["id"]]) for c in cats))
    ps = set(pool)
    nb = sum((i - 1 in ps) or (i + 1 in ps) for i in val) / max(1, len(val))
    print("validation frames with a training frame right next to them: %.0f%%" % (100 * nb))

    os.makedirs(a.out, exist_ok=True)
    dump(os.path.join(a.out, "val.json"), [images[i] for i in sorted(val)],
         [an for i in sorted(val) for an in anns_of[i]], cats)
    shutil.copy(os.path.join(a.semi, "test.json"), os.path.join(a.out, "test.json"))
    open(os.path.join(a.out, "val_split.txt"), "w").writelines(images[i]["file_name"] + "\n" for i in sorted(val))

    imgs_of_cat = defaultdict(set)
    for i in pool:
        for c in cls_of[i]:
            imgs_of_cat[c].add(i)
    for p in a.percent:
        for s in a.seeds:
            rng = random.Random(s)
            target = max(1, round(len(pool) * p / 100.0))
            lab = set()
            for c in sorted(imgs_of_cat, key=lambda c: len(imgs_of_cat[c])):  # rarest class first
                if not imgs_of_cat[c] & lab:
                    lab.add(rng.choice(sorted(imgs_of_cat[c])))
            rest = [i for i in pool if i not in lab]
            rng.shuffle(rest)
            lab.update(rest[:max(0, target - len(lab))])
            tag = ("p%g_s%d" % (p, s)).replace(".", "_")
            dump(os.path.join(a.out, "labeled_%s.json" % tag), [images[i] for i in sorted(lab)],
                 [an for i in sorted(lab) for an in anns_of[i]], cats)
            unl = [i for i in pool if i not in lab]
            dump(os.path.join(a.out, "unlabeled_%s.json" % tag), [images[i] for i in unl], [], cats)
            open(os.path.join(a.out, "split_%s.txt" % tag), "w").writelines(
                "%d\t%s\n" % (i, images[i]["file_name"]) for i in sorted(lab))
            c = Counter(x for i in lab for x in cls_of[i])
            print("%s: %d labelled, %d unlabelled; labelled boxes per class: %s"
                  % (tag, len(lab), len(unl), ", ".join("%s %d" % (k["name"], c[k["id"]]) for k in cats)))
    print("wrote %s" % a.out)


if __name__ == "__main__":
    main()
