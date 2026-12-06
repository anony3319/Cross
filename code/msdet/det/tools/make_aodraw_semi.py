#!/usr/bin/env python3
"""Semi-supervised splits of AODRaw (no standard semi-supervised protocol exists for it).

From the OFFICIAL training annotations only:
  labeled   = P% of the training images, drawn at random with a fixed seed, after first making sure every
              category has at least --min-per-class labeled images (rarest category first)
  unlabeled = all other training images (or a random --max-unlabeled of them), annotations removed
The official test set is not touched: it is only used for evaluation.

Writes, for every percent and seed, into --out:
  labeled_p<P>_s<S>.json    unlabeled_p<P>_s<S>.json    (COCO format, same categories as the input)
  split_p<P>_s<S>.txt       labeled image ids and file names (publish these with the paper)
and prints how many labeled images and boxes each category gets.

usage:
  python tools/make_aodraw_semi.py --train-json /data/aodraw/annotations/train.json \
      --out /data/aodraw/semi --percent 5 10 --seeds 0 1 2
"""
import argparse
import json
import os
import random
from collections import Counter, defaultdict


def pct_tag(p):
    return ("%g" % p).replace(".", "_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-json", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--percent", type=float, nargs="+", default=[10.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--min-per-class", type=int, default=1)
    ap.add_argument("--max-unlabeled", type=int, default=0,
                    help="> 0: keep only this many unlabeled images (random, same seed) to cut run time")
    a = ap.parse_args()

    d = json.load(open(a.train_json))
    images, anns, cats = d["images"], d.get("annotations", []), d["categories"]
    img_ids = sorted(im["id"] for im in images)
    by_img = defaultdict(list)
    for an in anns:
        by_img[an["image_id"]].append(an)
    imgs_of_cat = defaultdict(set)
    for an in anns:
        imgs_of_cat[an["category_id"]].add(an["image_id"])
    cat_name = {c["id"]: c["name"] for c in cats}
    print("%s: %d images, %d boxes, %d categories" % (a.train_json, len(images), len(anns), len(cats)))
    missing = [cat_name[c] for c in cat_name if not imgs_of_cat[c]]
    if missing:
        print("note: categories with no training boxes at all: %s" % ", ".join(missing))
    os.makedirs(a.out, exist_ok=True)
    extra = {k: v for k, v in d.items() if k not in ("images", "annotations", "categories")}

    for p in a.percent:
        for s in a.seeds:
            rng = random.Random(s)
            n_target = max(1, round(len(img_ids) * p / 100.0))
            chosen = set()
            for c in sorted(imgs_of_cat, key=lambda c: len(imgs_of_cat[c])):  # rarest category first
                have = len(imgs_of_cat[c] & chosen)
                pool = sorted(imgs_of_cat[c] - chosen)
                rng.shuffle(pool)
                chosen.update(pool[:max(0, a.min_per_class - have)])
            n_cover = len(chosen)
            rest = [i for i in img_ids if i not in chosen]
            rng.shuffle(rest)
            chosen.update(rest[:max(0, n_target - len(chosen))])
            tag = "p%s_s%d" % (pct_tag(p), s)
            lab_imgs = [im for im in images if im["id"] in chosen]
            unl_imgs = [im for im in images if im["id"] not in chosen]
            if a.max_unlabeled > 0 and len(unl_imgs) > a.max_unlabeled:
                unl_imgs = sorted(rng.sample(unl_imgs, a.max_unlabeled), key=lambda x: x["id"])
                tag += "_u%d" % a.max_unlabeled
            lab_anns = [an for i in sorted(chosen) for an in by_img[i]]
            json.dump(dict(extra, images=lab_imgs, annotations=lab_anns, categories=cats),
                      open(os.path.join(a.out, "labeled_%s.json" % tag), "w"))
            json.dump(dict(extra, images=unl_imgs, annotations=[], categories=cats),
                      open(os.path.join(a.out, "unlabeled_%s.json" % tag), "w"))
            with open(os.path.join(a.out, "split_%s.txt" % tag), "w") as f:
                for im in sorted(lab_imgs, key=lambda x: x["id"]):
                    f.write("%s\t%s\n" % (im["id"], im["file_name"]))
            nimg = Counter(c for c in imgs_of_cat for i in imgs_of_cat[c] if i in chosen)
            nbox = Counter(an["category_id"] for an in lab_anns)
            print("\n%s: %d labeled images (%.2f%%; %d of them to cover every category), %d unlabeled, %d labeled boxes"
                  % (tag, len(lab_imgs), 100.0 * len(lab_imgs) / len(images), n_cover, len(unl_imgs), len(lab_anns)))
            if n_cover > n_target:
                print("  warning: covering every category needs %d images, more than %g%% (%d)" % (n_cover, p, n_target))
            rows = sorted(cat_name, key=lambda c: nbox[c])
            print("  rarest categories (labeled images / boxes): " +
                  ", ".join("%s %d/%d" % (cat_name[c], nimg[c], nbox[c]) for c in rows[:10]))
    print("\nwrote the splits to %s" % a.out)


if __name__ == "__main__":
    main()
