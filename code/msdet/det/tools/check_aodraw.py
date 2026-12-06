#!/usr/bin/env python3
"""Check an AODRaw COCO json against the image folder before any GPU time is spent.

Prints images / boxes / categories, checks that image files exist, and checks that the image sizes in the json
match the actual files (the annotations must belong to the image version you train on: 6000x4000 originals vs
2000x1333 down-sampled). If the sizes differ by one common factor, --write-rescaled writes a json whose boxes
and sizes are scaled to the actual images.

usage:
  python tools/check_aodraw.py --json /data/aodraw/annotations/train.json --images /data/aodraw/images_downsampled_srgb
"""
import argparse
import json
import os
import random
from collections import Counter

from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--n-size", type=int, default=50, help="images whose size is checked")
    ap.add_argument("--write-rescaled", default="")
    a = ap.parse_args()
    d = json.load(open(a.json))
    ims, anns, cats = d["images"], d.get("annotations", []), d["categories"]
    print("%s: %d images, %d boxes, %d categories" % (a.json, len(ims), len(anns), len(cats)))
    cnt = Counter(an["category_id"] for an in anns)
    name = {c["id"]: c["name"] for c in cats}
    order = sorted(name, key=lambda c: -cnt[c])
    print("most frequent: " + ", ".join("%s %d" % (name[c], cnt[c]) for c in order[:8]))
    print("least frequent: " + ", ".join("%s %d" % (name[c], cnt[c]) for c in order[-8:]))

    missing = [im["file_name"] for im in ims if not os.path.exists(os.path.join(a.images, im["file_name"]))]
    print("image files missing: %d of %d%s" % (len(missing), len(ims), (" (e.g. %s)" % missing[0]) if missing else ""))
    rng = random.Random(0)
    sample = [im for im in rng.sample(ims, min(a.n_size, len(ims)))
              if os.path.exists(os.path.join(a.images, im["file_name"]))]
    ratios = []
    for im in sample:
        w, h = Image.open(os.path.join(a.images, im["file_name"])).size
        ratios.append((w / im["width"], h / im["height"]))
    if ratios:
        bad = [r for r in ratios if abs(r[0] - 1) > 0.01 or abs(r[1] - 1) > 0.01]
        print("size check on %d images: %d differ from the json" % (len(ratios), len(bad)))
        if bad:
            rx = sorted(r[0] for r in ratios)[len(ratios) // 2]
            ry = sorted(r[1] for r in ratios)[len(ratios) // 2]
            print("  median actual/json scale: x %.4f, y %.4f -> the json describes another image version" % (rx, ry))
            if a.write_rescaled:
                for im in ims:
                    im["width"], im["height"] = round(im["width"] * rx), round(im["height"] * ry)
                for an in anns:
                    x, y, w, h = an["bbox"]
                    an["bbox"] = [x * rx, y * ry, w * rx, h * ry]
                    if "area" in an:
                        an["area"] = an["area"] * rx * ry
                    an.pop("segmentation", None)
                json.dump(d, open(a.write_rescaled, "w"))
                print("  wrote %s with boxes scaled to the actual images" % a.write_rescaled)
    out = sum(1 for an in anns if an["bbox"][2] <= 0 or an["bbox"][3] <= 0)
    print("degenerate boxes (width or height <= 0): %d" % out)
    print("OK" if not missing and (not ratios or not [r for r in ratios if abs(r[0] - 1) > 0.01]) else "CHECK THE ISSUES ABOVE")


if __name__ == "__main__":
    main()
