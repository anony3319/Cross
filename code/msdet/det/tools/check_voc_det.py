#!/usr/bin/env python3
"""Check the VOC layout detectron2's built-in datasets expect (voc_2007_trainval, voc_2007_test,
voc_2012_trainval) and, if detectron2 is installed, load them the way training will."""

import argparse
import os
import sys

EXPECTED = {("VOC2007", "trainval"): 5011, ("VOC2007", "test"): 4952, ("VOC2012", "trainval"): 11540}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="dir holding VOC2007/ and VOC2012/ (= DETECTRON2_DATASETS)")
    a = p.parse_args()
    ok = True
    for (year, split), n in EXPECTED.items():
        lst = os.path.join(a.root, year, "ImageSets", "Main", split + ".txt")
        if not os.path.exists(lst):
            print("missing", lst)
            ok = False
            continue
        ids = [x.strip() for x in open(lst) if x.strip()]
        miss = [i for i in ids if not os.path.exists(os.path.join(a.root, year, "JPEGImages", i + ".jpg"))
                or not os.path.exists(os.path.join(a.root, year, "Annotations", i + ".xml"))]
        status = "OK" if (len(ids) == n and not miss) else "WRONG"
        ok &= status == "OK"
        print("%s %-8s %5d images (expect %d), %d missing files: %s" % (year, split, len(ids), n, len(miss), status))
    try:
        os.environ["DETECTRON2_DATASETS"] = a.root
        from detectron2.data import DatasetCatalog
        d = DatasetCatalog.get("voc_2007_test")
        print("detectron2 loads voc_2007_test: %d images, %d boxes" % (len(d), sum(len(x["annotations"]) for x in d)))
    except ImportError:
        print("(detectron2 not installed: skipped the loader check)")
    if not ok:
        sys.exit(1)
    print("VOC detection layout OK")


if __name__ == "__main__":
    main()
