"""AODRaw registration for the semi-supervised detection runs (added).

Reads, when AODRAW_ROOT is set:
  AODRAW_IMAGES      image folder (default $AODRAW_ROOT/images_downsampled_srgb)
  AODRAW_SEMI        folder written by tools/make_aodraw_semi.py (default $AODRAW_ROOT/semi)
  AODRAW_TEST_JSON   official test annotations (COCO json) -> dataset "aodraw_test"
  AODRAW_TEST_IMAGES image folder of the test set (default AODRAW_IMAGES)
Every labeled_<tag>.json / unlabeled_<tag>.json in AODRAW_SEMI becomes "aodraw_l_<tag>" / "aodraw_u_<tag>".
"""
import os

from detectron2.data.datasets import register_coco_instances

from .builtin import register_coco_unlabel_instances


def register_aodraw():
    root = os.getenv("AODRAW_ROOT")
    if not root:
        return
    images = os.getenv("AODRAW_IMAGES", os.path.join(root, "images_downsampled_srgb"))
    semi = os.getenv("AODRAW_SEMI", os.path.join(root, "semi"))
    if os.path.isdir(semi):
        for f in sorted(os.listdir(semi)):
            if f.startswith("labeled_") and f.endswith(".json"):
                register_coco_instances("aodraw_l_" + f[8:-5], {}, os.path.join(semi, f), images)
            elif f.startswith("unlabeled_") and f.endswith(".json"):
                register_coco_unlabel_instances("aodraw_u_" + f[10:-5], {}, os.path.join(semi, f), images)
    test = os.getenv("AODRAW_TEST_JSON")
    if test:
        register_coco_instances("aodraw_test", {}, test, os.getenv("AODRAW_TEST_IMAGES", images))


register_aodraw()
