"""M3FD registration (added): visible + infrared detection, COCO jsons written by rwdata/prep_m3fd.py and
tools/make_m3fd_val.py.  Image entries carry file_name (visible) and aux_file_name (infrared), both relative
to M3FD_ROOT.

Reads, when M3FD_ROOT is set:
  M3FD_SEMI   folder with the jsons (default $M3FD_ROOT/semi_val)
Registers  m3fd_l_<tag> / m3fd_u_<tag>  for every labeled_<tag>.json / unlabeled_<tag>.json,
           m3fd_val (val.json) and m3fd_test (test.json).
"""
import json
import os

from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.data.datasets.coco import load_coco_json

from .builtin import load_coco_unlabel_json


def _with_aux(dicts, json_file, root):
    aux = {im["id"]: im["aux_file_name"] for im in json.load(open(json_file))["images"]}
    for d in dicts:
        d["aux_file_name"] = os.path.join(root, aux[d["image_id"]])
    return dicts


def _register(name, json_file, root, unlabeled=False):
    if unlabeled:
        fn = lambda: _with_aux(load_coco_unlabel_json(json_file, root, name), json_file, root)  # noqa: E731
    else:
        fn = lambda: _with_aux(load_coco_json(json_file, root, name), json_file, root)  # noqa: E731
    DatasetCatalog.register(name, fn)
    MetadataCatalog.get(name).set(json_file=json_file, image_root=root, evaluator_type="coco")


def register_m3fd():
    root = os.getenv("M3FD_ROOT")
    if not root:
        return
    semi = os.getenv("M3FD_SEMI", os.path.join(root, "semi_val"))
    if not os.path.isdir(semi):
        return
    for f in sorted(os.listdir(semi)):
        p = os.path.join(semi, f)
        if f.startswith("labeled_") and f.endswith(".json"):
            _register("m3fd_l_" + f[8:-5], p, root)
        elif f.startswith("unlabeled_") and f.endswith(".json"):
            _register("m3fd_u_" + f[10:-5], p, root, unlabeled=True)
        elif f in ("val.json", "test.json"):
            _register("m3fd_" + f[:-5], p, root)


register_m3fd()
