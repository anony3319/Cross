"""Two-sensor data mappers (added for M3FD).

Every dataset dict carries "file_name" (visible) and "aux_file_name" (second sensor, same size).
The geometric augmentation (resize, flip) is drawn once and applied to both images, so the two sensors stay
aligned.  The strong view of Unbiased Teacher: its photometric part (colour jitter, grayscale, blur) changes
the visible image only, as UniMatch's colour augmentation does in the FMB runs; its random erasing removes
the same rectangles from both sensors.  The model input is a 6-channel uint8 tensor (visible, aux).
"""
import copy

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

import detectron2.data.detection_utils as utils
import detectron2.data.transforms as T

from ubteacher.data.dataset_mapper import DatasetMapperTwoCropSeparate
from ubteacher.data.transforms.augmentation_impl import GaussianBlur


def read_pair(d, fmt):
    vis = utils.read_image(d["file_name"], format=fmt)
    aux = utils.read_image(d["aux_file_name"], format=fmt)
    if aux.shape[:2] != vis.shape[:2]:  # M3FD pairs are registered and equal in size; resize if not
        aux = np.asarray(Image.fromarray(aux).resize((vis.shape[1], vis.shape[0]), Image.BILINEAR))
    return vis, aux


def to_tensor6(vis, aux):
    return torch.as_tensor(np.ascontiguousarray(np.concatenate([vis, aux], 2).transpose(2, 0, 1)))


class TwoSensorTwoCropMapper(DatasetMapperTwoCropSeparate):
    """Unbiased Teacher's DatasetMapperTwoCropSeparate for two aligned sensors."""

    def __init__(self, cfg, is_train=True):
        super().__init__(cfg, is_train)
        self.photometric = transforms.Compose([
            transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomApply([GaussianBlur([0.1, 2.0])], p=0.5),
        ])
        self.erasing = transforms.Compose([  # Unbiased Teacher's three random erasings
            transforms.RandomErasing(p=0.7, scale=(0.05, 0.2), ratio=(0.3, 3.3), value="random"),
            transforms.RandomErasing(p=0.5, scale=(0.02, 0.2), ratio=(0.1, 6), value="random"),
            transforms.RandomErasing(p=0.3, scale=(0.02, 0.2), ratio=(0.05, 8), value="random"),
        ])

    def __call__(self, dataset_dict):
        dataset_dict = copy.deepcopy(dataset_dict)
        vis, aux = read_pair(dataset_dict, self.img_format)
        utils.check_image_size(dataset_dict, vis)
        aug_input = T.StandardAugInput(vis)
        tfm = aug_input.apply_augmentations(self.augmentation)
        vis_w = np.ascontiguousarray(aug_input.image)
        aux_w = np.ascontiguousarray(tfm.apply_image(aux))
        image_shape = vis_w.shape[:2]

        if not self.is_train:
            dataset_dict.pop("annotations", None)
            dataset_dict["image"] = to_tensor6(vis_w, aux_w)
            return dataset_dict

        if "annotations" in dataset_dict:
            annos = [utils.transform_instance_annotations(obj, tfm, image_shape)
                     for obj in dataset_dict.pop("annotations") if obj.get("iscrowd", 0) == 0]
            for a in annos:
                a.pop("segmentation", None)
                a.pop("keypoints", None)
            inst = utils.annotations_to_instances(annos, image_shape, mask_format=self.mask_format)
            dataset_dict["instances"] = utils.filter_empty_instances(inst)

        vis_s = np.array(self.photometric(Image.fromarray(vis_w.astype("uint8"), "RGB")))
        t = torch.cat([transforms.functional.to_tensor(vis_s), transforms.functional.to_tensor(aux_w)], 0)
        t = self.erasing(t).clamp(0, 1)
        dataset_dict["image"] = (t * 255.0).round().to(torch.uint8)

        dataset_dict_key = copy.deepcopy(dataset_dict)
        dataset_dict_key["image"] = to_tensor6(vis_w, aux_w)
        assert dataset_dict["image"].shape == dataset_dict_key["image"].shape
        return (dataset_dict, dataset_dict_key)


class TwoSensorTestMapper:
    """detectron2's test-time DatasetMapper (resize only) for two aligned sensors."""

    def __init__(self, cfg):
        self.aug = T.ResizeShortestEdge([cfg.INPUT.MIN_SIZE_TEST] * 2, cfg.INPUT.MAX_SIZE_TEST)
        self.fmt = cfg.INPUT.FORMAT

    def __call__(self, dataset_dict):
        d = copy.deepcopy(dataset_dict)
        vis, aux = read_pair(d, self.fmt)
        tfm = self.aug.get_transform(vis)
        d["image"] = to_tensor6(tfm.apply_image(vis), tfm.apply_image(aux))
        d.pop("annotations", None)
        return d
