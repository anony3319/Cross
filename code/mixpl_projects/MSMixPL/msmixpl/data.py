"""Two-sensor data for MixPL on M3FD (added).

Every image entry of the M3FD COCO jsons carries file_name (visible) and aux_file_name (infrared), both relative
to the M3FD root.  The loaded image is a 6-channel array (visible BGR, infrared BGR).  Every augmentation of the
official MixPL pipelines is wrapped in PerSensor: it is drawn ONCE and applied to both sensors (the infrared
image is transformed with exactly the same random draws as the visible one), so the two sensors stay aligned.
Unlabelled images never carry annotations (drop_annotations=True), so no label of an unlabelled image can
reach training.
"""
import copy
import os.path as osp
import random

import mmcv
import numpy as np
import torch
from mmcv.transforms import BaseTransform, Compose

from mmdet.datasets import CocoDataset
from mmdet.registry import DATASETS, TRANSFORMS

M3FD_CLASSES = ('People', 'Car', 'Bus', 'Lamp', 'Motorcycle', 'Truck')


@DATASETS.register_module()
class M3FDTwoSensorDataset(CocoDataset):
    METAINFO = {'classes': M3FD_CLASSES,
                'palette': [(220, 20, 60), (0, 0, 142), (0, 60, 100), (250, 170, 30), (0, 0, 230), (0, 0, 70)]}

    def __init__(self, *args, drop_annotations=False, **kwargs):
        self.drop_annotations = drop_annotations
        super().__init__(*args, **kwargs)

    def parse_data_info(self, raw_data_info):
        info = super().parse_data_info(raw_data_info)
        img_info = raw_data_info['raw_img_info']
        info['aux_path'] = osp.join(self.data_prefix['img'], img_info['aux_file_name'])
        if self.drop_annotations:
            info['instances'] = []
        return info


@TRANSFORMS.register_module()
class LoadTwoSensorImages(BaseTransform):
    """Visible (img_path) + infrared (aux_path) -> results['img'] of shape H x W x 6 (uint8, BGR + BGR)."""

    def transform(self, results):
        vis = mmcv.imread(results['img_path'], flag='color', channel_order='bgr')
        aux = mmcv.imread(results['aux_path'], flag='color', channel_order='bgr')
        if vis is None or aux is None:
            raise FileNotFoundError('cannot read %s or %s' % (results['img_path'], results['aux_path']))
        if aux.shape[:2] != vis.shape[:2]:  # M3FD pairs are registered and equal in size; resize if not
            aux = mmcv.imresize(aux, (vis.shape[1], vis.shape[0]))
        results['img'] = np.concatenate([vis, aux], 2)
        results['img_shape'] = vis.shape[:2]
        results['ori_shape'] = vis.shape[:2]
        return results


def _rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def _set_rng(st):
    random.setstate(st[0])
    np.random.set_state(st[1])
    torch.set_rng_state(st[2])


@TRANSFORMS.register_module()
class PerSensor(BaseTransform):
    """Apply `transforms` (official mmdet transforms) to the visible image, then to the infrared image with the
    same random draws (the random generators are rewound), so both sensors get the identical augmentation.
    Boxes, homography and meta information come from the visible pass."""

    def __init__(self, transforms):
        self.transforms = Compose(transforms)

    def transform(self, results):
        img = results['img']
        assert img.ndim == 3 and img.shape[2] == 6, 'PerSensor expects the 6-channel two-sensor image'
        aux_results = copy.deepcopy({k: v for k, v in results.items() if k != 'img'})
        aux_results['img'] = np.ascontiguousarray(img[..., 3:])
        results['img'] = np.ascontiguousarray(img[..., :3])
        st = _rng_state()
        out = self.transforms(results)
        if out is None:
            return None
        st_end = _rng_state()
        _set_rng(st)
        out_aux = self.transforms(aux_results)
        _set_rng(st_end)
        assert out_aux is not None and out_aux['img'].shape[:2] == out['img'].shape[:2], \
            'the two sensors were augmented differently'
        out['img'] = np.concatenate([out['img'], out_aux['img']], 2)
        return out

    def __repr__(self):
        return self.__class__.__name__ + '(%r)' % self.transforms
