"""Two-sensor version of UniMatch's SemiDataset (dataset/semi.py), for FMB (visible + infrared) and
MUSES (frame camera + events).

List lines:  <visible image> <label> <second-sensor image>   (paths relative to data_root)

Every sample is returned as ONE 7-channel tensor, so the rest of the official training code (CutMix
on images, the model call, the teacher) works unchanged:
    channels 0-2  visible image, ImageNet-normalised (as in UniMatch)
    channels 3-5  second sensor, ImageNet-normalised
    channel  6    1 where the second sensor sees this pixel, else 0 (MUSES: the event camera covers
                  the centre of the frame; FMB: everywhere).  Not an input to the network.
Geometric augmentation (resize, crop, flip) is applied identically to all of them.  The strong
photometric augmentation of UniMatch (colour jitter, grayscale, blur) is applied to the visible image
only; CutMix is applied to all channels by the training code.
"""
import math
import os
import random
from copy import deepcopy

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

from dataset.transform import blur, obtain_cutmix_box

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def event_lut(clip=16.0):
    """Event counts (0, 1, 2, ...) -> 0..255 on a log scale; counts >= clip saturate."""
    return [min(255, int(round(255.0 * math.log1p(v) / math.log1p(clip)))) for v in range(256)]


def to_tensor_norm(img):
    return transforms.Normalize(MEAN, STD)(transforms.ToTensor()(img))


class MSSemiDataset(Dataset):
    def __init__(self, cfg, mode, size=None, id_path=None, nsample=None):
        self.root = cfg['data_root']
        self.mode = mode
        self.size = size
        self.aux_type = cfg.get('aux_type', 'image')  # image (infrared) | event
        self.lut = event_lut(float(cfg.get('event_clip', 16))) if self.aux_type == 'event' else None
        self.valid = None
        if cfg.get('aux_valid_mask'):
            self.valid = Image.open(cfg['aux_valid_mask']).convert('L')
        with open(id_path, 'r') as f:
            self.ids = [l for l in f.read().splitlines() if l.strip()]
        if mode == 'train_l' and nsample is not None:
            self.ids *= math.ceil(nsample / len(self.ids))
            self.ids = self.ids[:nsample]

    def _load(self, line):
        v, m, a = line.split(' ')[:3]
        img = Image.open(os.path.join(self.root, v)).convert('RGB')
        mask = Image.fromarray(np.array(Image.open(os.path.join(self.root, m))))
        aux = Image.open(os.path.join(self.root, a)).convert('RGB')
        if self.lut is not None:
            aux = aux.point(self.lut * 3)
        if aux.size != img.size:
            aux = aux.resize(img.size, Image.BILINEAR)
        if self.valid is not None:
            val = self.valid if self.valid.size == img.size else self.valid.resize(img.size, Image.NEAREST)
        else:
            val = Image.new('L', img.size, 255)
        return img, mask, aux, val

    @staticmethod
    def _stack(img, aux, val):
        v = torch.from_numpy((np.array(val) > 127).astype(np.float32))[None]
        return torch.cat([to_tensor_norm(img), to_tensor_norm(aux), v])

    def __getitem__(self, item):
        img, mask, aux, val = self._load(self.ids[item])

        if self.mode == 'val':
            return self._stack(img, aux, val), torch.from_numpy(np.array(mask)).long(), self.ids[item]

        # resize (0.5-2.0 of the long side), crop, flip: identical for all inputs (= UniMatch transforms)
        w, h = img.size
        long_side = random.randint(int(max(h, w) * 0.5), int(max(h, w) * 2.0))
        if h > w:
            oh, ow = long_side, int(1.0 * w * long_side / h + 0.5)
        else:
            ow, oh = long_side, int(1.0 * h * long_side / w + 0.5)
        img, aux = img.resize((ow, oh), Image.BILINEAR), aux.resize((ow, oh), Image.BILINEAR)
        mask, val = mask.resize((ow, oh), Image.NEAREST), val.resize((ow, oh), Image.NEAREST)

        ignore_value = 254 if self.mode == 'train_u' else 255
        size = self.size
        padw, padh = max(size - ow, 0), max(size - oh, 0)
        img = ImageOps.expand(img, border=(0, 0, padw, padh), fill=0)
        aux = ImageOps.expand(aux, border=(0, 0, padw, padh), fill=0)
        val = ImageOps.expand(val, border=(0, 0, padw, padh), fill=0)
        mask = ImageOps.expand(mask, border=(0, 0, padw, padh), fill=ignore_value)
        w, h = img.size
        x, y = random.randint(0, w - size), random.randint(0, h - size)
        box = (x, y, x + size, y + size)
        img, aux, val, mask = img.crop(box), aux.crop(box), val.crop(box), mask.crop(box)
        if random.random() < 0.5:
            img, aux = img.transpose(Image.FLIP_LEFT_RIGHT), aux.transpose(Image.FLIP_LEFT_RIGHT)
            val, mask = val.transpose(Image.FLIP_LEFT_RIGHT), mask.transpose(Image.FLIP_LEFT_RIGHT)

        if self.mode == 'train_l':
            return self._stack(img, aux, val), torch.from_numpy(np.array(mask)).long()

        img_w, img_s1, img_s2 = deepcopy(img), deepcopy(img), deepcopy(img)
        if random.random() < 0.8:
            img_s1 = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(img_s1)
        img_s1 = transforms.RandomGrayscale(p=0.2)(img_s1)
        img_s1 = blur(img_s1, p=0.5)
        cutmix_box1 = obtain_cutmix_box(img_s1.size[0], p=0.5)
        if random.random() < 0.8:
            img_s2 = transforms.ColorJitter(0.5, 0.5, 0.5, 0.25)(img_s2)
        img_s2 = transforms.RandomGrayscale(p=0.2)(img_s2)
        img_s2 = blur(img_s2, p=0.5)
        cutmix_box2 = obtain_cutmix_box(img_s2.size[0], p=0.5)

        mask = torch.from_numpy(np.array(mask)).long()
        ignore_mask = torch.zeros_like(mask)
        ignore_mask[mask == 254] = 255

        return (self._stack(img_w, aux, val), self._stack(img_s1, aux, val), self._stack(img_s2, aux, val),
                ignore_mask, cutmix_box1, cutmix_box2)

    def __len__(self):
        return len(self.ids)
