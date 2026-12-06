"""Class-wise patches for segmentation and detection.

Segmentation: for every class c in an image's (ground-truth or pseudo) label
map, find the external contours of the binary mask with OpenCV (Suzuki-Abe
border following), take each contour's bounding box,
cover the box with fixed-size s x s windows, suppress overlapping windows per
class with NMS, and multiply each window with the class mask so that pixels of
other classes are blackened. The foreground fraction (class pixels / s^2) is
what the stochastic-approximation threshold is applied to.

Detection: boxes are already available, so each (ground-truth or pseudo) box
is cropped and resized to s x s with RoIAlign; its "fraction" is box area over
image area (equivalently, the box area l x b).
"""

from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
import torch
from torchvision.ops import nms, roi_align


def _tile_box(x: int, y: int, w: int, h: int, s: int, H: int, W: int) -> List[List[int]]:
    """s x s windows (x0, y0, x1, y1) covering box (x, y, w, h) inside an H x W image."""
    def starts(lo, length, limit):
        if length <= s:
            c = lo + length / 2.0
            return [int(round(min(max(c - s / 2.0, 0), limit - s)))]
        out = list(range(lo, lo + length - s + 1, s))
        if out[-1] + s < lo + length:
            out.append(lo + length - s)
        return [min(max(v, 0), limit - s) for v in out]

    return [[x0, y0, x0 + s, y0 + s] for y0 in starts(y, h, H) for x0 in starts(x, w, W)]


@torch.no_grad()
def extract_seg_patches(
    images: torch.Tensor,
    label_maps: torch.Tensor,
    patch_size: int,
    fill_value: torch.Tensor,
    ignore_index: int = 255,
    include_background: bool = True,
    max_per_class_per_image: int = 3,
    nms_iou: float = 0.5,
    min_region_px: int = 64,
    num_classes: Optional[int] = None,
) -> Dict[str, torch.Tensor]:
    """images [B, 3, H, W] (normalised), label_maps [B, H, W] long.

    Returns dict with patches [P, 3, s, s], masks [P, 1, s, s] (0/1 float),
    labels [P], fracs [P], img_idx [P]. fill_value [3] is the normalised value
    of a black pixel.
    """
    s = patch_size
    B, _, H, W = images.shape
    dev = images.device
    if H < s or W < s:  # pad so every window fits
        ph, pw = max(0, s - H), max(0, s - W)
        images = torch.cat([images, fill_value.view(1, 3, 1, 1).expand(B, 3, H, pw).to(images)], 3) if pw else images
        images = torch.cat([images, fill_value.view(1, 3, 1, 1).expand(B, 3, ph, W + pw).to(images)], 2) if ph else images
        label_maps = torch.nn.functional.pad(label_maps, (0, pw, 0, ph), value=ignore_index)
        B, _, H, W = images.shape

    lab_np = label_maps.cpu().numpy()
    windows, labels, img_idx, fracs = [], [], [], []
    for b in range(B):
        lab = lab_np[b]
        classes = np.unique(lab)
        for c in classes.tolist():
            if c == ignore_index or (c == 0 and not include_background):
                continue
            if num_classes is not None and c >= num_classes:
                continue
            binary = (lab == c).astype(np.uint8)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cand = []
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                if int(binary[y:y + h, x:x + w].sum()) < min_region_px:
                    continue
                cand.extend(_tile_box(x, y, w, h, s, H, W))
            if not cand:
                continue
            cand = torch.tensor(cand, dtype=torch.float32)
            # integral image -> class pixel count of every window
            ii = np.pad(binary.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
            x0, y0, x1, y1 = (cand[:, k].long().numpy() for k in range(4))
            cnt_px = ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
            score = torch.from_numpy(cnt_px.astype(np.float32)) / float(s * s)
            keep = nms(cand, score, nms_iou)[:max_per_class_per_image]
            for k in keep.tolist():
                windows.append(cand[k].long().tolist())
                labels.append(c)
                img_idx.append(b)
                fracs.append(float(score[k]))

    n = len(windows)
    if n == 0:
        return {
            "patches": images.new_zeros(0, 3, s, s),
            "masks": images.new_zeros(0, 1, s, s),
            "labels": torch.zeros(0, dtype=torch.long, device=dev),
            "fracs": torch.zeros(0, device=dev),
            "img_idx": torch.zeros(0, dtype=torch.long, device=dev),
        }
    patches, masks = [], []
    for (x0, y0, x1, y1), c, b in zip(windows, labels, img_idx):
        m = (label_maps[b, y0:y1, x0:x1] == c).to(images.dtype)[None]
        p = images[b, :, y0:y1, x0:x1]
        patches.append(p * m + fill_value.view(3, 1, 1).to(images) * (1 - m))
        masks.append(m)
    return {
        "patches": torch.stack(patches),
        "masks": torch.stack(masks),
        "labels": torch.tensor(labels, dtype=torch.long, device=dev),
        "fracs": torch.tensor(fracs, device=dev),
        "img_idx": torch.tensor(img_idx, dtype=torch.long, device=dev),
    }


@torch.no_grad()
def extract_box_patches(
    images: torch.Tensor,
    boxes: Sequence[torch.Tensor],
    classes: Sequence[torch.Tensor],
    image_sizes: Sequence[Sequence[int]],
    patch_size: int,
) -> Dict[str, torch.Tensor]:
    """images [B, C, H, W] normalised (padded batch; C = 3, or 6 for two sensors); boxes[i] [K_i, 4] xyxy."""
    dev = images.device
    rois, labels, fracs, img_idx = [], [], [], []
    for b, (bx, cl, (h, w)) in enumerate(zip(boxes, classes, image_sizes)):
        if bx.numel() == 0:
            continue
        bx = bx.to(dev).float()
        rois.append(torch.cat([torch.full((bx.shape[0], 1), float(b), device=dev), bx], 1))
        labels.append(cl.to(dev).long())
        area = (bx[:, 2] - bx[:, 0]).clamp(min=0) * (bx[:, 3] - bx[:, 1]).clamp(min=0)
        fracs.append(area / float(h * w))
        img_idx.append(torch.full((bx.shape[0],), b, dtype=torch.long, device=dev))
    s = patch_size
    if not rois:
        return {
            "patches": images.new_zeros(0, images.shape[1], s, s),
            "masks": images.new_zeros(0, 1, s, s),
            "labels": torch.zeros(0, dtype=torch.long, device=dev),
            "fracs": torch.zeros(0, device=dev),
            "img_idx": torch.zeros(0, dtype=torch.long, device=dev),
        }
    rois = torch.cat(rois)
    patches = roi_align(images.float(), rois, output_size=(s, s), spatial_scale=1.0,
                        sampling_ratio=2, aligned=True).to(images.dtype)
    return {
        "patches": patches,
        "masks": torch.ones(patches.shape[0], 1, s, s, device=dev, dtype=images.dtype),
        "labels": torch.cat(labels),
        "fracs": torch.cat(fracs),
        "img_idx": torch.cat(img_idx),
    }


def select(d: Dict[str, torch.Tensor], idx: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {k: v[idx] for k, v in d.items()}


def cap_patches_balanced(labels: torch.Tensor, max_n: int,
                         generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """Indices of at most max_n patches, taken round-robin over classes in random order,
    so a batch dominated by background or one large class still contrasts every class."""
    n = labels.numel()
    if n <= max_n:
        return torch.arange(n, device=labels.device)
    perm = torch.randperm(n, generator=generator).to(labels.device)
    lab = labels[perm]
    rank_in_class = torch.zeros(n, dtype=torch.long, device=labels.device)
    for c in lab.unique():
        sel = (lab == c).nonzero(as_tuple=True)[0]
        rank_in_class[sel] = torch.arange(sel.numel(), device=labels.device)
    order = torch.argsort(rank_in_class * (n + 1) + torch.arange(n, device=labels.device))
    return perm[order[:max_n]]
