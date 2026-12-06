# Software environment

The versions below are the ones recorded in the training logs of the reported runs (Detectron2 and MMEngine print
them at start-up; see `logs/detection_runs/*/log.txt` and `logs/mixpl_runs/*/*/*.log`).

## Environment 1: segmentation (UniMatch, UniMatch V2) and detection (Unbiased Teacher)

| package | version |
|---|---|
| Python | 3.10 |
| PyTorch / torchvision | 2.5.1 / 0.20.1 (CUDA 12.1 build) |
| NumPy | 1.26.4 |
| Pillow | 10.4.0 |
| OpenCV (cv2) | 4.10.0 |
| fvcore / iopath | 0.1.5.post20221221 / 0.1.10 |
| PyYAML, pycocotools, matplotlib, scipy | any recent version |
| Detectron2 | 0.6, bundled in `code/msdet/detectron2` (pure Python; no compilation, uses torchvision ops) |

```bash
conda create -n cross python=3.10 -y && conda activate cross
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Environment 2: MixPL baseline only

| package | version |
|---|---|
| Python | 3.10 |
| PyTorch | 2.1.2 (CUDA 12.1 build) |
| MMEngine | 0.10.4 |
| MMCV / MMDetection | 2.x / 3.x, as required by the official MixPL code |
| OpenCV | 4.11.0 |

## Hardware

NVIDIA A100 GPUs (40 GB for segmentation; 80 GB for detection with CroSS, which peaks at about 38 GB), one GPU per run.

## Pretrained weights (public)

| file | used by | source |
|---|---|---|
| `pretrained/resnet101.pth` | UniMatch | the ResNet-101 checkpoint released with UniMatch |
| `pretrained/dinov2_small.pth` (`dinov2_vits14_pretrain.pth`) | UniMatch V2 | the DINOv2 ViT-S/14 checkpoint released by Meta |
| `R-50.pkl` | Unbiased Teacher | the Detectron2 ImageNet ResNet-50 (MSRA) checkpoint |
| `resnet50_msra-5891d200.pth` | MixPL | the MMDetection ImageNet ResNet-50 (MSRA) checkpoint |
