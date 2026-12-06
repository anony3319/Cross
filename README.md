# CroSS: Cross-Sensor Supervision for Label-Efficient Visible–Infrared Robot Perception

Code, configurations, data splits, training logs and per-run results for the RA-L submission
*"Your Second Camera Is a Free Teacher: Label-Efficient Cross-Sensor Robot Perception"*.

CroSS is a **training-only** objective added to existing semi-supervised frameworks. A robot's visible and infrared
cameras observe the same scene at the same moment, so each camera supervises the other:

1. **Cross-sensor prediction.** At every aligned location, the student's features of one camera predict the EMA
   teacher's features of the other camera (no labels, no negatives; variance hinge against collapse).
2. **Class-level contrast guided by pseudo-labels.** Regions (segmentation) or RoI features (detection) are pulled
   towards Gaussian summaries of teacher-verified class keys, with mined hard negatives and self-adaptive size thresholds.

Both terms are removed after training: the deployed network is the framework's own, with unchanged speed and size.

## Results (test set, mean of two labelled splits)

| Task | Framework | Labels | Baseline | + CroSS | Gain |
|---|---|---|---|---|---|
| FMB segmentation (mIoU) | UniMatch (DeepLabV3+ R-101) | 5 % | 48.27 | **48.74** | +0.47 |
| FMB segmentation (mIoU) | UniMatch (DeepLabV3+ R-101) | 10 % | 52.51 | **53.15** | +0.64 |
| FMB segmentation (mIoU) | UniMatch V2 (DINOv2-S + DPT) | 10 % | 64.15 | **65.03** | +0.87 |
| M3FD detection (AP / AP50) | Unbiased Teacher (Faster R-CNN R-50-FPN) | 10 % | 19.21 / 38.50 | **19.46 / 39.36** | +0.26 / +0.86 |
| M3FD detection (AP / AP50) | MixPL (reference) | 10 % | 16.30 / 34.05 | | |

With 10 % of the labels, UniMatch V2 + CroSS (65.03) is well above a fully supervised DeepLabV3+ trained on all labels
(61.07). On M3FD, CroSS is better than Unbiased Teacher in all four run-level comparisons, in AP and AP50, and produces
7 % fewer false positives at a score threshold of 0.5 (6,383 -> 5,938) while finding as many objects. In low light
(visible image darkened to 25 %), the gains grow to +1.45 mIoU for UniMatch V2 and +1.16 AP50 for Unbiased Teacher.

**Proof.** Every number above and in the paper (all five tables, the false-positive counts, the per-class gains quoted
in the text and the per-frame statistics of Fig. 2, the video and the project page) is recomputed from the released
per-run files and checked against the printed value in seconds, without a GPU:

```bash
python results_reported/verify_numbers.py                          # ends with ALL CHECKS PASSED
python results_reported/verify_numbers.py --tex path/to/tables.tex  # also checks the paper's LaTeX macros
```

---------------------------------------------------------------------------------------------------------------------

## 1. Repository layout

```
README.md            this file: setup, data, splits, commands
ENVIRONMENT.md       exact package versions, install commands, pretrained weights
REPRODUCE.md         the exact command behind every table of the paper (main results, ablations, baselines)
LOGS.md              index of every training run (reported and development) and the table that uses it
env_cross.yml        exact conda environment of the main experiments (conda env create -f env_cross.yml)
env_mixpl.yml        exact conda environment of the MixPL baseline
requirements.txt     pip requirements of the main environment
data_prep/           dataset preparation: label conversion, block splits, labelled / unlabelled lists
data_splits/         the exact image lists used in the paper (see data_splits/README.md)
code/msseg/          segmentation: UniMatch and UniMatch V2 with CroSS (FMB)
code/msdet/          detection: Unbiased Teacher with CroSS (M3FD), bundled Detectron2 0.6 (pure Python)
code/mixpl_projects/ MixPL adapted to two sensors (reference baseline, MMDetection project)
results_reported/    the runs reported in the paper: config, training log, validation and test results
logs/                every training run of the project, job console output, per-frame test comparisons
tools_paper/         scripts that build the paper's tables, figures, video and project page from the logs
webpage/             template of the project page (filled by tools_paper/build_webpage.py)
```

## 2. Environment setup

Two conda environments. Full details and versions: **ENVIRONMENT.md**. The exact exported environments are
`env_cross.yml` and `env_mixpl.yml` (`conda env create -f env_cross.yml`); the commands below install the same versions.

**Main environment** (UniMatch, UniMatch V2, Unbiased Teacher, CroSS):

```bash
conda create -n cross python=3.10 -y && conda activate cross
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
# Detectron2 is bundled in code/msdet/detectron2 (pure Python, no compilation):
export PYTHONPATH=$(pwd)/code/msdet:$PYTHONPATH
```

**MixPL environment** (reference baseline only):

```bash
conda create -n mixpl python=3.10 -y && conda activate mixpl
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu121
# MMEngine 0.10.4, with MMCV and MMDetection installed as in the official MixPL instructions;
# then use the official MixPL code with code/mixpl_projects as its projects/ folder
```

**Pretrained weights** (all public):

| file | used by | where it goes |
|---|---|---|
| ResNet-101 ImageNet checkpoint released with UniMatch | UniMatch | `code/msseg/pretrained/resnet101.pth` |
| DINOv2 ViT-S/14 (`dinov2_vits14_pretrain.pth`, Meta) | UniMatch V2 | `code/msseg/pretrained/dinov2_small.pth` |
| Detectron2 ImageNet ResNet-50 (`R-50.pkl`, MSRA) | Unbiased Teacher | any path, passed as `R50=` |
| MMDetection ImageNet ResNet-50 (`resnet50_msra-5891d200.pth`) | MixPL | any path, passed as `--ckpt` |

Hardware: one NVIDIA A100 per run (40 GB for segmentation, 80 GB for detection with CroSS).

## 3. Data

Both datasets are public; download them from their official pages and place them under one root:

```
$ROOT/FMB/   train/{Visible,Infrared,Label}  test/{Visible,Infrared,Label}     (1,220 train + 280 test pairs, 14 classes)
$ROOT/M3FD/  visible, infrared and XML annotation folders (names detected automatically)   (4,200 pairs, 6 classes)
```

Downloads (official, free): **FMB** from https://github.com/JinyuanLiu-CV/SegMiF (Google Drive or Baidu links in its
README; unzip `train/` and `test/` into `$ROOT/FMB/`), **M3FD** from https://github.com/JinyuanLiu-CV/TarDAL (section
"M3FD Dataset"; put the downloaded folders into `$ROOT/M3FD/`).

* **FMB** (Liu et al., ICCV 2023): registered visible–infrared urban scenes by day and by night, pixel labels.
  mIoU is computed over the 13 classes that appear in the test set (bicycle has no test pixels).
* **M3FD** (Liu et al., CVPR 2022): registered visible–infrared driving scenes, boxes for People, Car, Bus, Lamp,
  Motorcycle and Truck.

### 3.1 Preprocessing and splits

Both datasets are video sequences, so neighbouring frames are near-duplicates, and whole blocks of consecutive frames
are held out. **M3FD** (no official split): test and validation sets are blocks, the guard frames around each block are
removed from training, and the nearest training frame is 11 frames from any validation or test frame. **FMB**: the
official test set (280 pairs, short segments of the driving sequences) is kept; 122 validation pairs are cut out of the
training sequences as segments with the same length distribution, and the labelled / unlabelled sets are drawn from the
remaining 1,098 pairs. Zero overlap between all sets is checked by `verify_numbers.py`. The test set is used only for
the single final evaluation.

**FMB**: first convert the labels (writes `train/LabelTid` and `test/LabelTid`: 0..13, 255 = ignore; the random
lists it also writes to `splits_random/` are not used), then make the block splits used in the paper:

```bash
python data_prep/prep_fmb.py        --root $ROOT/FMB --out $ROOT/FMB/splits_random                     # label conversion
python data_prep/prep_fmb_blocks.py --root $ROOT/FMB --out $ROOT/FMB/splits_blk      --labeled 122    --seeds 0 1   # 10 %
python data_prep/prep_fmb_blocks.py --root $ROOT/FMB --out $ROOT/FMB/splits_blk_p5   --labeled 61     --seeds 0 1   #  5 %
python data_prep/prep_fmb_blocks.py --root $ROOT/FMB --out $ROOT/FMB/splits_blk_full --labeled 100000 --seeds 0 1   # all labels
```

Faster and exact: copy the released lists instead, `cp -r data_splits/FMB/* $ROOT/FMB/` and
`cp -r data_splits/M3FD/semi_val $ROOT/M3FD/` (the label conversion above is still needed for FMB).
Each output folder holds `test.txt` (the official 280 test pairs), `holdout.txt` (validation blocks) and
`s0/`, `s1/` with `labeled.txt` and `unlabeled.txt` (one line per pair: `visible label infrared`).

**M3FD** (COCO conversion, test blocks, then validation blocks and labelled / unlabelled sets inside the training part):

```bash
python data_prep/prep_m3fd.py --root $ROOT/M3FD --out $ROOT/M3FD/semi --percent 10 --seeds 0 1
python code/msdet/det/tools/make_m3fd_val.py --semi $ROOT/M3FD/semi --out $ROOT/M3FD/semi_val --percent 10 --seeds 0 1
```

Output in `semi_val/`: `test.json`, `val.json`, `labeled_p10_s{0,1}.json`, `unlabeled_p10_s{0,1}.json`, and the
image lists `val_split.txt` and `split_p10_s{0,1}.txt` (labelled images). Both scripts are deterministic (fixed split
seeds), so they regenerate exactly the M3FD splits used in the paper.

### 3.2 Splits and seeds used in the paper

| | FMB | M3FD |
|---|---|---|
| test | 280 pairs (official test set) | 800 images (test blocks) |
| validation | `holdout.txt` (blocks of the training set) | 390 images (`val.json`) |
| labelled, 10 % | 122 pairs per split | 285 images per split |
| labelled, 5 % | 61 pairs per split | |
| unlabelled | all remaining training pairs | all remaining training images |
| labelled splits | `s0`, `s1` | `p10_s0`, `p10_s1` |
| seeds | split seed = training seed = 0 / 1 | split seed = training seed = 0 / 1 |

The released lists are in `data_splits/`; copying them into the dataset folders reproduces the exact images used.
Every run also records the list files it read in its `config.yaml` (`labeled_id_path`, `unlabeled_id_path`,
`val_list`, `test_list`, or `DATASETS` for detection).

## 4. Reproducing the paper

**REPRODUCE.md** gives the exact command for every table. In short:

| paper | what | command (details in REPRODUCE.md) |
|---|---|---|
| Table I | FMB: UniMatch, UniMatch V2, each + CroSS, 5 % and 10 % labels, supervised reference | `bash run_blk_fmb.sh`, `bash run_blk2_fmb.sh`, `bash run_final_fmb.sh` in `code/msseg` |
| Table II | M3FD: MixPL, Unbiased Teacher, + CroSS | `scripts/run_m3fd.sh` (MODE=base / v2pseudo) in `code/msdet/det`; MixPL: `train_m3fd.py` |
| Table III | run-level comparisons (three share the burn-in checkpoint) | `scripts/study_v2.sh full ctl` and the split-1 commands |
| Table IV | contribution of each term (ablation) | ablation commands under Table I in REPRODUCE.md |
| Table V | detection design choices | `scripts/study_v2.sh fullc10 fullsc fullL5 fulldh` |
| Fig. 2, video, page | test-set comparisons | `tools_paper/run_slider.sh`, `make_qual_fig.py`, `make_video_v2.py`, `build_webpage.py` |

Every run writes its configuration, training log and final results; re-running a command resumes from the last
checkpoint and skips finished work. Each run evaluates the test set **once**, at the end, on the final model.

**Baselines and ablations included.** UniMatch, UniMatch V2, Unbiased Teacher and MixPL (two-sensor versions),
supervised training on the labelled images and on all labels, a visible-camera-only UniMatch, cross-sensor
prediction only, class-level contrast only, and the detection design variants (loss caps, queues, size target,
placement of the terms).

## 5. Logs as proof

* `results_reported/` holds, for every run in the paper: `config.yaml`, the full training log, `metrics.json`,
  validation results and the single test evaluation (`test/eval_results.json` for detection, `result.json` for
  segmentation).
* `logs/` holds every training run of the project (reported and development) with its configuration and log,
  the console output of the job scripts, and per-frame test comparisons (`logs/per_frame_comparisons/`).
* **LOGS.md** maps each run to the table that uses it.
* `python results_reported/verify_numbers.py` recomputes the paper's numbers from these files.

## 6. Licences

Built on UniMatch and UniMatch V2 (MIT), Unbiased Teacher (MIT), Detectron2 (Apache-2.0) and MixPL (Apache-2.0); their
licence files are kept in the respective folders. FMB and M3FD are distributed by their authors under their own terms
and are not included.
