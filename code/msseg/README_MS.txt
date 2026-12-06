Multi-sensor semi-supervised segmentation: two-stream UniMatch and PLGJCL (FMB, MUSES)
=====================================================================================
Built on the same official-UniMatch code as the VOC study (unimatch_plgjcl.py); with plg.enable=false it is
UniMatch line for line, except for the multi-sensor input below and three switches that apply to EVERY method:
bf16 autocast (amp: true), global seeds (seed), and mIoU over the classes present in the test set (FMB: all but
bicycle, which has no test pixels).

Input: the data lists from rwdata (visible  label  second-sensor) are read by dataset/ms.py into one 7-channel
tensor per image: visible (3), second sensor (3), second-sensor validity (1; MUSES event camera covers the centre
47% of the frame, FMB everywhere).  Resize / crop / flip are identical for all; UniMatch's colour augmentation
only touches the visible image; CutMix mixes all channels.
Model (streams: two): ONE ImageNet-pretrained ResNet-101 (shared weights) encodes each sensor; low- and high-level
features are fused by 1x1 convolutions initialised to the average of the two sensors; the DeepLabV3+ decoder is
unchanged.  streams: rgb / aux give the single-sensor rows.

PLGJCL (plg.enable=true) = PLGJCL-clean, the best VOC version (labelled queries, teacher-verified labelled keys,
hard negative mining, U2PL negatives, silhouette lambda, cosine fade, 0.2 weight cap), plus cross-sensor PLGJCL
(plg.xs):
  * aligned-cell positives: the same location seen by the two sensors is a free positive pair.
      xs.mode=contrastive : student embedding of sensor A vs EMA-teacher embedding of sensor B (positive); other
                            cells are negatives, except cells known to share the class (ground truth on labelled
                            images, teacher pseudo-labels >= 0.95 on unlabelled ones)
      xs.mode=jepa        : a predictor maps A's embedding to the teacher's embedding of B; no negatives; EMA
                            target + stop-gradient + variance hinge against collapse   (ablation A4)
    only cells that both sensors see (and that are not padding) are used.
  * cross-sensor class keys (xs.keys): the clean labelled key regions are also embedded from each sensor alone
    (same decoder, same projection head), so the class Gaussians are estimated across sensors.
  * weight xs.weight (0.1) with the same warm-up, capped at xs.weight_ratio (0.1) of the UniMatch loss.

Runs (GPU node, inside this folder; re-running resumes):
  export WEIGHTS=/path/to/resnet101.pth                      # the same file as for VOC
  FMB=$ROOT/FMB
  MUS=$ROOT/MUSES/prep
  DATA=$FMB DATASET=fmb METHOD=unimatch SEED=0 nohup bash run_ms.sh > fmb_unimatch_s0.out 2>&1 &
  DATA=$FMB DATASET=fmb METHOD=plgjcl   SEED=0 nohup bash run_ms.sh > fmb_plgjcl_s0.out 2>&1 &
  Ablations:  no aligned pairs OPTS="plg.xs.pairs=false"   no cross-sensor keys OPTS="plg.xs.keys=false"
  JEPA variant:   OPTS="plg.xs.mode=jepa" ...      single sensor: STREAMS=rgb ...      tuning: EVAL=holdout ...
  Progress:  grep "Iters:" exp/<tag>/train.log | tail -1     Result: grep "FINAL\|MeanIoU" exp/<tag>/train.log
  PLGJCL is active when the Iters lines show loss_plg > 0 (after the first epoch) and loss_xs, xs_cells > 0.

Every run (all methods) ends with a line  ***** FINAL (epoch N) ***** >>>> MeanIoU  : the reported number.
Verified against official UniMatch (commit 0324f3d): dataset/, transform, resnet, utils, ohem identical.

CPU tests (no GPU): cpu_test.py / ddp_cpu_test.py run the script on CPU with GPU calls stubbed.
Tested on Python 3.8 + PyTorch 1.11 (= env ltp) and on PyTorch 2.x.  bf16 autocast is used only if the
GPU/PyTorch supports it (checked at start-up, printed in the log); otherwise full precision, for every method.

Added for the full study:
  run_all_fmb.sh   the complete FMB queue with automatic decisions on the held-out images (see STEPS.txt)
  job_fmb.pbs      PBS job that runs it (edit YOUR_PROJECT)
  train_sup_ms.py  supervised-only baseline (official UniMatch supervised.py + multi-sensor input; same iterations)
  make_results.py  results table from exp/*/result.json
  run_ms.sh        FMB runs evaluate on the held-out images during training and once on the test set at the end
