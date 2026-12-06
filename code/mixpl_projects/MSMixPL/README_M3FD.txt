M3FD semi-supervised detection: MixPL vs MixPL + PLGJCL (visible + infrared)
=============================================================================
Official MixPL code (Chen et al., arXiv 2312.07006; mmdetection 3.2, as uploaded), Faster R-CNN R50-FPN with the
official MixPL Faster R-CNN settings (pseudo Mixup, pseudo Mosaic 400-800, erasing, cache 8, threshold 0.7,
unsupervised weight 2, EMA hook, SGD lr 0.01 constant).  Added in projects/MSMixPL (nothing else is changed):
  msmixpl/data.py    M3FD dataset (visible + infrared paths; unlabelled images carry NO annotations),
                     6-channel loading, PerSensor: every augmentation drawn once and applied to both sensors
  msmixpl/model.py   two-sensor backbone (ONE shared MSRA caffe ResNet-50, stage-wise 1x1 fusion initialised to the
                     average; as the FMB models and the Unbiased Teacher M3FD runs), 6-channel preprocessing,
                     MixPL's image buffers with 6 channels, PLGJCL terms (off for MODE=base):
                       PLGJCL-clean on ground-truth box patches (settings of the Unbiased Teacher M3FD runs)
                       cross-sensor JEPA on aligned res5 cells of the pseudo-Mixup student batch (weight 0.5)
                     one fix for both methods: degenerate pseudo-boxes after Mixup/Mosaic are dropped with MixPL's
                     own min_pseudo_bbox_wh rule (they gave a -inf box target, i.e. NaN loss).
  configs/msmixpl_faster-rcnn_m3fd.py   M3FD scales (test 640 short side, as the UT runs; training jitter
                     320-960 = MixPL's 0.5x-1.5x), one GPU: 2 labelled + 8 unlabelled per iteration (MixPL's 1:4),
                     20,000 iterations, mixed precision.
  train_m3fd.py      train, validation every 2,000 iterations, then the final teacher on val and ONCE on test;
                     work_dirs/m3fd_mixpl_<MODE>_<SPLIT>/result.json
Same splits as the Unbiased Teacher runs (M3FD/semi_val from msdet/det/tools/make_m3fd_val.py).

1. Login node, once: the mmdet environment and resnet50_msra-5891d200.pth (commands sent in the chat).
2. Login node check (CPU, a few minutes; needs M3FD/semi_val):
     cd $ROOT/MixPL-main
     conda activate mixpl
     export M3FD_ROOT=$ROOT/M3FD CKPT=$ROOT/ckpt/resnet50_msra-5891d200.pth
     python projects/MSMixPL/train_m3fd.py --check --mode plg --split p10_s0 --root $M3FD_ROOT --ckpt $CKPT \
       --iters 4 --batch 5 --workers 0 --work-dir /tmp/mixpl_check 2>&1 | grep -v -i warn | tail -25
   It must print 4 "Iter(train)" lines with finite losses (loss_xs, mosaic_* from iteration 3) and val/test numbers
   (near 0 after 4 iterations: expected).
3. GPU, one session per run (8 CPUs, 32 GB, 1 A100), after the exports of step 2:
     MODE=base SPLIT=p10_s0 bash projects/MSMixPL/run_m3fd_mixpl.sh; exit
     MODE=plg  SPLIT=p10_s0 bash projects/MSMixPL/run_m3fd_mixpl.sh; exit
   (then p10_s1).  Speed after ~10 min:  grep "Iter(train)" work_dirs/m3fd_mixpl_base_p10_s0/run.out | tail -1
   Last line: val AP / AP50 (teacher) and TEST AP / AP50 (one evaluation).
