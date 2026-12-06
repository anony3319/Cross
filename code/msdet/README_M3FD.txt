M3FD semi-supervised detection: Unbiased Teacher vs Unbiased Teacher + PLGJCL (visible + infrared)
===================================================================================================
Same official Unbiased Teacher code (Faster R-CNN R50-FPN) and the same settings for both methods.
Two-sensor model, as for FMB: ONE ImageNet ResNet-50 (shared weights) encodes the visible and the infrared
image; at every stage the two maps are fused by a 1x1 convolution initialised to their average; FPN and heads
unchanged.  PLGJCL = PLGJCL-clean on ground-truth box patches (the AODRaw detection setting) + the cross-sensor
JEPA term on aligned res5 cells with the final FMB setting (weight 0.5).

Folder (unzip into $ROOT):
  msdet/detectron2/   detectron2 0.6, pure Python (no compiling; COCO evaluation falls back to pycocotools)
  msdet/plgjcl/       PLGJCL components (the detection version, plus xs.py = the FMB cross-sensor loss)
  msdet/det/          Unbiased Teacher + PLGJCL trainer, two-sensor backbone / data mappers, M3FD configs
    tools/make_m3fd_val.py   validation blocks inside the training part + labelled / unlabelled splits
    tools/check_m3fd.py      login-node check (CPU, ~1 min)
    scripts/run_m3fd.sh      train (validation every 2,500 iterations), then ONE test evaluation

1. Login node, once (env ltp; installs only small Python packages):
     conda activate cross
     pip install fvcore iopath pycocotools omegaconf hydra-core cloudpickle tabulate termcolor yacs
     cd $ROOT/msdet
     wget https://dl.fbaipublicfiles.com/detectron2/ImageNetPretrained/MSRA/R-50.pkl
2. Splits (login node): the folder prep_m3fd.py wrote (it contains train.json and test.json):
     ls ../M3FD/*/train.json
     python det/tools/make_m3fd_val.py --semi ../M3FD/<that folder> --out ../M3FD/semi_val --percent 10 --seeds 0 1
3. Check (login node, CPU):
     cd det
     export M3FD_ROOT=$ROOT/M3FD R50=$(readlink -f ../R-50.pkl)
     PYTHONPATH=$(cd .. && pwd) python tools/check_m3fd.py      # must end with ALL CHECKS PASSED
   (M3FD_ROOT = the --root given to prep_m3fd.py: the folder that holds the visible and infrared folders.
    The list of fuse / fpn / head layers "not found in the checkpoint" is expected: they start from scratch.)
4. GPU (one session per run, inside msdet/det, after the exports of step 3):
     MODE=base SPLIT=p10_s0 bash scripts/run_m3fd.sh > m3fd_base_s0.out 2>&1; exit
     MODE=plg  SPLIT=p10_s0 bash scripts/run_m3fd.sh > m3fd_plg_s0.out 2>&1; exit
   Speed after ~10 min:   grep "eta:" m3fd_base_s0.out | tail -1
   Last line of the .out: val AP / AP50 (EMA teacher, final) and TEST AP / AP50 (one evaluation).
   Ablations: MODE=xsonly (cross-sensor term only), MODE=plgonly (PLGJCL term only).
   Re-running a command resumes training / skips finished parts.
Decisions use the validation blocks only; the test set is evaluated once, on the final teacher.
