# Reproducing every table

Each run's exact configuration is saved next to its result (`results_reported/*/<run>/config.yaml`), so the configuration
files are the ground truth; the commands below regenerate them. Re-running a command resumes from the last checkpoint
and skips finished work. Every run evaluates the test set **once**, at the end, on the final model (EMA teacher where
the framework has one); all design decisions used the validation blocks only.

Set once (GPU node):

```bash
export ROOT=/path/to/workspace            # contains FMB/, M3FD/ (with the splits of data_splits/) and code/
conda activate cross                        # environment of ENVIRONMENT.md (Python 3.10, PyTorch 2.5.1)
```

---------------------------------------------------------------------------------------------------------------------

## Table I: FMB segmentation (and Table IV: contribution of each term)

Inside `code/msseg`. The runs were made with the three queue scripts below, which are included unchanged; each one
skips finished runs and resumes unfinished ones.

```bash
export DATA=$ROOT/FMB DATASET=fmb EVALDIR=splits_blk WEIGHTS=$(readlink -f pretrained/resnet101.pth) \
       DINO=$(readlink -f pretrained/dinov2_small.pth)
bash run_blk_fmb.sh     # fmb_blk_unimatch_s0, fmb_blk_D_s0                       10 % labels, split 0
bash run_blk2_fmb.sh    # fmb_blk_unimatch_s1, fmb_blk_D_s1, labelled-only and visible-only references
bash run_final_fmb.sh   # UniMatch V2 (both splits), all 5 % runs, cross-sensor-only at 5 %, supervised with all labels
```

The remaining Table IV runs use the same runner with the options below (also recorded in each run's `config.yaml`):

```bash
D="plg.weight_ratio=0 plg.xs.weight_ratio=0 plg.xs.weight=0.5 plg.xs.mode=jepa"     # the CroSS setting
run() { TAG=$1; shift; env TAG=$TAG "$@" bash run_ms.sh > $TAG.out 2>&1; }
for s in 0 1; do
  run fmb_blk_abl_jepaonly_s$s     SPLITS=splits_blk    SEED=$s METHOD=plgjcl OPTS="$D plg.weight=0"                     # cross-sensor term only, 10 %
  run fmb_blk_abl_plgonly_s$s      SPLITS=splits_blk    SEED=$s METHOD=plgjcl OPTS="plg.weight_ratio=0 plg.xs.weight=0"  # class term only, 10 %
  run fmb_blk_abl_plgonly_p5_s$s   SPLITS=splits_blk_p5 SEED=$s METHOD=plgjcl OPTS="plg.weight_ratio=0 plg.xs.weight=0"  # class term only, 5 %
done
```

Each run writes `exp/<tag>/result.json` (`test_miou`, per-class `test_iou`); the copies behind the paper are in
`results_reported/seg/<tag>/`, with `train.log` and `config.yaml`.

## Tables II and III: M3FD detection (main result, run-level comparisons)

Inside `code/msdet/det`:

```bash
export M3FD_ROOT=$ROOT/M3FD R50=/path/to/R-50.pkl      # detectron2 ImageNet R-50
python tools/make_m3fd_val.py --semi $M3FD_ROOT/semi --out $M3FD_ROOT/semi_val --percent 10 --seeds 0 1
FULL="PLGJCL.V2.XS_STAGE_WEIGHTS (0.0,0.0,1.0) PLGJCL.XS.WEIGHT_RATIO 0.1 PLGJCL.V2.SA True PLGJCL.V2.KEY_VIEWS 2"
TWIN="PLGJCL.XS.WEIGHT 0.0 PLGJCL.WEIGHT 0.0"            # same code path, auxiliary weights 0 = Unbiased Teacher

# Unbiased Teacher, one independent run per split (results_reported/det/m3fd_base_p10_s{0,1})
MODE=base SPLIT=p10_s0 bash scripts/run_m3fd.sh > m3fd_base_s0.out 2>&1
MODE=base SPLIT=p10_s1 bash scripts/run_m3fd.sh > m3fd_base_s1.out 2>&1

# All paired runs start from an iteration-2,499 checkpoint (inside the 3,000-iteration burn-in, where every run is
# plain Unbiased Teacher), so a pair differs only in the auxiliary weights from iteration 3,000 on.

# split 0: CroSS and its twin from the same checkpoint (results_reported/det/m3fd_v2pseudo_{full,ctl}_p10_s0)
MODE=v2pseudo SPLIT=p10_s0 bash scripts/run_m3fd.sh     # only its model_0002499.pth is used (stop after it is written)
bash scripts/study_v2.sh full ctl                        # START=output/m3fd_v2pseudo_p10_s0; validation only
MODE=v2pseudo SPLIT=p10_s0 TAG=full bash scripts/run_m3fd.sh   # rerun without NO_TEST: adds the single test evaluation
MODE=v2pseudo SPLIT=p10_s0 TAG=ctl  bash scripts/run_m3fd.sh

# split 0: CroSS from the Unbiased Teacher run's own checkpoint (results_reported/det/m3fd_v2pseudo_fullut_p10_s0)
python tools/start_from_ut.py output/m3fd_base_p10_s0/model_0002499.pth output/m3fd_fullut_start_p10_s0
MODE=v2pseudo SPLIT=p10_s0 TAG=fullut INIT_FROM=output/m3fd_fullut_start_p10_s0 \
  OPTS="$FULL SOLVER.SPIKE_CLIP_NORM 10.0" bash scripts/run_m3fd.sh

# split 1: CroSS, then its twin from the CroSS run's checkpoint (results_reported/det/m3fd_v2pseudo_{full,ctl}_p10_s1)
MODE=v2pseudo SPLIT=p10_s1 TAG=full OPTS="$FULL SOLVER.SPIKE_CLIP_NORM 10.0" bash scripts/run_m3fd.sh
mkdir -p output/m3fd_full_start_p10_s1 && cp output/m3fd_v2pseudo_full_p10_s1/model_0002499.pth output/m3fd_full_start_p10_s1/ \
  && echo model_0002499.pth > output/m3fd_full_start_p10_s1/last_checkpoint
MODE=v2pseudo SPLIT=p10_s1 TAG=ctl INIT_FROM=output/m3fd_full_start_p10_s1 \
  OPTS="$FULL $TWIN SOLVER.SPIKE_CLIP_NORM 10.0" bash scripts/run_m3fd.sh
```

Burn-in is not bit-wise deterministic, so the comparison of `m3fd_v2pseudo_full_p10_s1` with the independent run
`m3fd_base_p10_s1` does not share a checkpoint; the other three comparisons of Table III do. The runs with the spike guard
are `fullut` (split 0) and `full` and `ctl` (split 1); the comparisons with the independent runs (run A) therefore also
differ in the guard, as stated in the paper. The start checkpoint of each run is recorded in its `log.txt` ("Loading from .../model_0002499.pth"). Spike guard (`SOLVER.SPIKE_CLIP_NORM 10.0`): it rescales a gradient whose norm exceeds 10; it fired
on 45 (fullut), 42 (full, split 1) and 44 (twin, split 1) of 15,000 steps (`clipped_steps` in `metrics.json`).

MixPL (reference), inside the MixPL repository with `code/mixpl_projects` as `projects/`:

```bash
python projects/MSMixPL/train_m3fd.py --mode base --split p10_s0 --root $M3FD_ROOT --ckpt /path/to/resnet50_msra-5891d200.pth
python projects/MSMixPL/train_m3fd.py --mode base --split p10_s1 --root $M3FD_ROOT --ckpt /path/to/resnet50_msra-5891d200.pth
```

## Table V: detection design choices (split 0, same checkpoint)

```bash
bash scripts/study_v2.sh fullc10 fullsc fullL5 fulldh      # then rerun each with TAG=<name> to add its test evaluation
```

## Further evaluation scripts

Per-class scores are in the same files (`result.json`: `test_iou`; `test/eval_results.json`: `AP-<class>`).
Sensor-failure evaluation without retraining: `eval_robust.py` and `eval_robust_v2.py` (segmentation) and
`det/scripts/robust_all.sh` (detection); each first reproduces the run's clean test number.

## Cost

`python measure_cost.py fmb_blk_unimatch_s0 fmb_blk_D_s0 fmb_blk_v2_unimatch_s0 fmb_blk_v2_plgjcl_s0`
(`results_reported/seg_cost_table.txt`); detection timing and memory are in each run's `log.txt` (`time:` and `max_mem:`).

## Recomputing and checking every number

```bash
python results_reported/verify_numbers.py
```

It recomputes every number in the paper's tables from the per-run files and prints each next to the value in the paper.
