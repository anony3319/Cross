#!/usr/bin/env bash
# PLGJCL-v2 loss-share study on Unbiased Teacher, split p10_s0 (validation only, test held back).
# Every run starts from the SAME checkpoint (end of the plain-UT burn-in, iteration 2,499 of the v2pseudo run), with
# the same data order, so the runs differ only in PLGJCL's own weights:
#   ctl     PLGJCL weights 0 (= Unbiased Teacher from this checkpoint: the paired control)
#   def     v2pseudo as configured (cross-sensor term uncapped, class term capped at 0.2 of the detection losses)
#   cap10   + cross-sensor term capped at 0.10 of the detection losses
#   cap05   cross-sensor term capped at 0.05, class term at 0.10
#   cap20   cross-sensor term capped at 0.20 (class 0.20)
#   c10     cross-sensor term and class term both capped at 0.10
#   clsonly class term only (cross-sensor weight 0)          } component ablation
#   xsonly  cross-sensor term only, capped at 0.10 (class 0) }
#   c5      cross-sensor term on C5 only (as the FMB res5 term), capped at 0.10; class 0.20
#   c5c10   c5 with the class term capped at 0.10
#   c5sa    c5 + class-wise self-adaptive size thresholds
#   full    c5sa + two-view class keys: every PLGJCL component (res5 cross-sensor, class-Gaussian loss + HNM, size thresholds, key views)
#   fullL5  full with size-threshold Lambda 0.5 (stricter: the larger half of each class's objects is contrasted)
#   fullc10 full with the class term capped at 0.10
#   fullx20 full with the cross-sensor term capped at 0.20
#   fullsc  full with scale-aware class queues (small objects on P2 vs the rest)
#   fulldh  full, the class term does not update the box head (localization layers trained by detection only)
# usage (GPU session, env ltp, inside msdet/det; two runs share one 80 GB GPU):
#   bash scripts/study_v2.sh ctl def     cap10 cap05     cap20 c10     clsonly xsonly
# START (default output/m3fd_v2pseudo_p10_s0): folder holding the shared burn-in checkpoint
set -uo pipefail
cd "$(dirname "$0")/.."
declare -A O=([ctl]="PLGJCL.XS.WEIGHT 0.0 PLGJCL.WEIGHT 0.0" [def]="" [cap10]="PLGJCL.XS.WEIGHT_RATIO 0.1"
              [cap05]="PLGJCL.XS.WEIGHT_RATIO 0.05 PLGJCL.WEIGHT_RATIO 0.1" [cap20]="PLGJCL.XS.WEIGHT_RATIO 0.2"
              [c10]="PLGJCL.XS.WEIGHT_RATIO 0.1 PLGJCL.WEIGHT_RATIO 0.1" [clsonly]="PLGJCL.XS.WEIGHT 0.0"
              [xsonly]="PLGJCL.XS.WEIGHT_RATIO 0.1 PLGJCL.WEIGHT 0.0"
              [c5]="PLGJCL.V2.XS_STAGE_WEIGHTS (0.0,0.0,1.0) PLGJCL.XS.WEIGHT_RATIO 0.1"
              [c5sa]="PLGJCL.V2.XS_STAGE_WEIGHTS (0.0,0.0,1.0) PLGJCL.XS.WEIGHT_RATIO 0.1 PLGJCL.V2.SA True"
              [full]="PLGJCL.V2.XS_STAGE_WEIGHTS (0.0,0.0,1.0) PLGJCL.XS.WEIGHT_RATIO 0.1 PLGJCL.V2.SA True PLGJCL.V2.KEY_VIEWS 2"
              [fullL5]="PLGJCL.V2.XS_STAGE_WEIGHTS (0.0,0.0,1.0) PLGJCL.V2.SA True PLGJCL.V2.KEY_VIEWS 2 PLGJCL.XS.WEIGHT_RATIO 0.1 PLGJCL.SA_TARGET 0.5"
              [fullc10]="PLGJCL.V2.XS_STAGE_WEIGHTS (0.0,0.0,1.0) PLGJCL.V2.SA True PLGJCL.V2.KEY_VIEWS 2 PLGJCL.XS.WEIGHT_RATIO 0.1 PLGJCL.WEIGHT_RATIO 0.1"
              [fullsc]="PLGJCL.V2.XS_STAGE_WEIGHTS (0.0,0.0,1.0) PLGJCL.V2.SA True PLGJCL.V2.KEY_VIEWS 2 PLGJCL.XS.WEIGHT_RATIO 0.1 PLGJCL.V2.SCALE_BUCKETS 2"
              [fulldh]="PLGJCL.V2.XS_STAGE_WEIGHTS (0.0,0.0,1.0) PLGJCL.V2.SA True PLGJCL.V2.KEY_VIEWS 2 PLGJCL.XS.WEIGHT_RATIO 0.1 PLGJCL.V2.DETACH_HEAD True"
              [fullx20]="PLGJCL.V2.XS_STAGE_WEIGHTS (0.0,0.0,1.0) PLGJCL.V2.SA True PLGJCL.V2.KEY_VIEWS 2 PLGJCL.XS.WEIGHT_RATIO 0.2"
              [c5c10]="PLGJCL.V2.XS_STAGE_WEIGHTS (0.0,0.0,1.0) PLGJCL.XS.WEIGHT_RATIO 0.1 PLGJCL.WEIGHT_RATIO 0.1")
START=${START:-output/m3fd_v2pseudo_p10_s0}
[ -f "$START/last_checkpoint" ] || { echo "missing $START/last_checkpoint"; exit 1; }
for t in "$@"; do
  [ -n "${O[$t]+x}" ] || { echo "unknown run $t (ctl def cap10 cap05 cap20 c10 clsonly xsonly c5 c5c10 c5sa full fullL5 fullc10 fullx20 fullsc fulldh)"; exit 1; }
done
for t in "$@"; do
  echo "[$(date '+%F %T')] start $t: ${O[$t]:-defaults} -> m3fd_v2pseudo_${t}_s0.out"
  MODE=v2pseudo SPLIT=p10_s0 NO_TEST=1 TAG=$t INIT_FROM=$START OPTS="DATALOADER.NUM_WORKERS 3 ${O[$t]}" \
    bash scripts/run_m3fd.sh > m3fd_v2pseudo_${t}_s0.out 2>&1 &
  sleep 30
done
wait
echo "[$(date '+%F %T')] all done: $*"
