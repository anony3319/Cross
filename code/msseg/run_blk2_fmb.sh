#!/usr/bin/env bash
# FMB stage 2 on the segment-based split (splits_blk).  Final PLGJCL setting = D (cross-sensor weight 0.5),
# chosen on validation over weight 1.0 (53.77 vs 54.30) and G (stopped at epoch 30, 46.99).
#   main table, seed 1:  UniMatch, D
#   ablations of D (seed 0):  no aligned cross-sensor pairs, no cross-sensor keys
#   references (seed 0):  supervised only, visible-only UniMatch
#   then the sensor-failure evaluation of all finished runs (robust_blk2.txt)
# Runs one after another; re-running skips finished runs and resumes the unfinished one.
# usage (GPU node, env ltp, inside msseg/, in tmux):
#   export WEIGHTS=... DATA=.../FMB ; bash run_blk2_fmb.sh 2>&1 | tee -a queue_blk.out; exit
set -uo pipefail
cd "$(dirname "$0")"
: "${DATA:?set DATA=/path/to/FMB}" "${WEIGHTS:?set WEIGHTS=/path/to/resnet101.pth}"
unset EPOCHS TAG METHOD OPTS STREAMS SEED
export DATA WEIGHTS DATASET=fmb SPLITS=splits_blk EVALDIR=splits_blk
LOG=queue_blk.log
D="plg.weight_ratio=0 plg.xs.weight_ratio=0 plg.xs.weight=0.5 plg.xs.mode=jepa"

run() {  # run TAG KEY=VALUE ...
  local tag=$1; shift
  if [ -f "exp/$tag/result.json" ]; then echo "[done] $tag" | tee -a $LOG; return 0; fi
  echo "[$(date '+%F %T')] start $tag: $*" | tee -a $LOG
  if ! env TAG="$tag" "$@" bash run_ms.sh >> $LOG 2>&1; then
    echo "[$(date '+%F %T')] FAILED $tag (see exp/$tag/train.log); continuing with the next run" | tee -a $LOG
    return 0
  fi
  echo "[$(date '+%F %T')] finished $tag" | tee -a $LOG; table
}
table() { python make_results.py fmb > results_fmb.md 2>/dev/null || true; grep "fmb_blk" results_fmb.md || true; }

run fmb_blk_unimatch_s1     METHOD=unimatch   SEED=1
run fmb_blk_D_s1            METHOD=plgjcl     SEED=1 OPTS="$D"
run fmb_blk_abl_nopairs_s0  METHOD=plgjcl     SEED=0 OPTS="$D plg.xs.pairs=false"
run fmb_blk_abl_nokeys_s0   METHOD=plgjcl     SEED=0 OPTS="$D plg.xs.keys=false"
run fmb_blk_supervised_s0   METHOD=supervised SEED=0
run fmb_blk_unimatch_rgb_s0 METHOD=unimatch   SEED=0 STREAMS=rgb
python eval_robust.py fmb_blk_unimatch_s1 fmb_blk_D_s1 fmb_blk_Dxs1_s0 2>&1 | grep -v Warning | tee robust_blk2.txt
echo "[$(date '+%F %T')] stage 2 complete" | tee -a $LOG
