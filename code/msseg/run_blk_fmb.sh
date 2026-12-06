#!/usr/bin/env bash
# FMB stage 1 on the segment-based validation split (splits_blk, made by rwdata/prep_fmb_blocks.py):
#   UniMatch, PLGJCL final setting (D), and D + cross-sensor consensus pseudo-labels (G); seed 0, 80 epochs each.
# The choice between D and G is taken on the validation segments (val_miou), never on test.
# Runs one after another; re-running skips finished runs and resumes the unfinished one.
# usage (GPU node, env ltp, inside msseg/, in tmux):
#   export WEIGHTS=... DATA=.../FMB ; bash run_blk_fmb.sh 2>&1 | tee -a queue_blk.out
set -uo pipefail
cd "$(dirname "$0")"
: "${DATA:?set DATA=/path/to/FMB}" "${WEIGHTS:?set WEIGHTS=/path/to/resnet101.pth}"
unset EPOCHS TAG METHOD OPTS STREAMS SEED
export DATA WEIGHTS DATASET=fmb SPLITS=splits_blk EVALDIR=splits_blk
LOG=queue_blk.log
D="plg.weight_ratio=0 plg.xs.weight_ratio=0 plg.xs.weight=0.5 plg.xs.mode=jepa"
G="$D plg.sens.enable=true plg.sens.pl_ensemble=false plg.sens.pl_agree=true plg.sens.agree_thr=0.7"

run() {  # run TAG KEY=VALUE ...
  local tag=$1; shift
  if [ -f "exp/$tag/result.json" ]; then echo "[done] $tag" | tee -a $LOG; return 0; fi
  echo "[$(date '+%F %T')] start $tag: $*" | tee -a $LOG
  if ! env TAG="$tag" "$@" bash run_ms.sh >> $LOG 2>&1; then
    echo "[$(date '+%F %T')] FAILED $tag (see exp/$tag/train.log)" | tee -a $LOG; table; exit 1
  fi
  echo "[$(date '+%F %T')] finished $tag" | tee -a $LOG; table
}
table() { python make_results.py fmb > results_fmb.md 2>/dev/null || true; grep "fmb_blk" results_fmb.md || true; }

run fmb_blk_unimatch_s0 METHOD=unimatch SEED=0
run fmb_blk_D_s0        METHOD=plgjcl   SEED=0 OPTS="$D"
run fmb_blk_G_s0        METHOD=plgjcl   SEED=0 OPTS="$G"
echo "[$(date '+%F %T')] stage 1 complete" | tee -a $LOG
