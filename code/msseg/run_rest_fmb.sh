#!/usr/bin/env bash
# The rest of the FMB study with the FINAL PLGJCL setting chosen on the held-out images
# (screening 29 Nov: JEPA cross-sensor term, weight 0.5, no caps).  Already finished and reused:
#   fmb_unimatch_s0 (UniMatch, seed 0)      fmb_plgjcl_s0_jepa05 (final PLGJCL, seed 0)
# Runs one after another; re-running skips finished runs and resumes the unfinished one.
# usage (GPU node, env ltp, inside msseg/, in tmux):
#   export WEIGHTS=... DATA=.../FMB ; bash run_rest_fmb.sh 2>&1 | tee -a queue_rest.out
set -uo pipefail
cd "$(dirname "$0")"
: "${DATA:?set DATA=/path/to/FMB}" "${WEIGHTS:?set WEIGHTS=/path/to/resnet101.pth}"
unset EPOCHS TAG METHOD OPTS SPLITS STREAMS SEED
export DATA WEIGHTS DATASET=fmb
RUNNER=${RUNNER:-run_ms.sh}
LOG=queue_fmb.log
FINAL="plg.weight_ratio=0 plg.xs.weight_ratio=0 plg.xs.weight=0.5 plg.xs.mode=jepa"
echo "$FINAL" > exp/fmb_final_opts.txt
echo fmb_plgjcl_s0_jepa05 > exp/fmb_main_tag.txt

run() {  # run TAG KEY=VALUE ...
  local tag=$1; shift
  if [ -f "exp/$tag/result.json" ]; then echo "[done] $tag" | tee -a $LOG; return 0; fi
  echo "[$(date '+%F %T')] start $tag: $*" | tee -a $LOG
  if ! env TAG="$tag" "$@" bash $RUNNER >> $LOG 2>&1; then
    echo "[$(date '+%F %T')] FAILED $tag (see exp/$tag/train.log); fix and re-run this script" | tee -a $LOG
    table; exit 1
  fi
  echo "[$(date '+%F %T')] finished $tag" | tee -a $LOG
  table
}
table() { python make_results.py fmb > results_fmb.md 2>/dev/null || true; }

# second seed (main comparison: mean of 2 seeds)
run fmb_unimatch_s1 METHOD=unimatch SEED=1
run fmb_plgjcl_s1   METHOD=plgjcl   SEED=1 OPTS="$FINAL"
# ablations of the final setting (seed 0, full length)
run fmb_abl_contrastive_s0 METHOD=plgjcl SEED=0 OPTS="plg.weight_ratio=0 plg.xs.weight_ratio=0 plg.xs.weight=0.5"
run fmb_abl_nopairs_s0     METHOD=plgjcl SEED=0 OPTS="$FINAL plg.xs.pairs=false"
run fmb_abl_nokeys_s0      METHOD=plgjcl SEED=0 OPTS="$FINAL plg.xs.keys=false"
# references
run fmb_supervised_s0   METHOD=supervised SEED=0
run fmb_unimatch_rgb_s0 METHOD=unimatch   SEED=0 STREAMS=rgb
# other label ratios
run fmb_unimatch_s0_p5  METHOD=unimatch   SEED=0 SPLITS=splits_p5
run fmb_plgjcl_s0_p5    METHOD=plgjcl     SEED=0 SPLITS=splits_p5 OPTS="$FINAL"
run fmb_supervised_full METHOD=supervised SEED=0 SPLITS=splits_full
# sensitivity of the final setting (half length, held-out): cross-sensor weight and PLGJCL weight
run fmb_sens_xs0.25 METHOD=plgjcl SEED=0 EPOCHS=40 OPTS="$FINAL plg.xs.weight=0.25"
run fmb_sens_xs1.0  METHOD=plgjcl SEED=0 EPOCHS=40 OPTS="$FINAL plg.xs.weight=1.0"
run fmb_sens_plg0.05 METHOD=plgjcl SEED=0 EPOCHS=40 OPTS="$FINAL plg.weight=0.05"
run fmb_sens_plg0.2  METHOD=plgjcl SEED=0 EPOCHS=40 OPTS="$FINAL plg.weight=0.2"
table
echo "[$(date '+%F %T')] FMB study complete. Results: results_fmb.md" | tee -a $LOG
