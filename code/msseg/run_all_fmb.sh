#!/usr/bin/env bash
# The complete FMB queue, one run after another on one GPU, with the decisions taken automatically on the
# 122 HELD-OUT train images (never on the test set).  Re-running the command skips finished runs and resumes the
# unfinished one.  Every run also evaluates the final model once on the test set (the paper's numbers).
#   1  go/no-go      UniMatch vs PLGJCL (seed 0).  Stops here if PLGJCL is not better on the held-out images.
#   2  tuning        PLGJCL loss weight {0.05, 0.1, 0.2} and temperature {0.3, 0.5, 0.7}, half schedule
#                    (also the sensitivity study); the best setting is re-run at the full schedule
#   3  variant       contrastive vs JEPA cross-sensor term (keeps the better one) = ablation "JEPA"
#   4  ablations     without aligned pairs, without cross-sensor class keys
#   5  seed 1        UniMatch and the final PLGJCL
#   6  references    supervised only, UniMatch with the visible camera only
#   7  label ratio   UniMatch vs PLGJCL with 5% labels;  supervised with all labels (upper bound)
# usage (GPU node, env ltp, inside msseg/):
#   DATA=$ROOT/FMB WEIGHTS=/path/resnet101.pth nohup bash run_all_fmb.sh > queue_fmb.out 2>&1 &
# progress:  cat results_fmb.md      (rewritten after every run)        stop: kill the job; re-run to continue
set -uo pipefail
cd "$(dirname "$0")"
: "${DATA:?set DATA=/path/to/FMB}" "${WEIGHTS:?set WEIGHTS=/path/to/resnet101.pth}"
export DATA WEIGHTS DATASET=fmb
RUNNER=${RUNNER:-run_ms.sh}
LOG=queue_fmb.log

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
val() { python -c "import json,sys; print(json.load(open(sys.argv[1]))['val_miou'])" "exp/$1/result.json"; }
better() { python -c "import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)" "$1" "$2"; }
table() { python make_results.py fmb > results_fmb.md 2>/dev/null || true; }

# 1. go / no-go ---------------------------------------------------------------------------------------------
run fmb_unimatch_s0 METHOD=unimatch SEED=0
run fmb_plgjcl_s0   METHOD=plgjcl   SEED=0
B=$(val fmb_unimatch_s0); P=$(val fmb_plgjcl_s0)
if ! better "$P" "$B"; then
  echo "NO-GO: PLGJCL $P <= UniMatch $B on the held-out images. Stopped before spending more GPU time." | tee -a $LOG
  exit 2
fi
echo "GO: PLGJCL $P > UniMatch $B (held-out)" | tee -a $LOG

# 2. tuning (half schedule) ---------------------------------------------------------------------------------
H=$(( $(python -c "import yaml; print(yaml.safe_load(open('configs/fmb_ms.yaml'))['epochs'])") / 2 ))
best_opts=""; best_v=-1
for o in "plg.weight=0.1 plg.tau=0.5" "plg.weight=0.05 plg.tau=0.5" "plg.weight=0.2 plg.tau=0.5" \
         "plg.weight=0.1 plg.tau=0.3" "plg.weight=0.1 plg.tau=0.7"; do
  t=fmb_tune_$(echo "$o" | sed 's/plg\.//g; s/ /_/g; s/=//g')
  run "$t" METHOD=plgjcl SEED=0 EPOCHS=$H OPTS="$o"
  v=$(val "$t"); if better "$v" "$best_v"; then best_v=$v; best_opts=$o; fi
done
echo "tuning: best on held-out = $best_opts ($best_v)" | tee -a $LOG
MAIN=fmb_plgjcl_s0; FINAL=""
if [ "$best_opts" != "plg.weight=0.1 plg.tau=0.5" ]; then
  run fmb_plgjcl_s0_tuned METHOD=plgjcl SEED=0 OPTS="$best_opts"
  if better "$(val fmb_plgjcl_s0_tuned)" "$(val fmb_plgjcl_s0)"; then MAIN=fmb_plgjcl_s0_tuned; FINAL=$best_opts; fi
fi

# 3. contrastive vs JEPA ------------------------------------------------------------------------------------
run fmb_plgjcl_s0_jepa METHOD=plgjcl SEED=0 OPTS="$FINAL plg.xs.mode=jepa"
if better "$(val fmb_plgjcl_s0_jepa)" "$(val $MAIN)"; then MAIN=fmb_plgjcl_s0_jepa; FINAL="$FINAL plg.xs.mode=jepa"; fi
FINAL=$(echo $FINAL)
echo "final PLGJCL setting (chosen on held-out): '${FINAL:-defaults}'  [$MAIN]" | tee -a $LOG
echo "$FINAL" > exp/fmb_final_opts.txt   # reused unchanged for M3FD and MUSES
echo "$MAIN" > exp/fmb_main_tag.txt

# 4. ablations of the final setting ---------------------------------------------------------------------------
run fmb_abl_nopairs_s0 METHOD=plgjcl SEED=0 OPTS="$FINAL plg.xs.pairs=false"
run fmb_abl_nokeys_s0  METHOD=plgjcl SEED=0 OPTS="$FINAL plg.xs.keys=false"

# 5. second seed ---------------------------------------------------------------------------------------------
run fmb_unimatch_s1 METHOD=unimatch SEED=1
run fmb_plgjcl_s1   METHOD=plgjcl   SEED=1 OPTS="$FINAL"

# 6. references ---------------------------------------------------------------------------------------------
run fmb_supervised_s0   METHOD=supervised SEED=0
run fmb_unimatch_rgb_s0 METHOD=unimatch   SEED=0 STREAMS=rgb

# 7. other label ratios ---------------------------------------------------------------------------------------
run fmb_unimatch_s0_p5 METHOD=unimatch SEED=0 SPLITS=splits_p5
run fmb_plgjcl_s0_p5   METHOD=plgjcl   SEED=0 SPLITS=splits_p5 OPTS="$FINAL"
run fmb_supervised_full METHOD=supervised SEED=0 SPLITS=splits_full

table
echo "[$(date '+%F %T')] FMB queue complete. Results: results_fmb.md" | tee -a $LOG
