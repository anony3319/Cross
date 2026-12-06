#!/usr/bin/env bash
# Everything that is left for FMB, as ONE shared job list.  Start this same command in as many 1-GPU sessions
# as you can get: every session takes the next run nobody has started (a claim folder under exp/.claims, so a
# run never starts twice), runs it, takes the next one, and exits when nothing is left (no idle GPU hours).
# The last session to finish also does the evaluation-only extras (cost table, demo video, curves).
# Finished runs are skipped; a run whose log has been silent for 20 min (session killed) is taken over and
# resumes from its checkpoint.
# usage (GPU node, env ltp, inside msseg/, in tmux):
#   export DATA=.../FMB WEIGHTS=$(readlink -f pretrained/resnet101.pth) DINO=$(readlink -f dinov2_vits14_pretrain.pth)
#   bash run_final_fmb.sh 2>&1 | tee -a queue_final_$(hostname).out; exit
set -uo pipefail
cd "$(dirname "$0")"
: "${DATA:?set DATA=/path/to/FMB}" "${WEIGHTS:?set WEIGHTS=/path/to/resnet101.pth}" "${DINO:?set DINO=/path/to/dinov2_vits14_pretrain.pth}"
unset EPOCHS TAG METHOD OPTS STREAMS SEED SPLITS
export DATA WEIGHTS DINO DATASET=fmb EVALDIR=splits_blk
D="plg.weight_ratio=0 plg.xs.weight_ratio=0 plg.xs.weight=0.5 plg.xs.mode=jepa"
LOG=queue_final.log
CL=exp/.claims
mkdir -p "$CL"
# TAG | settings   (longest / unknown first)
JOBS=(
  "fmb_blk_v2_unimatch_s0|SPLITS=splits_blk SEED=0 METHOD=unimatch_v2"
  "fmb_blk_v2_plgjcl_s0|SPLITS=splits_blk SEED=0 METHOD=plgjcl_v2"
  "fmb_blk_v2_unimatch_s1|SPLITS=splits_blk SEED=1 METHOD=unimatch_v2"
  "fmb_blk_v2_plgjcl_s1|SPLITS=splits_blk SEED=1 METHOD=plgjcl_v2"
  "fmb_blk_unimatch_p5_s0|SPLITS=splits_blk_p5 SEED=0 METHOD=unimatch"
  "fmb_blk_D_p5_s0|SPLITS=splits_blk_p5 SEED=0 METHOD=plgjcl OPTS=$D"
  "fmb_blk_unimatch_p5_s1|SPLITS=splits_blk_p5 SEED=1 METHOD=unimatch"
  "fmb_blk_D_p5_s1|SPLITS=splits_blk_p5 SEED=1 METHOD=plgjcl OPTS=$D"
  "fmb_blk_abl_jepaonly_p5_s0|SPLITS=splits_blk_p5 SEED=0 METHOD=plgjcl OPTS=$D plg.weight=0"
  "fmb_blk_abl_jepaonly_p5_s1|SPLITS=splits_blk_p5 SEED=1 METHOD=plgjcl OPTS=$D plg.weight=0"
  "fmb_blk_Dplg005_s0|SPLITS=splits_blk SEED=0 METHOD=plgjcl OPTS=$D plg.weight=0.05"
  "fmb_blk_supervised_full|SPLITS=splits_blk_full SEED=0 METHOD=supervised"
  "fmb_blk_supervised_full_s1|SPLITS=splits_blk_full SEED=1 METHOD=supervised"
)
done_() { [ -f "exp/$1/result.json" ]; }
stale() {  # claimed, but nothing written for 20 min: the session that ran it is gone
  local t=$1 f="exp/$1/train.log"
  [ -d "$CL/$t" ] || return 1
  [ -n "$(find "$CL/$t" -maxdepth 0 -mmin -20 2>/dev/null)" ] && return 1
  [ -f "$f" ] && [ -n "$(find "$f" -mmin -20 2>/dev/null)" ] && return 1
  return 0
}
run_job() {  # run_job TAG "K=V K=V ..."  (OPTS= takes the rest of the line)
  local tag=$1 spec=$2 opts="" envs=()
  if [[ "$spec" == *"OPTS="* ]]; then opts=${spec#*OPTS=}; spec=${spec%%OPTS=*}; fi
  read -r -a envs <<< "$spec"
  echo "[$(date '+%F %T')] $(hostname) start $tag: $spec ${opts:+OPTS=$opts}" | tee -a $LOG
  if env "${envs[@]}" OPTS="$opts" TAG="$tag" bash run_ms.sh >> "exp/.claims/$tag.out" 2>&1; then
    echo "[$(date '+%F %T')] $(hostname) finished $tag" | tee -a $LOG
  else
    echo "[$(date '+%F %T')] $(hostname) FAILED $tag (see exp/$tag/train.log)" | tee -a $LOG
  fi
}
while true; do
  picked=""
  for j in "${JOBS[@]}"; do
    t=${j%%|*}
    done_ "$t" && continue
    if stale "$t"; then rm -rf "$CL/$t"; echo "[$(date '+%F %T')] $(hostname) taking over stale $t" | tee -a $LOG; fi
    if mkdir "$CL/$t" 2>/dev/null; then picked=$j; break; fi
  done
  [ -z "$picked" ] && break
  run_job "${picked%%|*}" "${picked#*|}"
done
left=0
for j in "${JOBS[@]}"; do done_ "${j%%|*}" || left=$((left + 1)); done
if [ "$left" -gt 0 ]; then
  echo "[$(date '+%F %T')] $(hostname): nothing left to start ($left runs still running elsewhere or failed); exiting" | tee -a $LOG
  exit 0
fi
if mkdir "$CL/post" 2>/dev/null; then  # evaluation-only extras, once
  echo "[$(date '+%F %T')] $(hostname) all runs finished: cost table, demo video, curves" | tee -a $LOG
  python measure_cost.py fmb_blk_unimatch_s0 fmb_blk_D_s0 fmb_blk_v2_unimatch_s0 fmb_blk_v2_plgjcl_s0 2>&1 \
    | grep -v Warning | tee cost_table.txt
  python make_demo.py fmb_blk_unimatch_s0 fmb_blk_D_s0 --names UniMatch PLGJCL --modes full dark no_ir 2>&1 \
    | grep -v Warning | tail -5 | tee -a $LOG
  python plot_curves.py fmb_blk_unimatch_s0:UniMatch fmb_blk_D_s0:PLGJCL --out figs/val_curves_s0 2>&1 | tail -1
  python plot_curves.py fmb_blk_unimatch_s1:UniMatch fmb_blk_D_s1:PLGJCL --out figs/val_curves_s1 2>&1 | tail -1
  python make_results.py fmb > results_fmb.md 2>/dev/null || true
  echo "[$(date '+%F %T')] FMB complete. Tables: results_fmb.md, cost_table.txt; demo/; figs/" | tee -a $LOG
fi
