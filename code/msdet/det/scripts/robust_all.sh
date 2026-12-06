#!/bin/bash
# Sensor-failure robustness of every finished M3FD run that exists on THIS account (evaluation only, no training).
# Each model found is evaluated on the test set clean + 6 corruptions -> robust_<account>.json (one entry per model).
# Models already done are skipped, so re-running later (e.g. after ctl s1 finishes) only adds the new ones.
# usage (GPU node, env ltp, inside msdet/det):  M3FD_ROOT=/path/to/M3FD bash scripts/robust_all.sh
: "${M3FD_ROOT:?export M3FD_ROOT=/path/to/M3FD (same as for training)}"
export M3FD_ROOT
cd "$(dirname "$0")/.."
export PYTHONPATH="$(cd .. && pwd):${PYTHONPATH:-}"   # the bundled detectron2 and plgjcl/ (as in run_m3fd.sh)
declare -A RUN=(
  [UT_s0]=m3fd_base_p10_s0            [FULLUT_s0]=m3fd_v2pseudo_fullut_p10_s0
  [CTL_s0]=m3fd_v2pseudo_ctl_p10_s0   [FULL_s0]=m3fd_v2pseudo_full_p10_s0
  [UT_s1]=m3fd_base_p10_s1            [CTL_s1]=m3fd_v2pseudo_ctl_p10_s1   [FULL_s1]=m3fd_v2pseudo_full_p10_s1
)
OUT=robust_$(whoami | cut -d. -f1).json
for split in s0 s1; do
  M=()
  for n in UT FULLUT CTL FULL; do
    k=${n}_$split; [ -n "${RUN[$k]+x}" ] || continue
    f=output/${RUN[$k]}/model_final.pth
    if [ -f "$f" ]; then M+=("$k=$f"); echo "found   $k  $f"; else echo "absent  $k  ($f not on this account / not finished)"; fi
  done
  [ ${#M[@]} -gt 0 ] && python tools/eval_robust.py --out "$OUT" --split p10_$split "${M[@]}"
done
echo "ROBUST_DONE -> $OUT"
