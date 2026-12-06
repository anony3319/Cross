#!/usr/bin/env bash
# M3FD semi-supervised detection with MixPL (two sensors): MODE = base (official MixPL) | plg (+ PLGJCL)
#   | xsonly | plgonly | v2gt | v2pseudo (PLGJCL v2).  NO_TEST=1: stop after the final validation (test held back).  SPLIT = p10_s0 | p10_s1.  ITERS (default 20000).  Validation every 2,000 iterations;
# the final EMA teacher is evaluated ONCE on the test set.  Re-running resumes / skips a finished run.
# usage (GPU node, env mmdet, in tmux, inside MixPL-main/):
#   export M3FD_ROOT=.../M3FD CKPT=.../ckpt/resnet50_msra-5891d200.pth
#   MODE=base SPLIT=p10_s0 bash projects/MSMixPL/run_m3fd_mixpl.sh; exit
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${M3FD_ROOT:?export M3FD_ROOT=/path/to/M3FD}" "${CKPT:?export CKPT=/path/to/resnet50_msra-5891d200.pth}"
MODE=${MODE:-plg}; SPLIT=${SPLIT:-p10_s0}; ITERS=${ITERS:-20000}
OUT=work_dirs/m3fd_mixpl_${MODE}${TAG:+_$TAG}_${SPLIT}   # TAG / OPTS: a PLGJCL setting (e.g. OPTS="--v2-start 0.2 --xs-ratio 0.1")
mkdir -p "$OUT"
python projects/MSMixPL/train_m3fd.py --mode "$MODE" --split "$SPLIT" --root "$M3FD_ROOT" --ckpt "$CKPT" \
  --iters "$ITERS" --work-dir "$OUT" ${NO_TEST:+--no-test} ${OPTS:-} 2>&1 | grep --line-buffered -v -i "warn" | tee -a "$OUT/run.out"
