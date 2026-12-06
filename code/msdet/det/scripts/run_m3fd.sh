#!/usr/bin/env bash
# M3FD semi-supervised detection (added): Unbiased Teacher vs Unbiased Teacher + PLGJCL, same code and settings.
#   TAG, OPTS, INIT_FROM: a study run (own folder, extra options, shared start checkpoint)
#   MODE = base | plg | xsonly (cross-sensor term only) | plgonly (PLGJCL term only) | v2gt | v2pseudo (PLGJCL v2)
#   SPLIT = p10_s0 | p10_s1 ...   ITERS (default 15000)
#   M3FD_ROOT (required); M3FD_SEMI (default $M3FD_ROOT/semi_val, written by tools/make_m3fd_val.py)
# Trains (validation every 2,500 iterations), then evaluates the final EMA teacher ONCE on the test set:
#   output/m3fd_<MODE>_<SPLIT>/test/eval_results.json
# Re-running the same command resumes training / skips what is finished.
# NO_TEST=1: stop after training + final validation (test held back; rerun without it to add the test).
# usage (GPU node, env ltp, inside det/):   MODE=base SPLIT=p10_s0 bash scripts/run_m3fd.sh > m3fd_base_s0.out 2>&1
set -euo pipefail
cd "$(dirname "$0")/.."
: "${M3FD_ROOT:?export M3FD_ROOT=/path/to/M3FD}"
: "${R50:?export R50=/path/to/R-50.pkl (detectron2 ImageNet R-50, downloaded once on the login node)}"
export PYTHONPATH="$(cd .. && pwd):${PYTHONPATH:-}"   # the bundled pure-Python detectron2 and plgjcl/
export M3FD_ROOT M3FD_SEMI=${M3FD_SEMI:-$M3FD_ROOT/semi_val}
MODE=${MODE:-plg}; SPLIT=${SPLIT:-p10_s0}; ITERS=${ITERS:-15000}
for f in labeled_$SPLIT.json unlabeled_$SPLIT.json val.json test.json; do
  [ -f "$M3FD_SEMI/$f" ] || { echo "missing $M3FD_SEMI/$f: run tools/make_m3fd_val.py first"; exit 1; }
done
case $MODE in
  base)    CFG=configs/m3fd/m3fd_ubteacher.yaml; EXTRA=() ;;
  plg)     CFG=configs/m3fd/m3fd_plgjcl.yaml;    EXTRA=() ;;
  xsonly)  CFG=configs/m3fd/m3fd_plgjcl.yaml;    EXTRA=(PLGJCL.ENABLED False) ;;
  plgonly) CFG=configs/m3fd/m3fd_plgjcl.yaml;    EXTRA=(PLGJCL.XS.ENABLED False) ;;
  v2gt)    CFG=configs/m3fd/m3fd_plgjcl_v2.yaml; EXTRA=() ;;                       # PLGJCL v2, variant 2 (GT objects)
  v2pseudo) CFG=configs/m3fd/m3fd_plgjcl_v2.yaml; EXTRA=(PLGJCL.V2.PSEUDO True) ;; # PLGJCL v2, variant 1 (+ pseudo-boxes)
  *) echo "MODE must be base, plg, xsonly, plgonly, v2gt or v2pseudo"; exit 1 ;;
esac
OUT=output/m3fd_${MODE}${TAG:+_$TAG}_${SPLIT}
EXTRA+=(${OPTS:-})   # extra config options (PLGJCL weights of a study run)
if [ -n "${INIT_FROM:-}" ] && [ ! -f "$OUT/last_checkpoint" ]; then  # study runs start from the same checkpoint
  mkdir -p "$OUT"; ck=$(cat "$INIT_FROM/last_checkpoint"); cp "$INIT_FROM/$ck" "$OUT/"; echo "$ck" > "$OUT/last_checkpoint"
  echo "[$(date '+%F %T')] $OUT starts from $INIT_FROM/$ck"
fi
DATA=(DATASETS.TRAIN "(\"m3fd_l_$SPLIT\",)" DATASETS.TRAIN_LABEL "(\"m3fd_l_$SPLIT\",)"
      DATASETS.TRAIN_UNLABEL "(\"m3fd_u_$SPLIT\",)" DATASETS.TEST "(\"m3fd_val\",)")
SEED=${SPLIT##*_s}
if [ ! -f "$OUT/model_final.pth" ]; then
  RESUME=""; [ -f "$OUT/last_checkpoint" ] && RESUME="--resume"
  echo "[$(date '+%F %T')] M3FD $MODE, split $SPLIT, $ITERS iterations -> $OUT ${RESUME:+(resuming)}"
  python train_net.py --num-gpus 1 --config "$CFG" $RESUME "${DATA[@]}" ${EXTRA[@]+"${EXTRA[@]}"} \
    MODEL.WEIGHTS "$R50" SEED "$SEED" PLGJCL.SEED "$SEED" \
    SOLVER.MAX_ITER "$ITERS" SOLVER.STEPS "($((ITERS - 10)),$((ITERS - 5)))" OUTPUT_DIR "$OUT"
fi
if [ -z "${NO_TEST:-}" ] && [ ! -f "$OUT/test/eval_results.json" ]; then
  echo "[$(date '+%F %T')] test evaluation of the final EMA teacher"
  python train_net.py --num-gpus 1 --eval-only --config "$CFG" "${DATA[@]}" ${EXTRA[@]+"${EXTRA[@]}"} \
    DATASETS.TEST "(\"m3fd_test\",)" MODEL.WEIGHTS "$OUT/model_final.pth" OUTPUT_DIR "$OUT/test"
fi
python - "$OUT" <<'PY'
import json, os, sys
out = sys.argv[1]
v = json.load(open(os.path.join(out, "final_results.json"))).get("teacher") or {}
tp = os.path.join(out, "test", "eval_results.json")
t = json.load(open(tp)) if os.path.exists(tp) else {}
g = lambda r: (r.get("bbox") or {})
print("%s  val AP %.2f AP50 %.2f | TEST AP %.2f AP50 %.2f" % (os.path.basename(out), g(v).get("AP", float("nan")),
      g(v).get("AP50", float("nan")), g(t).get("AP", float("nan")), g(t).get("AP50", float("nan"))))
PY
