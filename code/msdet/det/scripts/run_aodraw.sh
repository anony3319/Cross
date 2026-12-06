#!/usr/bin/env bash
# AODRaw semi-supervised detection (added): Unbiased Teacher vs Unbiased Teacher + PLGJCL-clean, same code.
#   MODE=base | plg      SPLIT=p10_s0 (a tag written by tools/make_aodraw_semi.py)   ITERS=20000
#   AODRAW_ROOT, AODRAW_TEST_JSON (required); AODRAW_IMAGES (default $AODRAW_ROOT/images_downsampled_srgb)
#   extra detectron2 overrides can follow the command, e.g.  bash scripts/run_aodraw.sh SOLVER.BASE_LR 0.005
# Re-running the same command resumes from the last checkpoint.
# usage (GPU node, inside det/):
#   MODE=base SPLIT=p10_s0_u2000 nohup bash scripts/run_aodraw.sh > aod_base.out 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
: "${AODRAW_ROOT:?export AODRAW_ROOT=/path/to/AODRaw}"
: "${AODRAW_TEST_JSON:?export AODRAW_TEST_JSON=/path/to/test annotations json}"
export AODRAW_ROOT AODRAW_TEST_JSON
MODE=${MODE:-plg}; SPLIT=${SPLIT:-p10_s0}; ITERS=${ITERS:-20000}
SEMI=${AODRAW_SEMI:-$AODRAW_ROOT/semi}
[ -f "$SEMI/labeled_$SPLIT.json" ] || { echo "no $SEMI/labeled_$SPLIT.json: run tools/make_aodraw_semi.py first"; exit 1; }
[ -f "$SEMI/unlabeled_$SPLIT.json" ] || { echo "no $SEMI/unlabeled_$SPLIT.json"; exit 1; }
NC=$(python -c "import json,sys;print(len(json.load(open(sys.argv[1]))['categories']))" "$SEMI/labeled_$SPLIT.json")
case $MODE in
  base) CFG=configs/aodraw/aodraw_ubteacher.yaml ;;
  plg)  CFG=configs/aodraw/aodraw_plgjcl.yaml ;;
  *) echo "MODE must be base or plg"; exit 1 ;;
esac
OUT=output/aodraw_${MODE}_${SPLIT}
RESUME=""; [ -f "$OUT/last_checkpoint" ] && RESUME="--resume"
echo "AODRaw $MODE, split $SPLIT, $NC classes, $ITERS iterations -> $OUT ${RESUME:+(resuming)}"
python train_net.py --num-gpus "${NGPU:-1}" --config "$CFG" $RESUME \
  MODEL.ROI_HEADS.NUM_CLASSES "$NC" \
  DATASETS.TRAIN "(\"aodraw_l_$SPLIT\",)" DATASETS.TRAIN_LABEL "(\"aodraw_l_$SPLIT\",)" \
  DATASETS.TRAIN_UNLABEL "(\"aodraw_u_$SPLIT\",)" DATASETS.TEST "(\"aodraw_test\",)" \
  SOLVER.MAX_ITER "$ITERS" SOLVER.STEPS "($((ITERS - 10)),$((ITERS - 5)))" \
  OUTPUT_DIR "$OUT" "$@"
