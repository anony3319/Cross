#!/usr/bin/env bash
# VOC07 (labeled) + VOC12 (unlabeled) -> VOC07 test, Faster R-CNN R50-FPN, one GPU by default.
# usage: DETECTRON2_DATASETS=/data/voc bash scripts/run_voc.sh [config] [--resume] [overrides...]
#   80 GB A100: bash scripts/run_voc.sh configs/voc/voc07_voc12_plgjcl.yaml
#   40 GB A100: bash scripts/run_voc.sh configs/voc/voc07_voc12_plgjcl_40gb.yaml
#   baseline:   bash scripts/run_voc.sh configs/voc/voc07_voc12_ubteacher_baseline.yaml
#   resume:     bash scripts/run_voc.sh configs/voc/voc07_voc12_plgjcl.yaml --resume
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DETECTRON2_DATASETS:?export DETECTRON2_DATASETS=/path/with/VOC2007/and/VOC2012}"
CFG=${1:-configs/voc/voc07_voc12_plgjcl.yaml}
shift $(( $# < 1 ? $# : 1 ))
RESUME=""
if [ "${1:-}" = "--resume" ]; then RESUME="--resume"; shift; fi
NAME=$(basename "$CFG" .yaml)
python train_net.py --num-gpus "${NGPU:-1}" --config "$CFG" $RESUME OUTPUT_DIR "output/$NAME" "$@"
python ../tools/summarize.py --det output
