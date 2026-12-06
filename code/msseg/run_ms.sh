#!/usr/bin/env bash
# One multi-sensor segmentation run (FMB or MUSES) on 1 GPU.  Re-running the same command resumes it.
#   DATASET=fmb|muses   METHOD=unimatch|plgjcl|supervised|unimatch_v2|plgjcl_v2   SEED=0|1   STREAMS=two|rgb|aux
#   (the _v2 methods: two-sensor UniMatch V2 on DINOv2-S; set DINO=/path/to/dinov2_vits14_pretrain.pth)
#   SPLITS=splits (10% labels, default) | splits_p5 (5%) | splits_full (all labels, supervised upper bound)
#   OPTS="plg.weight=0.2 plg.xs.mode=jepa"   config overrides        EPOCHS=..   TAG=..
# Evaluation:
#   FMB  : during training on the 122 held-out train images (the only numbers used for decisions);
#          at the end ONE evaluation of the final model on the official test set (the paper's number).
#   MUSES: on the official val set (= our test set; no decisions are taken on MUSES).
# Results: exp/<tag>/result.json  (val_miou = held-out, test_miou = test)   and exp/<tag>/train.log
set -euo pipefail
cd "$(dirname "$0")"
DATASET=${DATASET:?set DATASET=fmb or muses}
DATA=${DATA:?set DATA to the dataset root (FMB folder, or MUSES/prep)}
METHOD=${METHOD:-plgjcl}
SEED=${SEED:-0}
STREAMS=${STREAMS:-two}
SPLITS=${SPLITS:-splits}
OPTS=${OPTS:-}
PORT=${PORT:-$((29600 + RANDOM % 300))}
mkdir -p pretrained exp
case $METHOD in
  *_v2) [ -e pretrained/dinov2_small.pth ] || ln -sfn "${DINO:?set DINO=/path/to/dinov2_vits14_pretrain.pth}" pretrained/dinov2_small.pth ;;
  *)    [ -e pretrained/resnet101.pth ] || ln -sfn "${WEIGHTS:?set WEIGHTS=/path/to/resnet101.pth}" pretrained/resnet101.pth ;;
esac
LAB=$DATA/$SPLITS/s$SEED/labeled.txt
UNL=$DATA/$SPLITS/s$SEED/unlabeled.txt
EVALDIR=${EVALDIR:-splits}   # FMB: folder with holdout.txt / test.txt (splits_blk = segment-based validation)
if [ "$DATASET" = fmb ]; then VAL=$DATA/$EVALDIR/holdout.txt; TEST=$DATA/$EVALDIR/test.txt
else VAL=$DATA/splits/test.txt; TEST=""; fi
for f in "$LAB" "$UNL" "$VAL" ${TEST:+"$TEST"}; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
SUFFIX=$(echo "$OPTS" | tr ' =/' '__-' | tr -s '_')
SPL=$([ "$SPLITS" = splits ] && echo "" || echo "_${SPLITS#splits_}")
TAG=${TAG:-${DATASET}_${METHOD}_${STREAMS}_s${SEED}${SPL}${EPOCHS:+_${EPOCHS}ep}${SUFFIX:+_$SUFFIX}}
SAVE=exp/$TAG
# leftovers of FINISHED runs on this node (a process that did not exit after writing result.json keeps GPU memory)
for pid in $(pgrep -u "$(id -un)" -f "unimatch_plgjcl.py|unimatch_v2_plgjcl.py|train_sup_ms.py" 2>/dev/null); do
  sp=$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | grep -o -- '--save-path [^ ]*' | awk '{print $2}')
  if [ -n "$sp" ] && [ -f "$sp/result.json" ]; then kill -9 "$pid" 2>/dev/null && echo "killed leftover process $pid of finished run $sp"; fi
done
sleep 2
mkdir -p "$SAVE"
if [ -f "$SAVE/result.json" ]; then echo "already finished: $SAVE/result.json"; exit 0; fi
python - "$SAVE/config.yaml" "$DATASET" "$DATA" "$METHOD" "$SEED" "$STREAMS" "${EPOCHS:-}" "$OPTS" <<'PY'
import sys, os, yaml
out, ds, data, method, seed, streams, epochs, opts = sys.argv[1:]
c = yaml.safe_load(open("configs/%s_%s.yaml" % (ds, "v2" if method.endswith("_v2") else "ms")))
c.update(data_root=data, seed=int(seed), streams=streams)
if ds == "muses":
    c["aux_valid_mask"] = os.path.join(data, "event_fov_mask.png")
if epochs:
    c["epochs"] = int(epochs)
assert method in ("unimatch", "plgjcl", "supervised", "unimatch_v2", "plgjcl_v2"), method
c["plg"]["enable"] = method in ("plgjcl", "plgjcl_v2")
for kv in opts.split():
    k, v = kv.split("=", 1)
    d = c
    *path, last = k.split(".")
    for p in path:
        d = d[p]
    assert last in d, "unknown setting %s" % k
    d[last] = yaml.safe_load(v)
yaml.safe_dump(c, open(out, "w"), sort_keys=False)
PY
echo "run $TAG: $DATASET $METHOD streams=$STREAMS seed=$SEED splits=$SPLITS ${OPTS:+($OPTS)}"
[ "${DRYRUN:-0}" = 1 ] && { cat "$SAVE/config.yaml"; exit 0; }
SCRIPT=unimatch_plgjcl.py; [ "$METHOD" = supervised ] && SCRIPT=train_sup_ms.py
case $METHOD in *_v2) SCRIPT=unimatch_v2_plgjcl.py ;; esac
python -m torch.distributed.run --nproc_per_node=1 --master_port="$PORT" $SCRIPT \
  --config "$SAVE/config.yaml" --labeled-id-path "$LAB" --unlabeled-id-path "$UNL" \
  --val-list "$VAL" ${TEST:+--test-list "$TEST"} --save-path "$SAVE" --port "$PORT" 2>&1 | tee -a "$SAVE/train.log"
[ -f "$SAVE/result.json" ] || { echo "run $TAG ended without result.json (see $SAVE/train.log)"; exit 1; }
