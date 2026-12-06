#!/bin/bash
# Collects everything the paper needs from ONE account into one small archive (login node, no GPU, read-only:
# nothing is changed or deleted; checkpoints and images are never copied).
#   results / configs / robustness jsons of every run, the end of every log (timing + memory for the cost table),
#   the MixPL results, and the source code of msseg and msdet (for the qualitative scripts and the code release).
# usage (login node, inside the workspace folder ($ROOT)):   bash collect_paper.sh
# result: paper_bundle_<account>.tar.gz  (a few MB) -> download it and attach it in the chat
set -u
ROOT=$(pwd)
ACC=$(whoami | cut -d. -f1)
B=$ROOT/paper_bundle_$ACC
rm -rf "$B"; mkdir -p "$B"
small() {  # copy small text-like files of a folder tree; tail big logs
  local src=$1 dst=$2
  [ -d "$src" ] || return 0
  find "$src" -type f \( -name '*.json' -o -name '*.yaml' -o -name '*.yml' -o -name '*.txt' -o -name '*.log' \
       -o -name '*.out' -o -name 'last_checkpoint' -o -name '*.csv' \) 2>/dev/null | while read -r f; do
    rel=${f#$src/}; mkdir -p "$dst/$(dirname "$rel")"
    sz=$(stat -c %s "$f")
    if [ "$sz" -lt 3000000 ]; then cp "$f" "$dst/$rel"
    else tail -n 300 "$f" > "$dst/$rel.tail"; fi
  done
}
code() {  # source code only (no outputs, data, checkpoints)
  local src=$1 dst=$2
  [ -d "$src" ] || return 0
  (cd "$src" && find . -type f \( -name '*.py' -o -name '*.sh' -o -name '*.yaml' -o -name '*.yml' -o -name '*.md' \
       -o -name '*.txt' -o -name '*.cfg' \) -size -1000k \
       -not -path './exp/*' -not -path './output/*' -not -path './work_dirs/*' -not -path './data/*' \
       -not -path '*/__pycache__/*' -not -path './*/output/*' 2>/dev/null) | while read -r f; do
    mkdir -p "$dst/$(dirname "$f")"; cp "$src/$f" "$dst/$f"
  done
}
echo "[1/5] detection runs";   small "$ROOT/msdet/det/output" "$B/det_output"
for f in "$ROOT"/msdet/det/*.out "$ROOT"/msdet/det/robust*.json "$ROOT"/msdet/det/*.txt; do
  [ -f "$f" ] && { mkdir -p "$B/det_top"; tail -n 400 "$f" > "$B/det_top/$(basename "$f")"; }
done
echo "[2/5] MixPL runs";       small "$ROOT/MixPL-main/work_dirs" "$B/mixpl_work_dirs"
for f in "$ROOT"/MixPL-main/*.out; do [ -f "$f" ] && { mkdir -p "$B/mixpl_top"; tail -n 200 "$f" > "$B/mixpl_top/$(basename "$f")"; }; done
echo "[3/5] segmentation runs"; small "$ROOT/msseg/exp" "$B/seg_exp"
for f in "$ROOT"/msseg/*.out "$ROOT"/msseg/*.log; do [ -f "$f" ] && { mkdir -p "$B/seg_top"; tail -n 300 "$f" > "$B/seg_top/$(basename "$f")"; }; done
echo "[4/5] source code";      code "$ROOT/msseg" "$B/code_msseg"; code "$ROOT/msdet" "$B/code_msdet"
code "$ROOT/MixPL-main/projects" "$B/code_mixpl_projects"
echo "[5/5] listing";          { echo "account $ACC  $(date)"; du -sh "$ROOT"/* 2>/dev/null
  ls -la "$ROOT"/msdet/det/output "$ROOT"/msseg/exp "$ROOT"/MixPL-main/work_dirs 2>/dev/null; } > "$B/LISTING.txt"
tar -czf "$B.tar.gz" -C "$ROOT" "paper_bundle_$ACC" && rm -rf "$B"
echo "DONE -> $B.tar.gz  ($(du -h "$B.tar.gz" | cut -f1))"
