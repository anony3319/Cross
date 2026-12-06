#!/bin/bash
# Real test-set comparison videos + stills for the project page and the paper figures (ONE GPU, ~40 min).
# Evaluation only (finished runs, no training).  usage (GPU node, inside the workspace folder ($ROOT)):  bash run_slider.sh
ROOT=$(pwd)
# activate the training env in the shell BEFORE running this script (conda activation inside scripts is unreliable)
python -c "import torch, cv2, yaml; print('env ok:', torch.__version__)" || { echo "WRONG ENV: run  conda activate cross  first"; exit 1; }
mkdir -p "$ROOT/slider"
cd "$ROOT/msseg"
python make_slider.py fmb_blk_v2_unimatch_s1 fmb_blk_v2_plgjcl_s1 --out "$ROOT/slider/seg_v2_s1"
python make_slider.py fmb_blk_v2_unimatch_s0 fmb_blk_v2_plgjcl_s0 --out "$ROOT/slider/seg_v2_s0"
python make_slider.py fmb_blk_unimatch_s0 fmb_blk_D_s0 --out "$ROOT/slider/seg_v1_s0"
python make_slider.py fmb_blk_unimatch_s1 fmb_blk_D_s1 --out "$ROOT/slider/seg_v1_s1"
cd "$ROOT/msdet/det"
export M3FD_ROOT=$ROOT/M3FD PYTHONPATH=$ROOT/msdet:${PYTHONPATH:-}
python tools/make_slider_det.py --split p10_s1 --out "$ROOT/slider/det_s1" \
    UT=output/m3fd_base_p10_s1/model_final.pth PLGJCL=output/m3fd_v2pseudo_full_p10_s1/model_final.pth
python tools/make_slider_det.py --split p10_s0 --out "$ROOT/slider/det_s0" \
    UT=output/m3fd_base_p10_s0/model_final.pth PLGJCL=output/m3fd_v2pseudo_fullut_p10_s0/model_final.pth
cd "$ROOT" && tar -czf slider.tar.gz slider && echo "SLIDER_DONE -> $ROOT/slider.tar.gz ($(du -h slider.tar.gz | cut -f1))"
