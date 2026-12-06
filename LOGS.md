# Index of all runs and logs

Every training run made for this project is included, with its configuration, training log and results.
Runs used in the paper are marked; the others are development runs (earlier variants and design exploration), kept for completeness.
The test set of each reported run was evaluated once, at the end of training. `results_reported/verify_numbers.py` recomputes the paper's numbers.

Environments: every run used one of the two released environments, `env_cross.yml` (UniMatch, UniMatch V2,
Unbiased Teacher, CroSS, evaluation and figures; exported from the env called `ltp` in some notes) or `env_mixpl.yml`
(MixPL; called `mmdet` in some notes). One log, `fmb_blk_unimatch_s0/train.log`, also shows a restart that was launched
by mistake in a different Python and stopped at once with an error before any training step; the run then resumed from
its epoch-0 checkpoint in `env_cross` and trained to epoch 79, so the reported result comes from `env_cross`.

Folder layout:
- `logs/detection_runs/<run>/`: `config.yaml`, `log.txt` (training log), `metrics.json`, `final_results.json` (validation), `test/eval_results.json` (test)
- `logs/segmentation_runs/<run>/`: `config.yaml`, `train.log`, `result.json` (validation and test, per-class IoU), `robust*.json`
- `logs/mixpl_runs/<run>/`: `result.json`, MixPL logs
- `logs/job_outputs/`: console output of the job scripts (tails of long files)
- `logs/per_frame_comparisons/<demo>/<condition>/frames.csv`: per-frame comparison of baseline and CroSS on the test set (used for the video and Fig. 2)
- `logs/results_all.json`: every number collected into one file
- `tools_paper/`: scripts that collect the logs and generate the tables, figures and video

## Detection (M3FD)

| run | use |
|---|---|
| `m3fd_base_p10_s0` | Table II/III: Unbiased Teacher, split 0 (independent run) |
| `m3fd_base_p10_s1` | Table II/III: Unbiased Teacher, split 1 (independent run) |
| `m3fd_base_start_p10_s0` | burn-in checkpoint (iteration 2,499) from which the split-0 paired runs start |
| `m3fd_full_start_p10_s1` | burn-in checkpoint (iteration 2,499) from which the split-1 paired runs start |
| `m3fd_plg_p10_s0` | development run |
| `m3fd_plg_p10_s1` | development run |
| `m3fd_v2gt_p10_s0` | development run |
| `m3fd_v2pseudo_c5_p10_s0` | development run |
| `m3fd_v2pseudo_ctl_p10_s0` | Table II/III: Unbiased Teacher, split 0 (run from the same checkpoint as CroSS) |
| `m3fd_v2pseudo_ctl_p10_s1` | Table II/III: Unbiased Teacher, split 1 (run from the same checkpoint as CroSS) |
| `m3fd_v2pseudo_fullL5_p10_s0` | Table V: size target 0.5 |
| `m3fd_v2pseudo_full_p10_s0` | Table II/III/V: CroSS, split 0 (final design) |
| `m3fd_v2pseudo_full_p10_s1` | Table II/III: CroSS, split 1 |
| `m3fd_v2pseudo_fullc10_p10_s0` | Table V: class term capped at 0.10 |
| `m3fd_v2pseudo_fulldh_p10_s0` | Table V: class term detached from box head |
| `m3fd_v2pseudo_fulldhc10_p10_s0` | development run |
| `m3fd_v2pseudo_fulldhsc_p10_s0` | development run |
| `m3fd_v2pseudo_fullsc_p10_s0` | Table V: scale-specific queues |
| `m3fd_v2pseudo_fullut_p10_s0` | Table II/III: CroSS, split 0 (from the independent UT run checkpoint) |
| `m3fd_v2pseudo_p10_s0` | development run |

## Segmentation (FMB)

| run | use |
|---|---|
| `.claims` | development run |
| `fmb_abl_contrastive_s0` | development run |
| `fmb_blk_D_p5_s0` | Table I/IV: UniMatch + CroSS 5% |
| `fmb_blk_D_p5_s1` | Table I/IV: UniMatch + CroSS 5% |
| `fmb_blk_D_s0` | Table I/IV: UniMatch + CroSS 10% |
| `fmb_blk_D_s1` | Table I/IV: UniMatch + CroSS 10% |
| `fmb_blk_Dcontr_s0` | development run |
| `fmb_blk_Dplg005_s0` | development run |
| `fmb_blk_Dplg02_s0` | development run |
| `fmb_blk_Dxs025_s0` | development run |
| `fmb_blk_Dxs1_s0` | development run |
| `fmb_blk_G_s0` | development run |
| `fmb_blk_abl_jepaonly_p5_s0` | Table IV: cross-sensor prediction only (5%) |
| `fmb_blk_abl_jepaonly_p5_s1` | Table IV: cross-sensor prediction only (5%) |
| `fmb_blk_abl_jepaonly_s0` | Table IV: cross-sensor prediction only (10%) |
| `fmb_blk_abl_jepaonly_s1` | Table IV: cross-sensor prediction only (10%) |
| `fmb_blk_abl_plgonly_p5_s0` | Table IV: class-level contrast only (5%) |
| `fmb_blk_abl_plgonly_p5_s1` | Table IV: class-level contrast only (5%) |
| `fmb_blk_abl_plgonly_s0` | Table IV: class-level contrast only (10%) |
| `fmb_blk_abl_plgonly_s1` | Table IV: class-level contrast only (10%) |
| `fmb_blk_supervised_full` | Table I reference: supervised, all labels (split 0) |
| `fmb_blk_supervised_full_s1` | Table I reference: supervised, all labels (split 1) |
| `fmb_blk_supervised_s0` | development run |
| `fmb_blk_unimatch_p5_s0` | Table I/IV: UniMatch 5% |
| `fmb_blk_unimatch_p5_s1` | Table I/IV: UniMatch 5% |
| `fmb_blk_unimatch_rgb_s0` | development run |
| `fmb_blk_unimatch_s0` | Table I/IV: UniMatch 10% |
| `fmb_blk_unimatch_s1` | Table I/IV: UniMatch 10% |
| `fmb_blk_v2_plgjcl_s0` | Table I: UniMatch V2 + CroSS |
| `fmb_blk_v2_plgjcl_s1` | Table I: UniMatch V2 + CroSS |
| `fmb_blk_v2_unimatch_s0` | Table I: UniMatch V2 |
| `fmb_blk_v2_unimatch_s1` | Table I: UniMatch V2 |
| `fmb_plgjcl_s0` | development run |
| `fmb_plgjcl_s0_jepa05` | development run |
| `fmb_plgjcl_s1` | development run |
| `fmb_plgjcl_s1_nofade` | development run |
| `fmb_supervised_full` | development run |
| `fmb_supervised_s0` | development run |
| `fmb_tune_weight0.05_tau0.5` | development run |
| `fmb_tune_weight0.1_tau0.3` | development run |
| `fmb_tune_weight0.1_tau0.5` | development run |
| `fmb_tune_weight0.2_tau0.5` | development run |
| `fmb_unimatch_rgb_s0` | development run |
| `fmb_unimatch_s0` | development run |
| `fmb_unimatch_s0_p5` | development run |
| `fmb_unimatch_s1` | development run |
| `scr_D_sens` | development run |
| `scr_D_sens_drop` | development run |
| `scr_nocap` | development run |
| `scr_nocap_jepa05` | development run |
| `scr_nocap_xs05` | development run |

## MixPL (M3FD)

| run | use |
|---|---|
| `m3fd_mixpl_base_p10_s0` | Table II: MixPL, split 0 |
| `m3fd_mixpl_base_p10_s1` | Table II: MixPL, split 1 |
| `m3fd_mixpl_plg_p10_s0` | development run |
| `m3fd_mixpl_plg_p10_s1` | development run |
| `m3fd_mixpl_v2gt_p10_s0` | development run |
| `m3fd_mixpl_v2pseudo_p10_s0` | development run |
| `m3fd_mixpl_xsonly_p10_s0` | development run |
