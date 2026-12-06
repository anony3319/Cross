"""Train MixPL / MixPL + PLGJCL on M3FD (two sensors), then evaluate the final EMA teacher ONCE on the test set.

Validation (the validation blocks of tools/make_m3fd_val.py, val.json) every --val-interval iterations; the test
set (test.json) is evaluated once, at the end.  Writes <work-dir>/result.json:
  {"val": {teacher and student COCO metrics}, "test": {teacher COCO metrics}, ...}
Re-running the same command resumes from the last checkpoint; a finished run is skipped.

  MODE  base    official MixPL (two sensors)
        plg     + PLGJCL (PLGJCL-clean on ground-truth box patches + cross-sensor JEPA term)
        xsonly  + cross-sensor term only          plgonly  + PLGJCL-clean term only
usage (GPU node, env mmdet, inside MixPL-main/):
  python projects/MSMixPL/train_m3fd.py --mode base --split p10_s0 --root .../M3FD --ckpt .../resnet50_msra-5891d200.pth
"""
import argparse
import json
import os
import os.path as osp
import sys
import time

HERE = osp.dirname(osp.abspath(__file__))
ROOT = osp.dirname(osp.dirname(HERE))
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402
from mmengine.config import Config  # noqa: E402
from mmengine.runner import Runner  # noqa: E402


def evaluate(runner, dl_cfg, ev_cfg, predict_on='teacher'):
    """The TestLoop of mmengine, run on a given dataloader / evaluator (teacher or student)."""
    model = runner.model.module if hasattr(runner.model, 'module') else runner.model
    old = model.semi_test_cfg.get('predict_on', 'teacher')
    model.semi_test_cfg['predict_on'] = predict_on
    dl = runner.build_dataloader(dl_cfg)
    ev = runner.build_evaluator(ev_cfg)
    ev.dataset_meta = dl.dataset.metainfo
    model.eval()
    with torch.no_grad():
        for batch in dl:
            outs = model.test_step(batch)
            ev.process(data_samples=outs, data_batch=batch)
    res = ev.evaluate(len(dl.dataset))
    model.semi_test_cfg['predict_on'] = old
    return {k: float(v) for k, v in res.items() if isinstance(v, (int, float))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['base', 'plg', 'xsonly', 'plgonly', 'v2gt', 'v2pseudo', 'v2off'], default='plg')
    ap.add_argument('--split', default='p10_s0', help='labeled_<split>.json / unlabeled_<split>.json in --semi')
    ap.add_argument('--root', required=True, help='M3FD root (file_name / aux_file_name are relative to it)')
    ap.add_argument('--semi', default=None, help='folder of make_m3fd_val.py (default <root>/semi_val)')
    ap.add_argument('--ckpt', required=True, help='resnet50_msra-5891d200.pth (MSRA caffe ImageNet R-50)')
    ap.add_argument('--iters', type=int, default=20000)
    ap.add_argument('--val-interval', type=int, default=2000)
    ap.add_argument('--batch', type=int, default=10, help='images per iteration, 1:4 labelled:unlabelled')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--work-dir', default=None)
    ap.add_argument('--no-amp', action='store_true')
    ap.add_argument('--config', default=osp.join(HERE, 'configs', 'msmixpl_faster-rcnn_m3fd.py'))
    ap.add_argument('--check', action='store_true', help='tiny CPU run for the login-node check')
    ap.add_argument('--tag', default='', help='suffix of the work dir (a PLGJCL setting)')
    ap.add_argument('--v2-start', type=float, default=0.0, help='v2: PLGJCL starts at this fraction of --iters')
    ap.add_argument('--xs-ratio', type=float, default=0.0, help='v2: cap of the cross-sensor loss (share of detection)')
    ap.add_argument('--xs-stages', default='1,1,1', help='v2: weights of the cross-sensor term on C3,C4,C5 (0,0,1 = C5)')
    ap.add_argument('--cls-ratio', type=float, default=None, help='v2: cap of the class term (default: config, 0.2)')
    ap.add_argument('--no-test', action='store_true',
                    help='stop after the final validation (result_val.json); re-running without it adds the test')
    a = ap.parse_args()
    semi = a.semi or osp.join(a.root, 'semi_val')
    seed = int(a.split.rsplit('_s', 1)[-1])
    wd = a.work_dir or osp.join(ROOT, 'work_dirs', 'm3fd_mixpl_%s%s_%s' % (a.mode, '_' + a.tag if a.tag else '', a.split))
    res_path = osp.join(wd, 'result.json')
    if osp.exists(res_path) and not a.check:
        print('finished already: %s' % res_path)
        print(open(res_path).read())
        return
    jl, ju = osp.join(semi, 'labeled_%s.json' % a.split), osp.join(semi, 'unlabeled_%s.json' % a.split)
    jv, jt = osp.join(semi, 'val.json'), osp.join(semi, 'test.json')
    for f in (jl, ju, jv, jt, a.ckpt):
        assert osp.exists(f), 'missing %s' % f

    if a.mode.startswith('v2') and a.config.endswith('msmixpl_faster-rcnn_m3fd.py'):
        a.config = osp.join(HERE, 'configs', 'msmixpl_v2_faster-rcnn_m3fd.py')
    cfg = Config.fromfile(a.config)
    root = a.root.rstrip('/') + '/'
    ds = cfg.train_dataloader.dataset.datasets
    ds[0].ann_file, ds[1].ann_file = jl, ju
    for d in (ds[0], ds[1], cfg.val_dataloader.dataset, cfg.test_dataloader.dataset):
        d.data_prefix = dict(img=root)
    cfg.val_dataloader.dataset.ann_file, cfg.val_evaluator.ann_file = jv, jv
    cfg.test_dataloader.dataset.ann_file, cfg.test_evaluator.ann_file = jt, jt
    cfg.model.detector.backbone.init_cfg.checkpoint = a.ckpt
    cfg.train_dataloader.batch_size = a.batch
    cfg.train_dataloader.sampler.batch_size = a.batch
    assert a.batch % 5 == 0, '--batch must keep the 1:4 ratio (multiple of 5)'
    cfg.train_dataloader.num_workers = a.workers
    # MixPL's cache holds the unlabelled images of the last 2 iterations (official: 8 = 2 x 4 per GPU; mixup draws
    # from the older, mosaic from the newer half), so it scales with the unlabelled batch
    cfg.model.semi_train_cfg.cache_size = 2 * (a.batch * 4 // 5)
    cfg.train_cfg.max_iters = a.iters
    cfg.train_cfg.val_interval = a.val_interval
    pc = cfg.model.semi_train_cfg.plg
    pc.enabled = a.mode in ('plg', 'plgonly')
    pc.xs_enabled = a.mode in ('plg', 'xsonly')
    pc.seed, pc.max_iters, pc.burn_iters = seed, a.iters, int(0.2 * a.iters)  # warm-up = 20%, as the UT runs
    if a.mode.startswith('v2'):  # PLGJCL v2: v2gt (variant 2, GT objects) / v2pseudo (variant 1) / v2off (baseline)
        pc.v2 = a.mode != 'v2off'
        pc.v2_pseudo = a.mode == 'v2pseudo'
        pc.v2_start = int(a.v2_start * a.iters)
        pc.xs_weight_ratio = a.xs_ratio
        pc.xs_stage_weights = tuple(float(x) for x in a.xs_stages.split(','))
        if a.cls_ratio is not None:
            pc.weight_ratio = a.cls_ratio
    cfg.randomness = dict(seed=seed)
    cfg.work_dir = wd
    if a.no_amp or not torch.cuda.is_available():
        cfg.optim_wrapper.type = 'OptimWrapper'
        cfg.optim_wrapper.pop('loss_scale', None)
    if a.check:  # a few iterations on CPU with tiny settings
        cfg.train_cfg.val_interval = 10 ** 9
        cfg.default_hooks.checkpoint.interval = 10 ** 9
        cfg.default_hooks.logger.interval = 1
        def shrink(x):  # small images on CPU
            if isinstance(x, dict):
                for k, v in x.items():
                    if k == 'scale' and isinstance(v, (list, tuple)):
                        x[k] = (320, 224) if isinstance(v[0], int) else [(320, 160), (320, 256)]
                    else:
                        shrink(v)
            elif isinstance(x, list):
                for v in x:
                    shrink(v)
        for d in (cfg.train_dataloader, cfg.val_dataloader, cfg.test_dataloader):
            shrink(d)
        cfg.model.semi_train_cfg.mosaic_shape = [(100, 100), (200, 200)]
        for d in (cfg.train_dataloader, cfg.val_dataloader, cfg.test_dataloader):
            d.num_workers = 0
            d.persistent_workers = False
        cfg.resume = False
    print('[%s] M3FD MixPL mode=%s split=%s iters=%d batch=%d -> %s' % (time.strftime('%F %T'), a.mode, a.split,
                                                                         a.iters, a.batch, wd), flush=True)
    runner = Runner.from_cfg(cfg)
    runner.train()
    if a.check and a.no_test:  # install check only: training steps, no evaluation at all
        print('CHECK OK: %d training iterations of mode %s finished' % (a.iters, a.mode), flush=True)
        return

    print('[%s] final evaluation: validation (teacher, student), then test (teacher, once)' % time.strftime('%F %T'),
          flush=True)
    vdl = dict(cfg.val_dataloader, persistent_workers=False)
    res = {'mode': a.mode, 'split': a.split, 'iters': a.iters, 'batch': a.batch,
           'val_teacher': evaluate(runner, vdl, cfg.val_evaluator, 'teacher'),
           'val_student': evaluate(runner, vdl, cfg.val_evaluator, 'student')}
    if a.no_test and not a.check:  # test held back until the variant is chosen on validation
        json.dump(res, open(osp.join(wd, 'result_val.json'), 'w'), indent=1)
        g = lambda r, k: 100 * r.get('coco/bbox_%s' % k, float('nan'))  # noqa: E731
        print('m3fd_mixpl_%s_%s  val AP %.2f AP50 %.2f | test held back' % (
            a.mode, a.split, g(res['val_teacher'], 'mAP'), g(res['val_teacher'], 'mAP_50')), flush=True)
        return
    res['test_teacher'] = evaluate(runner, cfg.test_dataloader, cfg.test_evaluator, 'teacher')
    if a.check:
        print(json.dumps(res, indent=1))
        return
    json.dump(res, open(res_path, 'w'), indent=1)
    g = lambda r, k: 100 * r.get('coco/bbox_%s' % k, float('nan'))  # noqa: E731
    print('m3fd_mixpl_%s_%s  val AP %.2f AP50 %.2f | TEST AP %.2f AP50 %.2f' % (
        a.mode, a.split, g(res['val_teacher'], 'mAP'), g(res['val_teacher'], 'mAP_50'),
        g(res['test_teacher'], 'mAP'), g(res['test_teacher'], 'mAP_50')), flush=True)


if __name__ == '__main__':
    main()
