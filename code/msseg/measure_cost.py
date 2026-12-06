"""Cost table of FINISHED runs (no training): parameters, inference speed and memory, training time.

For each run: parameters of the network used at test time (PLGJCL's projection / cross-sensor heads are
training-only and excluded), parameters during training (incl. those heads), inference time per image and
peak GPU memory on a two-sensor FMB image (batch 1, the run's precision, after warm-up), and the wall-clock
training time from its log.  Writes cost.json and prints a table.
usage (GPU node, env ltp, inside msseg/):
  python measure_cost.py fmb_blk_unimatch_s0 fmb_blk_D_s0 fmb_blk_v2_unimatch_s0 fmb_blk_v2_plgjcl_s0
"""
import argparse
import datetime
import json
import os
import re
import sys
import time

import torch
import yaml

import model.semseg.deeplabv3plus as dlv3
from eval_robust import amp_ok, build


def build_any(cfg):
    if str(cfg.get('backbone', '')).startswith('dinov2'):
        import v2.dpt_ms as dms
        return dms.TwoSensorDPT(cfg), dms
    return build(cfg), dlv3


TRAIN_ONLY = ('proj', 'xs_head', 'xs_pred', 'plg_proj')


def count(model, test_only):
    n = 0
    for name, p in model.named_parameters():
        if test_only and any(part in TRAIN_ONLY for part in name.split('.')):  # PLGJCL training-only heads
            continue
        n += p.numel()
    return n / 1e6


def train_hours(log):
    ts = [l[1:20] for l in open(log, errors='ignore') if re.match(r'^\[20\d\d-', l)]
    if len(ts) < 2:
        return float('nan')
    f = lambda s: datetime.datetime.strptime(s, '%Y-%m-%d %H:%M:%S')  # noqa: E731
    return (f(ts[-1]) - f(ts[0])).total_seconds() / 3600.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tags', nargs='+')
    ap.add_argument('--exp', default='exp')
    ap.add_argument('--h', type=int, default=600)
    ap.add_argument('--w', type=int, default=800)
    ap.add_argument('--iters', type=int, default=50)
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    gpu = torch.cuda.get_device_name(0) if dev == 'cuda' else 'cpu'
    rows = {}
    for tag in a.tags:
        d = os.path.join(a.exp, tag)
        if not os.path.exists(os.path.join(d, 'config.yaml')):
            print('skip %s (no config)' % tag)
            continue
        cfg = yaml.load(open(os.path.join(d, 'config.yaml')), Loader=yaml.Loader)
        sys.argv = sys.argv[:1]
        net, mod = build_any(cfg)
        mod.AMP['on'] = bool(cfg.get('amp', False)) and amp_ok(dev)
        net.to(dev).eval()
        h, w = a.h, a.w
        if str(cfg.get('backbone', '')).startswith('dinov2'):  # UniMatch V2 evaluation size (multiple of 14)
            h, w = int(h / 14 + 0.5) * 14, int(w / 14 + 0.5) * 14
        x = torch.randn(1, 7, h, w, device=dev)
        with torch.no_grad():
            for _ in range(10):
                net(x)
            if dev == 'cuda':
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            for _ in range(a.iters):
                net(x)
            if dev == 'cuda':
                torch.cuda.synchronize()
        ms = (time.time() - t0) / a.iters * 1000.0
        mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == 'cuda' else float('nan')
        log = os.path.join(d, 'train.log')
        plg_on = bool(cfg.get('plg', {}).get('enable', False))  # baselines carry no PLGJCL heads in training
        rows[tag] = {'params_test_M': round(count(net, True), 2), 'params_train_M': round(count(net, not plg_on), 2),
                     'infer_ms': round(ms, 1), 'fps': round(1000.0 / ms, 1), 'infer_mem_GB': round(mem, 2),
                     'train_h': round(train_hours(log), 2) if os.path.exists(log) else None,
                     'input': '%dx%d, 2 sensors' % (h, w), 'device': gpu,
                     'precision': 'bf16' if mod.AMP['on'] else 'fp32'}
        del net
        if dev == 'cuda':
            torch.cuda.empty_cache()
    json.dump(rows, open('cost.json', 'w'), indent=1)
    print('\nrun | params at test (M) | params in training (M) | ms / image | FPS | inference memory (GB) | training (h)')
    for t, r in rows.items():
        print('%s | %.1f | %.1f | %.1f | %.1f | %.2f | %s' % (t, r['params_test_M'], r['params_train_M'], r['infer_ms'],
                                                         r['fps'], r['infer_mem_GB'], r['train_h']))
    print('(%s, batch 1, %s)' % (gpu, ', '.join(sorted({r['precision'] for r in rows.values()}))))


if __name__ == '__main__':
    main()
