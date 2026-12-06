"""Sensor-failure evaluation of FINISHED runs (no training; same procedure for every method).
For each run it loads exp/<tag>/latest.pth (the final model, the one result.json reports) and evaluates on the
run's validation list and test list under:
  full      both sensors (= the normal number)
  dark      visible image darkened to 25% brightness (night / under-exposure); infrared unchanged
  no_ir     infrared camera dead (its channels blank), fused model as is
  no_vis    visible camera dead (its channels blank), fused model as is
  vis_path  only the visible branch decoded (a robot that knows the infrared camera is dead switches to it)
  ir_path   only the infrared branch decoded
Results: exp/<tag>/robust.json and a table on screen.  Decisions are never taken on the test columns.
usage (GPU node, env ltp, inside msseg/):  python eval_robust.py fmb_blk_unimatch_s0 fmb_blk_D_s0 fmb_blk_G_s0
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

import model.semseg.deeplabv3plus as dlv3
from dataset.ms import MSSemiDataset
from model.semseg.deeplabv3plus import DeepLabV3Plus
from util.utils import intersectionAndUnion

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
MODES = ['full', 'dark', 'no_ir', 'no_vis', 'vis_path', 'ir_path']


def build(cfg):
    if cfg.get('plg', {}).get('enable', False):
        sys.argv = sys.argv[:1]
        from unimatch_plgjcl import PLGNet
        return PLGNet(cfg)
    return DeepLabV3Plus(cfg)


def amp_ok(dev):
    """The training script's start-up check: bf16 autocast if this GPU / PyTorch supports it."""
    try:
        with torch.autocast(dev, dtype=torch.bfloat16):
            F.conv2d(torch.randn(1, 8, 16, 16, device=dev), torch.randn(8, 8, 3, 3, device=dev),
                     padding=2, dilation=2).float().sum().item()
        return True
    except RuntimeError:
        return False


def corrupt(x, mode):
    x = x.clone()
    if mode == 'dark':
        m, s = MEAN.to(x), STD.to(x)
        x[:, 0:3] = ((x[:, 0:3] * s + m) * 0.25 - m) / s
    elif mode == 'no_ir':
        x[:, 3:6] = 0
    elif mode == 'no_vis':
        x[:, 0:3] = 0
    return x


@torch.no_grad()
def predict(net, x, mode):
    seg = net.seg if hasattr(net, 'seg') else net
    if mode in ('vis_path', 'ir_path'):
        with torch.autocast('cuda' if x.is_cuda else 'cpu', dtype=torch.bfloat16, enabled=dlv3.AMP['on']):
            seg.backbone.base_forward(x)
            L = seg.backbone.last
            k = 'v' if mode == 'vis_path' else 'a'
            out = seg._decode(L['c1' + k], L['c4' + k])
            out = F.interpolate(out, size=x.shape[-2:], mode='bilinear', align_corners=True)
        return out.float()
    return net(corrupt(x, mode)).float()


@torch.no_grad()
def miou(net, loader, mode, cfg, dev):
    inter, union = 0, 0
    for img, mask, _ in loader:
        pred = predict(net, img.to(dev), mode).argmax(1)
        i, u, _ = intersectionAndUnion(pred.cpu().numpy(), mask.numpy(), cfg['nclass'], 255)
        inter, union = inter + i, union + u
    iou = inter / (union + 1e-10) * 100.0
    cls = list(cfg['eval_classes']) if cfg.get('eval_classes') else list(range(cfg['nclass']))
    return float(np.mean(iou[cls]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tags', nargs='+')
    ap.add_argument('--exp', default='exp')
    ap.add_argument('--teacher', action='store_true',
                    help='PLGJCL runs: evaluate the EMA teacher saved in latest.pth (runs without one: the model)')
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    rows = []
    for tag in a.tags:
        d = os.path.join(a.exp, tag)
        if not os.path.exists(os.path.join(d, 'result.json')):
            print('skip %s (not finished)' % tag)
            continue
        cfg = yaml.load(open(os.path.join(d, 'config.yaml')), Loader=yaml.Loader)
        res = json.load(open(os.path.join(d, 'result.json')))
        dlv3.AMP['on'] = bool(cfg.get('amp', False)) and amp_ok(dev)  # same precision as the training script
        net = build(cfg)
        try:
            ck = torch.load(os.path.join(d, 'latest.pth'), map_location='cpu', weights_only=False)
        except TypeError:  # PyTorch < 1.13
            ck = torch.load(os.path.join(d, 'latest.pth'), map_location='cpu')
        which = 'teacher' if (a.teacher and 'teacher' in ck) else 'model'
        sd = ck[which]
        del ck
        net.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in sd.items()})
        net.to(dev).eval()
        modes = MODES if cfg.get('streams') == 'two' else ['full', 'dark']
        out = {}
        for split, lst in (('val', res.get('val_list')), ('test', res.get('test_list'))):
            if not lst:
                continue
            ds = MSSemiDataset(cfg, 'val', id_path=lst)
            loader = DataLoader(ds, batch_size=1, num_workers=2, shuffle=False)
            for m in modes:
                out['%s_%s' % (split, m)] = miou(net, loader, m, cfg, dev)
        json.dump(out, open(os.path.join(d, 'robust_teacher.json' if which == 'teacher' else 'robust.json'), 'w'), indent=1)
        chk = out.get('test_full', out.get('val_full'))
        ref = res.get('test_miou', res.get('val_miou'))
        if which == 'teacher':
            print('%s [EMA teacher]: val full = %.2f (compare with the log line "Evaluation EMA teacher")'
                  % (tag, out.get('val_full', float('nan'))))
        else:
            print('%s: full = %.2f (result.json: %.2f)' % (tag, chk, ref))
        rows.append((tag + (' [teacher]' if which == 'teacher' else ''), out))
        del net
        if dev == 'cuda':
            torch.cuda.empty_cache()
    for split in ('val', 'test'):
        print('\n%s mIoU | %s' % (split, ' | '.join(MODES)))
        for tag, out in rows:
            print('%s | %s' % (tag, ' | '.join('%.2f' % out[k] if k in out else '-'
                                               for k in ['%s_%s' % (split, m) for m in MODES])))


if __name__ == '__main__':
    main()
