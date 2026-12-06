"""Synchronised comparison videos for the project page slider (FMB segmentation, finished runs, no training).

For every frame of the run's TEST list (frame order, so test segments play as clips) it renders five aligned
streams of identical size:
    vis   visible image as the model sees it (darkened in 'dark' mode)      ir   infrared image
    a     method A prediction over the visible image                       b    method B prediction (ours)
    gt    ground truth over the visible image
and writes <out>/<mode>/<stream>.mp4 (H.264, browser-playable, if ffmpeg exists), frames.csv (per-frame mIoU of A and
B, gain, visible brightness), and stills of selected frames (top gains, worst, random) for the paper figure.
Works for UniMatch (DeepLabV3+, 'model') and UniMatch V2 (DINOv2 + DPT, EMA teacher 'model_ema') runs; predictions are
made exactly as each training script evaluates them.  Modes: full (both sensors), dark (visible at 25 %).
usage (GPU node, env ltp, inside msseg/):
  python make_slider.py fmb_blk_v2_unimatch_s1 fmb_blk_v2_plgjcl_s1 --out slider_seg_v2
  python make_slider.py fmb_blk_unimatch_s1 fmb_blk_D_s1 --out slider_seg_v1
"""
import argparse
import csv
import json
import os
import random
import shutil
import subprocess
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

_argv = sys.argv
sys.argv = sys.argv[:1]
import model.semseg.deeplabv3plus as dlv3  # noqa: E402
from dataset.ms import MSSemiDataset  # noqa: E402
from eval_robust import amp_ok, build, corrupt, predict  # noqa: E402
from make_demo import colour, frame_miou  # noqa: E402
sys.argv = _argv


def tload(p):
    try:
        return torch.load(p, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(p, map_location='cpu')


def load(d, dev):
    cfg = yaml.load(open(os.path.join(d, 'config.yaml')), Loader=yaml.Loader)
    res = json.load(open(os.path.join(d, 'result.json')))
    ck = tload(os.path.join(d, 'latest.pth'))
    if str(cfg.get('backbone', '')).startswith('dinov2'):
        import v2.dpt_ms as dpt
        net, sd, kind = dpt.TwoSensorDPT(cfg), ck['model_ema'], 'v2'
        dpt.AMP['on'] = bool(cfg.get('amp', False)) and amp_ok(dev)
    else:
        net, sd, kind = build(cfg), ck['model'], 'v1'
        dlv3.AMP['on'] = bool(cfg.get('amp', False)) and amp_ok(dev)
    del ck
    net.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in sd.items()})
    return cfg, res, net.to(dev).eval(), kind


@torch.no_grad()
def infer(net, kind, x, mode):
    if kind == 'v1':
        return predict(net, x, mode)
    x = corrupt(x, mode) if mode != 'full' else x
    h, w = x.shape[-2:]
    nh, nw = int(h / 14 + 0.5) * 14, int(w / 14 + 0.5) * 14
    out = net(F.interpolate(x, (nh, nw), mode='bilinear', align_corners=True))
    return F.interpolate(out, (h, w), mode='bilinear', align_corners=True).float()


def blend(vis, lbl, alpha=0.6):
    out = vis.copy()
    ok = lbl != 255
    out[ok] = (vis[ok] * (1 - alpha) + colour(lbl)[ok] * alpha).astype(np.uint8)
    return out


def encode(fdir, mp4, fps):
    exe = shutil.which('ffmpeg')
    if not exe:
        try:  # pip install imageio-ffmpeg ships a static ffmpeg
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:  # noqa: BLE001
            return False
    r = subprocess.run([exe, '-y', '-loglevel', 'error', '-framerate', str(fps), '-i', os.path.join(fdir, '%05d.jpg'),
                        '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23',
                        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', mp4])
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_a', help='baseline run (exp/<tag>)')
    ap.add_argument('run_b', help='our run (exp/<tag>)')
    ap.add_argument('--modes', nargs='+', default=['full', 'dark'])
    ap.add_argument('--exp', default='exp')
    ap.add_argument('--out', default='slider_seg')
    ap.add_argument('--width', type=int, default=640)
    ap.add_argument('--fps', type=float, default=6)
    ap.add_argument('--max-frames', type=int, default=0)
    ap.add_argument('--stills', type=int, default=8, help='frames kept as stills: N top gains, N/2 worst, N/2 random')
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg, res_b, net_b, kind_b = load(os.path.join(a.exp, a.run_b), dev)
    _cfg_a, res_a, net_a, kind_a = load(os.path.join(a.exp, a.run_a), dev)
    cls = list(cfg['eval_classes']) if cfg.get('eval_classes') else list(range(cfg['nclass']))
    ds = MSSemiDataset(cfg, 'val', id_path=res_b['test_list'])
    n = len(ds) if a.max_frames <= 0 else min(len(ds), a.max_frames)
    streams = ['vis', 'ir', 'a', 'b', 'gt']
    os.makedirs(a.out, exist_ok=True)
    json.dump({'run_a': a.run_a, 'run_b': a.run_b, 'frames': n, 'fps': a.fps, 'modes': a.modes,
               'test_miou_a_reported': res_a.get('test_miou'), 'test_miou_b_reported': res_b.get('test_miou')},
              open(os.path.join(a.out, 'info.json'), 'w'), indent=1)
    for mode in a.modes:
        md = os.path.join(a.out, mode)
        for s in streams:
            os.makedirs(os.path.join(md, s), exist_ok=True)
        rows = []
        for i in range(n):
            x, mask, line = ds[i]
            img, _, aux, _ = ds._load(line)
            gt = mask.numpy()
            pa = infer(net_a, kind_a, x[None].to(dev), mode).argmax(1)[0].cpu().numpy()
            pb = infer(net_b, kind_b, x[None].to(dev), mode).argmax(1)[0].cpu().numpy()
            vis = np.array(img)
            bright = float(vis.mean())
            if mode == 'dark':
                vis = (vis * 0.25).astype(np.uint8)
            ir = np.array(aux)
            h = int(round(vis.shape[0] * a.width / vis.shape[1])) // 2 * 2
            frames = {'vis': vis, 'ir': ir, 'a': blend(vis, pa), 'b': blend(vis, pb), 'gt': blend(vis, gt)}
            for s, im in frames.items():
                im = cv2.resize(im, (a.width, h), interpolation=cv2.INTER_AREA)
                cv2.imwrite(os.path.join(md, s, '%05d.jpg' % i), cv2.cvtColor(im, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
            ma, mb = frame_miou(pa, gt, cls), frame_miou(pb, gt, cls)
            rows.append([i, os.path.basename(line.split()[0]), round(ma, 2), round(mb, 2), round(mb - ma, 2),
                         round(bright, 1)])
        with open(os.path.join(md, 'frames.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['index', 'frame', 'miou_a', 'miou_b', 'gain', 'visible_brightness'])
            w.writerows(rows)
        ok = all(encode(os.path.join(md, s), os.path.join(md, s + '.mp4'), a.fps) for s in streams)
        # stills: top gains, worst, random (so the figure can show typical frames too)
        val = [r for r in rows if r[4] == r[4]]
        top = [r[0] for r in sorted(val, key=lambda r: -r[4])[:a.stills]]
        worst = [r[0] for r in sorted(val, key=lambda r: r[4])[:max(1, a.stills // 2)]]
        rnd = random.Random(0).sample([r[0] for r in val], min(len(val), max(1, a.stills // 2)))
        keep = {'top': top, 'worst': worst, 'random': rnd}
        sd = os.path.join(md, 'stills')
        for tag, idx in keep.items():
            for i in idx:
                for s in streams:
                    os.makedirs(os.path.join(sd, tag), exist_ok=True)
                    shutil.copy(os.path.join(md, s, '%05d.jpg' % i), os.path.join(sd, tag, '%05d_%s.jpg' % (i, s)))
        if ok:  # videos made: the frame folders are not needed any more
            for s in streams:
                shutil.rmtree(os.path.join(md, s))
        g = [r[4] for r in val]
        print('SLIDER %s %s: %d frames, mean mIoU A %.2f B %.2f, B better on %d / %d frames, videos %s'
              % (a.out, mode, len(rows), np.mean([r[2] for r in val]), np.mean([r[3] for r in val]),
                 sum(v > 0 for v in g), len(g), 'H.264' if ok else 'NOT made (frames kept)'), flush=True)


if __name__ == '__main__':
    main()
