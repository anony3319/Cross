"""Demo video + qualitative figures from FINISHED runs (no training).
For every image of a list (default: the run's test list, in frame order, so the test segments play as short clips)
it draws one panel:
    visible | infrared | ground truth
    method A | method B | difference (green: only B correct, red: only A correct)
and writes  <out>/<name>_<mode>.mp4  (H.264 if ffmpeg is installed), the panels as JPEGs, and
<out>/<name>_<mode>_frames.csv with the per-frame mIoU of A and B (to pick BOTH good and bad examples for the paper).
Modes as in eval_robust.py: full, dark (visible at 25% brightness), no_ir (infrared camera dead), no_vis.
usage (GPU node, env ltp, inside msseg/):
  python make_demo.py fmb_blk_unimatch_s0 fmb_blk_D_s0 --names UniMatch PLGJCL --modes full dark no_ir
"""
import argparse
import csv
import json
import os
import shutil
import subprocess

import cv2
import numpy as np
import torch
import yaml

import model.semseg.deeplabv3plus as dlv3
from dataset.ms import MSSemiDataset
from eval_robust import amp_ok, build, predict

PAL = np.array([(128, 64, 128), (244, 35, 232), (70, 70, 70), (250, 170, 30), (220, 220, 0), (107, 142, 35),
                (70, 130, 180), (220, 20, 60), (0, 0, 142), (0, 0, 70), (0, 60, 100), (0, 0, 230), (119, 11, 32),
                (153, 153, 153)], np.uint8)
NAMES = ['road', 'sidewalk', 'building', 'traffic light', 'traffic sign', 'vegetation', 'sky', 'person', 'car',
         'truck', 'bus', 'motorcycle', 'bicycle', 'pole']
TITLE = {'full': 'both sensors', 'dark': 'visible darkened to 25%', 'no_ir': 'infrared camera off',
         'no_vis': 'visible camera off'}


def colour(lbl):
    out = np.zeros(lbl.shape + (3,), np.uint8)
    ok = lbl != 255
    out[ok] = PAL[np.clip(lbl[ok], 0, len(PAL) - 1)]
    return out


def tile(rgb, text, w):
    h = int(round(rgb.shape[0] * w / rgb.shape[1]))
    t = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(t, (0, 0), (w, 26), (0, 0, 0), -1)
    cv2.putText(t, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def legend(w, cls):
    n = len(cls)
    per = max(1, w // 150)
    rows = (n + per - 1) // per
    img = np.full((rows * 24 + 6, w, 3), 255, np.uint8)
    cls = list(cls) + [None]  # last entry: unlabelled pixels (black)
    rows = (len(cls) + per - 1) // per
    img = np.full((rows * 24 + 6, w, 3), 255, np.uint8)
    for k, c in enumerate(cls):
        x, y = (k % per) * 150 + 8, (k // per) * 24 + 6
        cv2.rectangle(img, (x, y), (x + 16, y + 16), (0, 0, 0) if c is None else tuple(int(v) for v in PAL[c]), -1)
        cv2.putText(img, 'unlabelled' if c is None else NAMES[c], (x + 22, y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def frame_miou(pred, gt, cls):
    v = []
    for c in cls:
        p, g = pred == c, gt == c
        u = np.logical_or(p, g)[gt != 255].sum()
        if (g & (gt != 255)).sum() > 0:
            v.append(np.logical_and(p, g)[gt != 255].sum() / max(u, 1))
    return 100.0 * float(np.mean(v)) if v else float('nan')


def load_run(d, dev):
    cfg = yaml.load(open(os.path.join(d, 'config.yaml')), Loader=yaml.Loader)
    res = json.load(open(os.path.join(d, 'result.json')))
    net = build(cfg)
    try:
        sd = torch.load(os.path.join(d, 'latest.pth'), map_location='cpu', weights_only=False)['model']
    except TypeError:
        sd = torch.load(os.path.join(d, 'latest.pth'), map_location='cpu')['model']
    net.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in sd.items()})
    return cfg, res, net.to(dev).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_a')
    ap.add_argument('run_b')
    ap.add_argument('--names', nargs=2, default=['UniMatch', 'PLGJCL'])
    ap.add_argument('--modes', nargs='+', default=['full', 'dark', 'no_ir'])
    ap.add_argument('--list', default=None, help='image list (default: the test list of run_b)')
    ap.add_argument('--exp', default='exp')
    ap.add_argument('--out', default='demo')
    ap.add_argument('--width', type=int, default=480, help='width of one tile in pixels')
    ap.add_argument('--fps', type=float, default=4)
    ap.add_argument('--max-frames', type=int, default=0)
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    cfg, res_b, net_b = load_run(os.path.join(a.exp, a.run_b), dev)
    _, _, net_a = load_run(os.path.join(a.exp, a.run_a), dev)
    dlv3.AMP['on'] = bool(cfg.get('amp', False)) and amp_ok(dev)
    cls = list(cfg['eval_classes']) if cfg.get('eval_classes') else list(range(cfg['nclass']))
    lst = a.list or res_b['test_list']
    ds = MSSemiDataset(cfg, 'val', id_path=lst)
    n = len(ds) if a.max_frames <= 0 else min(len(ds), a.max_frames)
    os.makedirs(a.out, exist_ok=True)
    leg = legend(3 * a.width, cls)
    for mode in a.modes:
        stem = os.path.join(a.out, '%s_vs_%s_%s' % (a.names[0], a.names[1], mode))
        fdir = stem + '_frames'
        os.makedirs(fdir, exist_ok=True)
        rows, writer, size = [], None, None
        for i in range(n):
            x, mask, line = ds[i]
            img, _, aux, _ = ds._load(line)
            gt = mask.numpy()
            with torch.no_grad():
                pa = predict(net_a, x[None].to(dev), mode).argmax(1)[0].cpu().numpy()
                pb = predict(net_b, x[None].to(dev), mode).argmax(1)[0].cpu().numpy()
            vis = np.array(img)
            if mode == 'dark':
                vis = (vis * 0.25).astype(np.uint8)
            if mode == 'no_vis':
                vis = np.zeros_like(vis)
            ir = np.zeros_like(np.array(aux)) if mode == 'no_ir' else np.array(aux)
            diff = np.full(gt.shape + (3,), 40, np.uint8)
            ok = gt != 255
            diff[ok & (pb == gt) & (pa != gt)] = (0, 200, 0)
            diff[ok & (pa == gt) & (pb != gt)] = (220, 0, 0)
            ma, mb = frame_miou(pa, gt, cls), frame_miou(pb, gt, cls)
            top = np.hstack([tile(vis, 'visible' + (' (dark)' if mode == 'dark' else ''), a.width),
                             tile(ir, 'infrared' + (' (off)' if mode == 'no_ir' else ''), a.width),
                             tile(colour(gt), 'ground truth', a.width)])
            bot = np.hstack([tile(colour(pa), '%s  %.1f' % (a.names[0], ma), a.width),
                             tile(colour(pb), '%s  %.1f' % (a.names[1], mb), a.width),
                             tile(diff, 'green: %s only   red: %s only' % (a.names[1], a.names[0]), a.width)])
            head = np.full((30, 3 * a.width, 3), 255, np.uint8)
            cv2.putText(head, 'FMB test, %s   %s' % (TITLE.get(mode, mode), os.path.basename(line.split()[0])),
                        (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
            panel = np.vstack([head, top, bot, leg])
            if panel.shape[0] % 2:
                panel = np.vstack([panel, np.full((1, panel.shape[1], 3), 255, np.uint8)])
            bgr = cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)
            cv2.imwrite(os.path.join(fdir, '%05d.jpg' % i), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if writer is None:
                size = (bgr.shape[1], bgr.shape[0])
                writer = cv2.VideoWriter(stem + '_raw.mp4', cv2.VideoWriter_fourcc(*'mp4v'), a.fps, size)
            writer.write(bgr)
            rows.append((os.path.basename(line.split()[0]), round(ma, 2), round(mb, 2), round(mb - ma, 2)))
        writer.release()
        if shutil.which('ffmpeg'):
            r = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(a.fps), '-i',
                                os.path.join(fdir, '%05d.jpg'), '-c:v', 'libx264', '-preset', 'veryfast', '-crf',
                                '20', '-pix_fmt', 'yuv420p', stem + '.mp4'])
            if r.returncode == 0:
                os.remove(stem + '_raw.mp4')
        if os.path.exists(stem + '_raw.mp4'):
            os.replace(stem + '_raw.mp4', stem + '.mp4')
        with open(stem + '_frames.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['frame', 'miou_' + a.names[0], 'miou_' + a.names[1], 'gain'])
            w.writerows(rows)
        g = [r[3] for r in rows if r[3] == r[3]]
        print('%s: %d frames, video %s.mp4, %s better on %d / %d frames'
              % (mode, len(rows), stem, a.names[1], sum(v > 0 for v in g), len(g)))


if __name__ == '__main__':
    main()
