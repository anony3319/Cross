"""Cuts the synchronised test-set videos from run_slider.sh into short clips for the project page + manifest.json.
For each demo and condition: the window of WIN consecutive test frames with the largest mean gain (stated on the page),
plus whole-test statistics (frames where ours is better / worse).  usage: python make_media.py <slider dir> <page dir>"""
import csv, json, os, subprocess, sys
import numpy as np

SRC, PAGE = sys.argv[1], sys.argv[2]
OUT = os.path.join(PAGE, 'media'); os.makedirs(OUT, exist_ok=True)
DEMOS = [  # id, folder, label, baseline name, ours name, metric, gain column, a column, b column, window (frames)
    ('segv2', 'seg_v2_s1', 'Seg. UniMatch V2', 'UniMatch V2', 'UniMatch V2 + CroSS', 'frame mIoU', 'gain', 'miou_a', 'miou_b', 60),
    ('segv1', 'seg_v1_s0', 'Seg. UniMatch', 'UniMatch', 'UniMatch + CroSS', 'frame mIoU', 'gain', 'miou_a', 'miou_b', 60),
    ('det', 'det_s0', 'Detection', 'Unbiased Teacher', 'Unbiased Teacher + CroSS', 'image F1 at IoU 0.5', 'gain', 'f1_a', 'f1_b', 48),
]
CONDS = [('full', 'Both sensors')]
man = {'demos': []}
for did, folder, label, an, bn, metric, gk, ak, bk, win in DEMOS:
    d = os.path.join(SRC, folder)
    if not os.path.isdir(d):
        print('missing', d); continue
    info = json.load(open(os.path.join(d, 'info.json')))
    fps = float(info.get('fps', 4))
    demo = {'id': did, 'label': label, 'a': an, 'b': bn, 'metric': metric, 'conds': []}
    for cid, clab in CONDS:
        md = os.path.join(d, cid)
        if not os.path.exists(os.path.join(md, 'b.mp4')):
            print('missing videos', md); continue
        rows = list(csv.DictReader(open(os.path.join(md, 'frames.csv'))))
        g = np.array([float(r[gk]) if r[gk] not in ('', 'nan') else 0.0 for r in rows])
        a = np.array([float(r[ak]) if r[ak] not in ('', 'nan') else np.nan for r in rows])
        b = np.array([float(r[bk]) if r[bk] not in ('', 'nan') else np.nan for r in rows])
        n = len(g); w = min(win, n)
        cs = np.concatenate([[0], np.cumsum(g)])
        s = int(np.argmax(cs[w:] - cs[:-w])) if n > w else 0
        files = {}
        for k in ('a', 'b', 'gt', 'ir'):
            dst = '%s_%s_%s.mp4' % (did, cid, k)
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-ss', '%.4f' % (s / fps), '-i', os.path.join(md, k + '.mp4'),
                            '-frames:v', str(w), '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '24', '-pix_fmt', 'yuv420p',
                            '-movflags', '+faststart', os.path.join(OUT, dst)], check=True)
            files[k] = 'media/' + dst
        demo['conds'].append({'id': cid, 'label': clab, 'files': files, 'gain': [round(float(v), 2) for v in g[s:s + w]],
                              'mean_a': float(np.nanmean(a)), 'mean_b': float(np.nanmean(b)),
                              'wins': int((g > 0).sum()), 'losses': int((g < 0).sum()), 'n': n,
                              'note': 'Clip: test frames %d–%d of %d (the stretch with the largest gain); statistics: whole test set.' % (s + 1, s + w, n)})
        print('%s %s: window %d-%d of %d, mean gain clip %+.2f, whole %+.2f, wins %d losses %d' % (did, cid, s + 1, s + w, n, g[s:s + w].mean(), g.mean(), (g > 0).sum(), (g < 0).sum()))
    from PIL import Image  # aspect ratio from a still
    cd0 = demo['conds'][0]['id'] if demo['conds'] else 'full'
    st = os.path.join(d, cd0, 'stills', 'top')
    if not os.path.isdir(st):
        continue
    im = sorted(os.listdir(st))[0]
    W, H = Image.open(os.path.join(st, im)).size
    demo['ar'] = '%d/%d' % (W, H)
    if demo['conds']:
        man['demos'].append(demo)
json.dump(man, open(os.path.join(OUT, 'manifest.json'), 'w'))
print('manifest:', len(man['demos']), 'demos;', sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT)) // 1024, 'KB')
