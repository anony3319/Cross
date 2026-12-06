"""RA-L multimedia video, version 2 (1920x1080, anonymous review version).

Built only from released material: the test-set comparison clips of the project page (media/), the per-frame test
comparisons in logs/per_frame_comparisons, the method figure and the numbers of results_reported/numbers.json.
The night-time opening reuses the visible/infrared panels of the first video (video v1, frames 13-103).

usage: python make_video_v2.py <media dir> <per_frame dir> <method.png> <numbers.json> <video_v1.mp4> <out.mp4> [crf]
"""
import csv
import json
import math
import subprocess
import sys

import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

MEDIA, PF, METHOD, NUMS, V1, OUT = sys.argv[1:7]
CRF = sys.argv[7] if len(sys.argv) > 7 else '23'
W, H, FPS = 1920, 1080, 25
BG = (9, 12, 18); PANEL = (17, 22, 31); LINE = (38, 46, 58)
FG = (236, 240, 246); MUTED = (150, 160, 176); BASE = (76, 195, 255); OURS = (255, 138, 31); GOOD = (80, 214, 128)
FD = '/usr/share/fonts/opentype/inter/'
_fc = {}


def font(w, s):
    k = (w, s)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(FD + 'Inter-%s.otf' % w, s)
    return _fc[k]


ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H),
                       '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', CRF, '-tune', 'animation',
                       '-pix_fmt', 'yuv420p', '-movflags', '+faststart', OUT], stdin=subprocess.PIPE)
NF = [0]


def emit(im):
    ff.stdin.write(im.convert('RGB').tobytes()); NF[0] += 1


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def fade(im, a):
    if a >= 0.999:
        return im
    return Image.blend(Image.new('RGB', im.size, (0, 0, 0)), im, max(0.0, a))


def env(t, dur, fin=0.5, fout=0.5):
    return min(ease(t / fin) if fin > 0 else 1, ease((dur - t) / fout) if fout > 0 else 1)


def canvas():
    return Image.new('RGB', (W, H), BG)


def mix(c, a, bg=BG):
    return tuple(int(bg[i] + (c[i] - bg[i]) * a) for i in range(3))


def text(d, xy, s, fnt, col, a=1.0, anchor='la', bg=BG):
    if a <= 0.01:
        return
    d.text(xy, s, font=fnt, fill=mix(col, a, bg), anchor=anchor)


def rrect(d, box, r, fill=None, outline=None, width=1):
    d.rounded_rectangle(box, r, fill=fill, outline=outline, width=width)


def tag(im, xy, s, col, anchor='l'):
    d = ImageDraw.Draw(im, 'RGBA')
    f = font('SemiBold', 26)
    tw = d.textlength(s, font=f)
    x, y = xy
    if anchor == 'r':
        x -= tw + 24
    d.rounded_rectangle((x, y, x + tw + 24, y + 42), 8, fill=(0, 0, 0, 170))
    d.text((x + 12, y + 7), s, font=f, fill=col)


def read_frames(path):
    return [Image.fromarray(f).convert('RGB') for f in iio.imiter(path)]


N = json.load(open(NUMS))

# ------------------------------------------------------------------ 1. night opening (real test frames)
v1 = {}
for i, f in enumerate(iio.imiter(V1)):
    if i in range(13, 104, 6):
        v1[i] = Image.fromarray(f).convert('RGB')
    if i >= 103:
        break
pairs = [(v1[i].crop((30, 150, 630, 600)), v1[i].crop((650, 150, 1250, 600))) for i in sorted(v1)]
PW, PH = 860, 645
pairs = [(a.resize((PW, PH), Image.LANCZOS), b.resize((PW, PH), Image.LANCZOS)) for a, b in pairs]
del v1
dur = 6.4
for k in range(int(dur * FPS)):
    t = k / FPS
    im = canvas(); d = ImageDraw.Draw(im)
    a, b = pairs[min(len(pairs) - 1, int(t / dur * len(pairs)))]
    x0 = (W - 2 * PW - 40) // 2; y0 = 205
    im.paste(a, (x0, y0)); im.paste(b, (x0 + PW + 40, y0))
    d.rectangle((x0 - 1, y0 - 1, x0 + PW, y0 + PH), outline=BASE, width=2)
    d.rectangle((x0 + PW + 39, y0 - 1, x0 + 2 * PW + 40, y0 + PH), outline=OURS, width=2)
    text(d, (x0, y0 - 16), 'VISIBLE CAMERA', font('SemiBold', 24), BASE, anchor='ls')
    text(d, (x0 + PW + 40, y0 - 16), 'INFRARED CAMERA', font('SemiBold', 24), OURS, anchor='ls')
    text(d, (W // 2, 110), 'At night, the visible camera sees very little.', font('SemiBold', 50), FG, ease((t - 0.3) / 0.6), 'mm')
    text(d, (W // 2, 935), 'The infrared camera still sees people, cars and buildings.', font('Medium', 36), OURS,
         ease((t - 2.6) / 0.6), 'mm')
    text(d, (W // 2, 990), 'What if each camera could teach the other?', font('Regular', 32), FG, ease((t - 4.0) / 0.6), 'mm')
    text(d, (40, H - 30), 'Real FMB test frames (held out), night-time stretches', font('Regular', 20), MUTED, 1, 'ls')
    emit(fade(im, env(t, dur, 0.5, 0.6)))

# ------------------------------------------------------------------ 2. title
dur = 5.0
for k in range(int(dur * FPS)):
    t = k / FPS
    im = canvas(); d = ImageDraw.Draw(im, 'RGBA')
    # two cameras exchanging supervision
    cx, cy, gap = W // 2, 300, 210
    p = ease((t - 0.2) / 1.2)
    for sgn, col, lab in ((-1, BASE, 'visible'), (1, OURS, 'infrared')):
        x = cx + sgn * gap
        d.ellipse((x - 46, cy - 46, x + 46, cy + 46), outline=col, width=5)
        d.ellipse((x - 18, cy - 18, x + 18, cy + 18), fill=col)
        text(d, (x, cy + 80), lab, font('Medium', 26), col, p, 'mm')
    for sgn, col in ((-1, BASE), (1, OURS)):
        y = cy - 16 * sgn
        xa, xb = cx - gap + 70, cx + gap - 70
        if sgn < 0:
            xe = xa + (xb - xa) * p; d.line((xa, y, xe, y), fill=col, width=4)
            if p > 0.95:
                d.polygon([(xe, y), (xe - 16, y - 9), (xe - 16, y + 9)], fill=col)
        else:
            xe = xb - (xb - xa) * p; d.line((xb, y, xe, y), fill=col, width=4)
            if p > 0.95:
                d.polygon([(xe, y), (xe + 16, y - 9), (xe + 16, y + 9)], fill=col)
    a = ease((t - 0.6) / 0.8)
    text(d, (W // 2, 520), 'Your Second Camera Is a Free Teacher', font('Bold', 84), FG, a, 'mm')
    text(d, (W // 2, 610), 'Label-Efficient Cross-Sensor Robot Perception', font('Medium', 44), MUTED, a, 'mm')
    text(d, (W // 2, 700), 'CroSS  ·  Cross-Sensor Supervision', font('SemiBold', 40), OURS, ease((t - 1.3) / 0.8), 'mm')
    text(d, (W // 2, 960), 'Anonymous submission to IEEE Robotics and Automation Letters', font('Regular', 26), MUTED,
         ease((t - 1.6) / 0.8), 'mm')
    emit(fade(im, env(t, dur, 0.4, 0.5)))

# ------------------------------------------------------------------ 3. the problem
dur = 8.0
items = [('1', 'Pixel labels cost more than 1.5 hours per urban image.', FG, 0.4),
         ('2', 'Semi-supervised methods stack both cameras into one input', FG, 2.0),
         ('', 'and learn from unlabelled pairs only through pseudo-labels.', FG, 2.0),
         ('3', 'Yet both cameras see the same scene at the same moment.', FG, 3.8),
         ('', 'That is a free training signal.', OURS, 4.8)]
for k in range(int(dur * FPS)):
    t = k / FPS
    im = canvas(); d = ImageDraw.Draw(im)
    text(d, (260, 230), 'Labels are the bottleneck', font('Bold', 64), FG, ease((t - 0.1) / 0.5))
    y = 400
    for num, s, col, tin in items:
        a = ease((t - tin) / 0.6)
        if num:
            y += 28
            d.ellipse((260, y - 4, 312, y + 48), outline=mix(OURS, a), width=3)
            text(d, (286, y + 22), num, font('SemiBold', 28), OURS, a, 'mm')
        text(d, (350, y + 4), s, font('SemiBold' if col == OURS else 'Regular', 42), col, a)
        y += 64
    text(d, (260, 1010), 'Annotation time: Cordts et al., CVPR 2016 (Cityscapes)', font('Regular', 20), MUTED, ease((t - 0.8) / 0.6))
    emit(fade(im, env(t, dur, 0.4, 0.5)))

# ------------------------------------------------------------------ 4. method (figure of the paper, guided zoom)
fig = Image.open(METHOD).convert('RGB')
FWd, FHd = fig.size
VW, VH = 1760, 760
VX, VY = (W - VW) // 2, 120
KEY = {'full': (0.0, 0.0, 1.0, 1.0), 'xs': (0.24, 0.02, 0.70, 0.475), 'cls': (0.225, 0.49, 0.70, 0.99),
       'dep': (0.66, 0.0, 1.0, 1.0)}


def rect_for(key):
    x0, y0, x1, y1 = KEY[key]
    x0, x1, y0, y1 = x0 * FWd, x1 * FWd, y0 * FHd, y1 * FHd
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * 1.04, (y1 - y0) * 1.06
    if w / h > VW / VH:
        h = w * VH / VW
    else:
        w = h * VW / VH
    return np.array([cx, cy, w, h])


PH_ = [('full', 3.4, 'How CroSS works', 'To our knowledge, the first semi-supervised objective in which each camera learns to predict the other\'s features.'),
       ('xs', 4.6, '1  Cross-sensor prediction',
        "At every aligned location, one camera's features predict the teacher's features of the other camera. No labels."),
       ('cls', 4.6, '2  Class-level contrast guided by pseudo-labels',
        'Regions or objects are pulled towards Gaussian summaries of teacher-verified class keys, with mined hard negatives.'),
       ('dep', 4.2, 'Removed after training',
        "The robot runs the framework's own network: +0 ms and +0 parameters at inference.")]
TR = 1.0
total = sum(p[1] for p in PH_) + TR * (len(PH_) - 1)
for k in range(int(total * FPS)):
    t = k / FPS
    acc, i, u = 0.0, 0, 0.0
    for i, p in enumerate(PH_):
        if t < acc + p[1]:
            u = 0.0; break
        acc += p[1]
        if i < len(PH_) - 1 and t < acc + TR:
            u = ease((t - acc) / TR); break
        acc += TR
    r0 = rect_for(PH_[i][0]); r1 = rect_for(PH_[min(i + 1, len(PH_) - 1)][0])
    cx, cy, w, h = r0 + (r1 - r0) * u
    box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
    view = Image.new('RGB', (VW, VH), (255, 255, 255))
    sx = VW / w
    src = (max(0, box[0]), max(0, box[1]), min(FWd, box[2]), min(FHd, box[3]))
    crop = fig.crop(tuple(int(v) for v in src))
    cw_, ch_ = int((src[2] - src[0]) * sx), int((src[3] - src[1]) * sx)
    view.paste(crop.resize((max(1, cw_), max(1, ch_)), Image.LANCZOS), (int((src[0] - box[0]) * sx), int((src[1] - box[1]) * sx)))
    im = canvas()
    mask = Image.new('L', (VW, VH), 0); ImageDraw.Draw(mask).rounded_rectangle((0, 0, VW - 1, VH - 1), 22, fill=255)
    im.paste(view, (VX, VY), mask)
    d = ImageDraw.Draw(im)
    j = i if u < 0.5 else min(i + 1, len(PH_) - 1)
    a = abs(1 - 2 * u) if u > 0 else 1.0
    title, sub = PH_[j][2], PH_[j][3]
    col = OURS if title[0].isdigit() else FG
    text(d, (W // 2, 950), title, font('Bold', 46), col, a, 'mm')
    text(d, (W // 2, 1012), sub, font('Regular', 31), MUTED, a, 'mm')
    emit(fade(im, env(t, total, 0.5, 0.5)))

# ------------------------------------------------------------------ 5. results on held-out test frames (wipe)
M = json.load(open(MEDIA + '/manifest.json'))
DEMO = {  # id: (header, frameworks, summary line, per-frame csv, first clip row, metric keys, source fps)
    'segv2': ('Semantic segmentation  ·  FMB  ·  10% labels', ('UniMatch V2', 'UniMatch V2 + CroSS'),
              'Test mIoU %.2f → %.2f  (mean of two splits)' % tuple(np.mean(N['seg_main']['vtwo'][k]) for k in ('base', 'ours')),
              'seg_v2_s1', 61, ('miou_a', 'miou_b'), 'frame mIoU'),
    'segv1': ('Semantic segmentation  ·  FMB  ·  10% labels', ('UniMatch', 'UniMatch + CroSS'),
              'Test mIoU %.2f → %.2f  (mean of two splits)' % tuple(np.mean(N['seg_main']['vten'][k]) for k in ('base', 'ours')),
              'seg_v1_s0', 220, ('miou_a', 'miou_b'), 'frame mIoU'),
    'det': ('Object detection  ·  M3FD  ·  10% labels', ('Unbiased Teacher', 'Unbiased Teacher + CroSS'),
            'Test AP50 %.2f → %.2f  (mean of two splits)' % (N['det']['UT']['mean']['AP50'], N['det']['PLGJCL']['mean']['AP50']),
            'det_s0', 600, ('f1_a', 'f1_b'), 'image F1')}
PX, PY, PWd, PHd = 190, 150, 1000, 750
RX, RW, RH = PX + PWd + 40, 488, 360
for dm in M['demos']:
    head, (na, nb), summ, src, r0, (ka, kb), metric = DEMO[dm['id']]
    c = dm['conds'][0]
    fa, fb, fg, fi = (read_frames(MEDIA + '/' + c['files'][k].split('/')[-1]) for k in ('a', 'b', 'gt', 'ir'))
    rows = list(csv.DictReader(open('%s/%s/full/frames.csv' % (PF, src))))[r0:r0 + len(fa)]
    sfps = 6 if dm['id'].startswith('seg') else 4
    fa = [x.resize((PWd, PHd), Image.LANCZOS) for x in fa]; fb = [x.resize((PWd, PHd), Image.LANCZOS) for x in fb]
    fg = [x.resize((RW, RH), Image.LANCZOS) for x in fg]; fi = [x.resize((RW, RH), Image.LANCZOS) for x in fi]
    g = c['gain']; gm = max(1e-6, max(abs(v) for v in g))
    dur = len(fa) / sfps + 1.2
    for k in range(int(dur * FPS)):
        t = k / FPS
        idx = min(len(fa) - 1, max(0, int((t - 0.6) * sfps)))
        x = 0.5 + 0.40 * math.sin(2 * math.pi * max(0.0, t - 0.6) / 6.5)
        xp = int(PWd * x)
        im = canvas()
        pan = fa[idx].copy(); pan.paste(fb[idx].crop((xp, 0, PWd, PHd)), (xp, 0))
        im.paste(pan, (PX, PY))
        d = ImageDraw.Draw(im, 'RGBA')
        d.line((PX + xp, PY, PX + xp, PY + PHd), fill=(255, 255, 255), width=3)
        d.ellipse((PX + xp - 22, PY + PHd // 2 - 22, PX + xp + 22, PY + PHd // 2 + 22), fill=(255, 255, 255))
        d.polygon([(PX + xp - 14, PY + PHd // 2), (PX + xp - 5, PY + PHd // 2 - 8), (PX + xp - 5, PY + PHd // 2 + 8)], fill=(20, 20, 20))
        d.polygon([(PX + xp + 14, PY + PHd // 2), (PX + xp + 5, PY + PHd // 2 - 8), (PX + xp + 5, PY + PHd // 2 + 8)], fill=(20, 20, 20))
        tag(im, (PX + 14, PY + 14), na, BASE); tag(im, (PX + PWd - 14, PY + 14), nb, OURS, 'r')
        im.paste(fi[idx], (RX, PY)); im.paste(fg[idx], (RX, PY + RH + 30))
        tag(im, (RX + 10, PY + 10), 'infrared input', FG); tag(im, (RX + 10, PY + RH + 40), 'ground truth', FG)
        d.rectangle((RX - 1, PY - 1, RX + RW, PY + RH), outline=LINE, width=1)
        d.rectangle((RX - 1, PY + RH + 29, RX + RW, PY + 2 * RH + 30), outline=LINE, width=1)
        # header
        text(d, (PX, 62), head, font('Bold', 40), FG)
        text(d, (PX, 112), summ, font('Regular', 26), MUTED)
        text(d, (RX + RW, 62), 'CroSS better on %d of %d test frames' % (c['wins'], c['n']), font('SemiBold', 28), OURS, 1, 'ra')
        text(d, (RX + RW, 112), 'whole test split', font('Regular', 24), MUTED, 1, 'ra')
        # per-frame gain strip
        sy, sh = PY + PHd + 20, 60
        d.rectangle((PX, sy, PX + PWd, sy + sh), fill=PANEL)
        bw = PWd / len(g); mid = sy + sh / 2
        for i_, v in enumerate(g):
            hgt = abs(v) / gm * (sh / 2 - 6)
            col = OURS if v > 0 else BASE
            if i_ > idx:
                col = mix(col, 0.35, PANEL)
            d.rectangle((PX + i_ * bw + 1, mid - hgt if v > 0 else mid, PX + (i_ + 1) * bw - 1, mid if v > 0 else mid + hgt), fill=col)
        d.line((PX, mid, PX + PWd, mid), fill=(255, 255, 255, 50))
        phx = PX + (idx + 0.5) * bw
        d.line((phx, sy - 4, phx, sy + sh + 4), fill=(255, 255, 255), width=2)
        text(d, (PX, sy + sh + 30), 'per-frame difference, CroSS minus baseline (orange: CroSS better)', font('Regular', 21), MUTED, 1, 'ls', BG)
        r = rows[idx]
        va, vb = float(r[ka]), float(r[kb])
        text(d, (RX, sy + 6), metric + ', this frame', font('Regular', 22), MUTED)
        d.text((RX, sy + 34), '%.1f' % va, font=font('SemiBold', 38), fill=BASE)
        wa = d.textlength('%.1f' % va, font=font('SemiBold', 38))
        d.text((RX + wa + 12, sy + 34), '→', font=font('SemiBold', 38), fill=MUTED)
        d.text((RX + wa + 64, sy + 34), '%.1f' % vb, font=font('SemiBold', 38), fill=OURS)
        if 'tp_a' in r:
            text(d, (RX + RW, sy + 46), 'false: %s → %s' % (r['fp_a'], r['fp_b']), font('Regular', 24), MUTED, 1, 'ra')
        text(d, (W // 2, H - 22), 'Highlighted clip: held-out test frames %d–%d; statistics above: whole test split. Shown at %d frames/s.'
             % (r0 + 1, r0 + len(fa), sfps), font('Regular', 19), MUTED, 1, 'ms')
        emit(fade(im, env(t, dur, 0.5, 0.5)))
    del fa, fb, fg, fi

# ------------------------------------------------------------------ 6. numbers
seg = N['seg_main']
ROWS = [('FMB  ·  UniMatch, 5% labels', 'mIoU', np.mean(seg['vfive']['base']), np.mean(seg['vfive']['ours'])),
        ('FMB  ·  UniMatch, 10% labels', 'mIoU', np.mean(seg['vten']['base']), np.mean(seg['vten']['ours'])),
        ('FMB  ·  UniMatch V2, 10% labels', 'mIoU', np.mean(seg['vtwo']['base']), np.mean(seg['vtwo']['ours'])),
        ('M3FD  ·  Unbiased Teacher, 10% labels', 'AP50', N['det']['UT']['mean']['AP50'], N['det']['PLGJCL']['mean']['AP50'])]
fp_a, fp_b = 3075 + 3308, 2711 + 3227
CHIPS = [('4 / 4', 'wins over Unbiased Teacher', 'run-level comparisons, AP and AP50'),
         ('−%d%%' % round(100 * (fp_a - fp_b) / fp_a), 'confident false positives', '%d → %d at score ≥ 0.5' % (fp_a, fp_b)),
         ('+0 ms', 'and +0 parameters', 'at inference')]
dur = 11.0
LO, HI = 30.0, 68.0
BX0, BX1 = 860, 1380
for k in range(int(dur * FPS)):
    t = k / FPS
    im = canvas(); d = ImageDraw.Draw(im)
    text(d, (170, 120), 'CroSS improves every setting', font('Bold', 58), FG, ease(t / 0.5))
    text(d, (170, 204), 'Held-out test sets, mean of two labelled splits. Same framework, data and schedule; only the objective differs.',
         font('Regular', 25), MUTED, ease((t - 0.2) / 0.5))
    for i, (lab, met, a, b) in enumerate(ROWS):
        y = 280 + i * 108
        tin = 0.5 + i * 0.35
        p = ease((t - tin) / 1.0)
        text(d, (170, y + 18), lab, font('Medium', 31), FG, ease((t - tin) / 0.4))
        for j_, (v, col) in enumerate(((a, BASE), (b, OURS))):
            yy = y + j_ * 30
            wv = (v - LO) / (HI - LO) * (BX1 - BX0) * p
            d.rounded_rectangle((BX0, yy, BX0 + max(4, wv), yy + 24), 5, fill=mix(col, min(1, p * 1.5)))
            text(d, (BX0 + wv + 14, yy + 12), '%.2f' % (LO + (v - LO) * p), font('SemiBold', 24), col, min(1, p * 1.5), 'lm')
        text(d, (1750, y + 26), '+%.2f %s' % (b - a, met), font('Bold', 34), GOOD, ease((t - tin - 0.9) / 0.4), 'rm')
    text(d, (BX0 - 10, 712), 'bars start at %d' % LO, font('Regular', 19), MUTED, ease((t - 0.4) / 0.4), 'ls')
    d.line((BX0, 276, BX0, 690), fill=mix(LINE, ease((t - 0.4) / 0.4)), width=2)
    text(d, (BX0, 268), 'baseline', font('Regular', 22), BASE, ease((t - 0.4) / 0.4), 'ls')
    text(d, (BX0 + 120, 268), '+ CroSS', font('Regular', 22), OURS, ease((t - 0.4) / 0.4), 'ls')
    cw = (1750 - 170 - 2 * 40) / 3
    for i, (big, l1, l2) in enumerate(CHIPS):
        a = ease((t - 3.6 - 0.5 * i) / 0.6)
        x = 170 + i * (cw + 40); y = 760
        d.rounded_rectangle((x, y, x + cw, y + 190), 16, fill=mix(PANEL, a), outline=mix(LINE, a), width=2)
        text(d, (x + 32, y + 30), big, font('Bold', 64), OURS, a, bg=PANEL)
        text(d, (x + 32, y + 116), l1, font('Medium', 28), FG, a, bg=PANEL)
        text(d, (x + 32, y + 152), l2, font('Regular', 23), MUTED, a, bg=PANEL)
    text(d, (170, 1020), 'False positives: score ≥ 0.5, 800 M3FD test images, CroSS vs. Unbiased Teacher run A on both splits. '
         'MixPL on the same splits: 34.05 AP50.', font('Regular', 20), MUTED, ease((t - 4.5) / 0.6))
    emit(fade(im, env(t, dur, 0.4, 0.6)))

# ------------------------------------------------------------------ 7. takeaway and end card
dur = 4.6
for k in range(int(dur * FPS)):
    t = k / FPS
    im = canvas(); d = ImageDraw.Draw(im)
    text(d, (W // 2, 470), 'The second camera is already on the robot.', font('SemiBold', 58), FG, ease((t - 0.2) / 0.6), 'mm')
    text(d, (W // 2, 560), 'Every unlabelled recording becomes a training signal.', font('SemiBold', 58), OURS, ease((t - 1.3) / 0.6), 'mm')
    emit(fade(im, env(t, dur, 0.4, 0.6)))
dur = 6.0
for k in range(int(dur * FPS)):
    t = k / FPS
    im = canvas(); d = ImageDraw.Draw(im)
    a = ease(t / 0.6)
    text(d, (W // 2, 330), 'CroSS', font('Bold', 96), OURS, a, 'mm')
    text(d, (W // 2, 420), 'Your Second Camera Is a Free Teacher: Label-Efficient Cross-Sensor Robot Perception', font('Medium', 32), FG, a, 'mm')
    text(d, (W // 2, 480), 'Authors and affiliations withheld for double-anonymous review', font('Regular', 28), MUTED, a, 'mm')
    for i, s in enumerate(['Data: FMB (Liu et al., ICCV 2023) and M3FD (Liu et al., CVPR 2022)',
                           'Frameworks: UniMatch, UniMatch V2, Unbiased Teacher (Detectron2), MixPL',
                           'All results are offline predictions of the reported final models on held-out test frames.',
                           'Code, configurations and training logs are included in the multimedia attachment.']):
        text(d, (W // 2, 640 + i * 46), s, font('Regular', 26), MUTED if i < 3 else FG, ease((t - 0.6 - 0.15 * i) / 0.6), 'mm')
    emit(fade(im, env(t, dur, 0.4, 0.8)))

ff.stdin.close(); ff.wait()
print('wrote %s: %d frames, %.1f s' % (OUT, NF[0], NF[0] / FPS))
