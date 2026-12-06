"""Builds the RA-L multimedia video (anonymous review version) from the real test-set comparison videos.
usage: python make_video.py <realslider dir> <method.png> <out.mp4>"""
import csv, subprocess, sys, json
import numpy as np, imageio.v3 as iio
from PIL import Image, ImageDraw, ImageFont, ImageFilter

R, METHOD, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
W, H, FPS = 1280, 720, 25
BG = (11, 15, 23); FG = (236, 240, 246); MUTED = (150, 160, 176); BLUE = (88, 178, 255); ORANGE = (255, 146, 43); GREEN = (70, 210, 120)
F = '/usr/share/fonts/opentype/inter/Inter-%s.otf'
def font(w, s): return ImageFont.truetype(F % w, s)

ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (W, H), '-r', str(FPS),
                       '-i', '-', '-c:v', 'libx264', '-preset', 'slow', '-crf', '20', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', OUT],
                      stdin=subprocess.PIPE)
nframes = 0
def emit(im, n=1):
    global nframes
    b = im.convert('RGB').tobytes()
    for _ in range(n):
        ff.stdin.write(b); nframes += 1

def ease(t): t = min(max(t, 0), 1); return t * t * (3 - 2 * t)
def alpha_text(base, xy, text, fnt, color, a, anchor='la'):
    if a <= 0: return
    lay = Image.new('RGBA', base.size, (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    d.text(xy, text, font=fnt, fill=color + (int(255 * a),), anchor=anchor)
    base.alpha_composite(lay)
def canvas(): return Image.new('RGBA', (W, H), BG + (255,))
def fade_all(im, a):  # fade from black
    if a >= 1: return im
    return Image.blend(Image.new('RGBA', im.size, (0, 0, 0, 255)), im, a)

def frames(path, idx):
    out = {}; want = set(idx)
    for i, f in enumerate(iio.imiter(path)):
        if i in want: out[i] = Image.fromarray(f)
        if i > max(idx): break
    return [out[i] for i in idx]
def rows(path): return list(csv.DictReader(open(path)))

def text_card(lines, dur, hold_fade=0.5):
    """lines: list of (text, font, color, y, t_in)"""
    n = int(dur * FPS)
    for k in range(n):
        t = k / FPS; im = canvas()
        for txt, fnt, col, y, tin in lines:
            alpha_text(im, (W // 2, y), txt, fnt, col, ease((t - tin) / 0.6), anchor='mm')
        a = min(ease(t / 0.4), ease((dur - t) / hold_fade))
        emit(fade_all(im, a))

def label(d, xy, txt, col, fnt, anchor='mm'):
    d.text(xy, txt, font=fnt, fill=col, anchor=anchor)

# ---------------------------------------------------------------- 1. hook: real night test frames, visible vs infrared
seg = R + '/slider2/slider2/seg_v2_s1/full/'
sr = rows(seg + 'frames.csv')
night = list(range(0, 9)) + list(range(58, 66))   # the two night stretches of this test split (darkest visible frames)
vis = frames(seg + 'vis.mp4', night); ir = frames(seg + 'ir.mp4', night)
src_fps = 4; per = round(FPS / src_fps)
fb = font('Bold', 34); fm = font('Medium', 22); fs = font('Regular', 16)
for j in range(len(night)):
    for k in range(per):
        t = (j * per + k) / FPS
        im = canvas(); d = ImageDraw.Draw(im)
        pw, ph = 600, 450; y0 = 150
        im.paste(vis[j].resize((pw, ph)), (W // 2 - pw - 10, y0)); im.paste(ir[j].resize((pw, ph)), (W // 2 + 10, y0))
        label(d, (W // 2 - pw // 2 - 10, y0 - 22), 'VISIBLE CAMERA', MUTED, fm); label(d, (W // 2 + pw // 2 + 10, y0 - 22), 'INFRARED CAMERA', MUTED, fm)
        alpha_text(im, (W // 2, 62), 'At night, the visible camera sees very little.', fb, FG, ease(t / 0.6), 'mm')
        alpha_text(im, (W // 2, 640), 'The infrared camera still sees people, cars and buildings. What if each camera could teach the other?', fm, ORANGE, ease((t - 1.4) / 0.6), 'mm')
        d.text((20, H - 26), 'Real FMB test frames (two night stretches), shown at %d frames/s' % src_fps, font=fs, fill=MUTED)
        emit(fade_all(im, ease(t / 0.4)))
for k in range(int(1.2 * FPS)):  # hold last frame, fade out
    emit(fade_all(im, ease(1 - k / (1.2 * FPS))))

# ---------------------------------------------------------------- 2. title
text_card([('Your Second Camera Is a Free Teacher', font('Bold', 52), FG, 300, 0.0),
           ('Label-Efficient Cross-Sensor Robot Perception', font('Medium', 30), FG, 362, 0.3),
           ('CroSS: Cross-Sensor Supervision', font('SemiBold', 26), ORANGE, 430, 0.8),
           ('Anonymous submission to IEEE Robotics and Automation Letters', font('Regular', 18), MUTED, 600, 1.0)], 5.0)

# ---------------------------------------------------------------- 3. problem
text_card([('Labelling paired visible and infrared images is slow and expensive.', font('SemiBold', 32), FG, 280, 0.0),
           ('Semi-supervised learning uses unlabelled images through pseudo-labels,', font('Regular', 26), MUTED, 360, 1.2),
           ('but it stacks the two cameras into one input.', font('Regular', 26), MUTED, 398, 1.2),
           ('Both cameras see the same scene at the same moment: a free training signal.', font('SemiBold', 28), ORANGE, 480, 2.6)], 6.5)

# ---------------------------------------------------------------- 4. method (real paper figure, guided zoom)
M = Image.open(METHOD).convert('RGB'); MW, MH = M.size
views = [  # (box in figure pixels, caption, sub-caption, seconds)
    ((0, 0, MW, MH), 'How CroSS works', 'Two training-only terms added to an existing semi-supervised framework', 4.0),
    ((440, 0, 1560, 420), '1  Cross-sensor prediction', "Each camera's features predict the teacher's features of the other camera. No labels needed.", 5.0),
    ((440, 400, 1560, 844), '2  Class-level contrast guided by pseudo-labels', 'Regions are pulled to Gaussian summaries of verified class keys, with mined hard negatives.', 5.0),
    ((1530, 0, MW, MH), 'Deployed on the robot', "The framework's own network: +0 ms and +0 parameters at inference.", 4.5)]
def fit_box(b):
    x0, y0, x1, y1 = b; bw, bh = x1 - x0, y1 - y0; ar = W / 560.0  # display area 1280 x 560
    if bw / bh < ar: nw = bh * ar; cx = (x0 + x1) / 2; x0, x1 = cx - nw / 2, cx + nw / 2
    else: nh = bw / ar; cy = (y0 + y1) / 2; y0, y1 = cy - nh / 2, cy + nh / 2
    return np.array([x0, y0, x1, y1])
Mpad = Image.new('RGB', (MW + 2000, MH + 2000), (255, 255, 255)); Mpad.paste(M, (1000, 1000))
prev = fit_box(views[0][0]); total = 0
for vi, (box, cap, sub, dur) in enumerate(views):
    tgt = fit_box(box); n = int(dur * FPS)
    for k in range(n):
        t = k / FPS; z = ease(t / 1.0) if vi else 1.0
        b = prev + (tgt - prev) * z
        crop = Mpad.crop(tuple(int(v + 1000) for v in b)).resize((W, 560), Image.LANCZOS)
        im = canvas(); im.paste(crop, (0, 40))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 610, W, H), fill=BG)
        alpha_text(im, (W // 2, 640), cap, font('Bold', 28), ORANGE if vi else FG, ease((t - 0.3) / 0.5), 'mm')
        alpha_text(im, (W // 2, 683), sub, font('Regular', 21), FG, ease((t - 0.6) / 0.5), 'mm')
        a = ease(t / 0.4) if vi == 0 else 1
        if vi == len(views) - 1: a = min(a, ease((dur - t) / 0.5))
        emit(fade_all(im, a))
    prev = tgt

# ---------------------------------------------------------------- 5. results on real test frames
man = {d['id']: d for d in json.load(open(R + '/../../v2/page/media/manifest.json'))['demos']} if False else None
DEMOS = [  # folder, start index, length, fps, title, framework a, b, header, kind
    ('slider2/slider2/seg_v2_s1', 61, 60, 6, 'Semantic segmentation  ·  FMB', 'UniMatch V2', 'UniMatch V2 + CroSS',
     ['Test mIoU 64.15 → 65.03 (mean of two splits)', 'CroSS better on 164 of 280 test frames, baseline on 116'], 'seg'),
    ('slider2/slider2/seg_v1_s0', 220, 60, 6, 'Semantic segmentation  ·  FMB, 10% labels', 'UniMatch', 'UniMatch + CroSS',
     ['Test mIoU 52.51 → 53.15 (mean of two splits)', 'CroSS better on 185 of 280 test frames, baseline on 94'], 'seg'),
    ('slider1/slider1/det_s0', 600, 48, 4, 'Object detection  ·  M3FD, 10% labels', 'Unbiased Teacher', 'Unbiased Teacher + CroSS',
     ['Test AP50 38.50 → 39.36 (mean of two splits)', 'Wins all 4 paired comparisons  ·  445 fewer false positives'], 'det')]
for folder, s0, n, sfps, title, an, bn, header, kind in DEMOS:
    p = R + '/' + folder + '/full/'; rr = rows(p + 'frames.csv'); idx = list(range(s0, min(s0 + n, len(rr))))
    A = frames(p + 'a.mp4', idx); B = frames(p + 'b.mp4', idx); V = frames(p + 'vis.mp4', idx); I = frames(p + 'ir.mp4', idx)
    G = frames(p + 'gt.mp4', idx) if kind == 'seg' else None
    ar = A[0].height / A[0].width; bw = 580; bh = int(bw * ar)
    tw = 160; th = int(tw * ar); per = max(1, round(FPS / sfps)); ntot = len(idx) * per
    for j, fi in enumerate(idx):
        r = rr[fi]
        for k in range(per):
            t = (j * per + k) / FPS
            im = canvas(); d = ImageDraw.Draw(im)
            d.text((40, 24), title, font=font('Bold', 28), fill=FG)
            d.text((40, 64), header[0], font=font('Medium', 18), fill=FG)
            d.text((40, 90), header[1], font=font('Regular', 17), fill=MUTED)
            y0 = 100
            thumbs = [('visible', V[j]), ('infrared', I[j])] + ([('ground truth', G[j])] if G else [])
            for q, (nm, imq) in enumerate(thumbs):
                x = W - 40 - (len(thumbs) - q) * (tw + 10) + 10
                im.paste(imq.resize((tw, th)), (x, 18)); d.text((x + 4, 18 + th - 20), nm, font=font('Medium', 13), fill=(255, 255, 255))
            y0 = max(124, 18 + th + 10)
            xa = W // 2 - bw - 10; xb = W // 2 + 10
            im.paste(A[j].resize((bw, bh)), (xa, y0 + 30)); im.paste(B[j].resize((bw, bh)), (xb, y0 + 30))
            d.rectangle((xb - 2, y0 + 28, xb + bw + 1, y0 + 31 + bh), outline=ORANGE, width=2)
            label(d, (xa + bw // 2, y0 + 14), an, BLUE, font('SemiBold', 22)); label(d, (xb + bw // 2, y0 + 14), bn, ORANGE, font('SemiBold', 22))
            if kind == 'seg':
                va, vb, nm = float(r['miou_a']), float(r['miou_b']), 'frame mIoU'
                sa, sb = '%s %.1f' % (nm, va), '%s %.1f' % (nm, vb)
            else:
                va, vb = float(r['f1_a']), float(r['f1_b'])
                sa = 'F1 %.1f  ·  %s correct, %s false' % (va, r['tp_a'], r['fp_a']); sb = 'F1 %.1f  ·  %s correct, %s false' % (vb, r['tp_b'], r['fp_b'])
            yb = y0 + 30 + bh + 18
            label(d, (xa + bw // 2, yb), sa, GREEN if va > vb else FG, font('Medium', 19)); label(d, (xb + bw // 2, yb), sb, GREEN if vb > va else FG, font('Medium', 19))
            d.text((20, H - 26), 'Held-out test frames %d–%d of %d, shown at %d frames/s; the stretch where CroSS gains most. Statistics above: whole test set.'
                   % (idx[0] + 1, idx[-1] + 1, len(rr), sfps), font=font('Regular', 14), fill=MUTED)
            a = min(ease(t / 0.4), ease((ntot / FPS - t) / 0.4))
            emit(fade_all(im, a))

# ---------------------------------------------------------------- 6. summary
rowsum = [('FMB segmentation, UniMatch, 5% labels', '48.27', '48.74', '+0.47 mIoU'),
          ('FMB segmentation, UniMatch, 10% labels', '52.51', '53.15', '+0.64 mIoU'),
          ('FMB segmentation, UniMatch V2, 10% labels', '64.15', '65.03', '+0.87 mIoU'),
          ('M3FD detection, Unbiased Teacher, 10% labels', '38.50', '39.36', '+0.86 AP50')]
dur = 7.0
for k in range(int(dur * FPS)):
    t = k / FPS; im = canvas()
    alpha_text(im, (W // 2, 110), 'Every setting improves', font('Bold', 40), FG, ease(t / 0.5), 'mm')
    alpha_text(im, (760, 190), 'baseline', font('Medium', 20), BLUE, ease(t / 0.5), 'mm'); alpha_text(im, (900, 190), '+ CroSS', font('Medium', 20), ORANGE, ease(t / 0.5), 'mm')
    for q, (nm, a_, b_, g_) in enumerate(rowsum):
        y = 250 + q * 66; a = ease((t - 0.4 - 0.35 * q) / 0.5)
        alpha_text(im, (120, y), nm, font('Regular', 24), FG, a, 'lm')
        alpha_text(im, (760, y), a_, font('Medium', 26), FG, a, 'mm'); alpha_text(im, (900, y), b_, font('Bold', 26), FG, a, 'mm')
        alpha_text(im, (1060, y), g_, font('Bold', 26), GREEN, a, 'mm')
    alpha_text(im, (W // 2, 560), 'Test results, mean of two labelled splits  ·  same network at inference: +0 ms, +0 parameters',
               font('Regular', 20), MUTED, ease((t - 2.2) / 0.5), 'mm')
    emit(fade_all(im, min(ease(t / 0.4), ease((dur - t) / 0.5))))

# ---------------------------------------------------------------- 7. credits
text_card([('CroSS', font('Bold', 46), ORANGE, 200, 0.0),
           ('Authors and affiliations withheld for double-anonymous review', font('Medium', 24), FG, 270, 0.3),
           ('Data: FMB (Liu et al., ICCV 2023) and M3FD (Liu et al., CVPR 2022)', font('Regular', 20), MUTED, 360, 0.6),
           ('Frameworks: UniMatch, UniMatch V2, Unbiased Teacher, Detectron2, MixPL', font('Regular', 20), MUTED, 392, 0.6),
           ('All results are offline predictions on held-out test frames; no robot was operated for this video.', font('Regular', 20), MUTED, 424, 0.6),
           ('Code, configurations and training logs are included in the multimedia attachment.', font('Medium', 22), FG, 500, 1.0)], 6.5)

ff.stdin.close(); ff.wait()
print('frames', nframes, 'seconds %.1f' % (nframes / FPS))
