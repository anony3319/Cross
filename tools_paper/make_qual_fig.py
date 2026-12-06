"""Paper qualitative figure (fig_qual.pdf) and the Fig. 1 thumbnails, from the test-set stills of run_slider.sh.
Rows are chosen frames (demo, condition, test index, optional crop as fractions x0,y0,x1,y1 to zoom on small objects).
Columns: visible, infrared, baseline, CroSS (ours), ground truth.
usage: python make_qual_fig.py <slider dir> <latex dir>"""
import os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

SRC, OUT = sys.argv[1], sys.argv[2]
ROWS = [('seg_v2_s1', 'full', 87, None, 'Segmentation\n(night)'),
        ('seg_v2_s1', 'full', 164, None, 'Segmentation\n(night)'),
        ('seg_v2_s1', 'full', 277, None, 'Segmentation\n(day)'),
        ('det_s1', 'full', 438, (0.36, 0.52, 0.86, 1.0), 'Detection\n(tunnel, zoom)'),
        ('det_s1', 'full', 526, None, 'Detection\n(day)')]
COLS = [('vis', 'Visible', '#1B2430'), ('ir', 'Infrared', '#1B2430'), ('a', 'Baseline', '#1497D4'),
        ('b', 'CroSS (ours)', '#E8740C'), ('gt', 'Ground truth', '#1B2430')]
FIG1 = {'seg': ('seg_v2_s1', 'full', 87, None), 'det': ('det_s1', 'full', 438, (0.36, 0.52, 0.86, 1.0))}


def load(demo, mode, idx, k, crop):
    im = Image.open(os.path.join(SRC, demo, mode, 'stills', 'top', '%05d_%s.jpg' % (idx, k))).convert('RGB')
    if crop:
        W, H = im.size
        x0, y0, x1, y1 = crop
        im = im.crop((int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)))
    W, H = im.size  # centre-crop to 4:3 so every panel has the same shape
    if W / H > 4 / 3:
        nw = int(H * 4 / 3); im = im.crop(((W - nw) // 2, 0, (W - nw) // 2 + nw, H))
    elif W / H < 4 / 3:
        nh = int(W * 3 / 4); im = im.crop((0, (H - nh) // 2, W, (H - nh) // 2 + nh))
    return im.resize((640, 480), Image.LANCZOS)


W = 7.16
lw = 0.42
cw = (W - lw) / 5
ar = 0.75
rh = cw * ar
fig = plt.figure(figsize=(W, 0.26 + len(ROWS) * (rh + 0.035)))
H = fig.get_figheight()
for j, (_, name, c) in enumerate(COLS):
    fig.text((lw + j * cw + cw / 2) / W, 1 - 0.12 / H, name, ha='center', va='center', fontsize=8.5, fontweight='bold',
             color=c, family='DejaVu Sans')
for i, (demo, mode, idx, crop, lab) in enumerate(ROWS):
    y0 = H - 0.24 - (i + 1) * (rh + 0.035)
    fig.text(0.2 / W, (y0 + rh / 2) / H, lab, rotation=90, ha='center', va='center', fontsize=6.8, color='#1B2430',
             family='DejaVu Sans', linespacing=1.1)
    for j, (k, _, _) in enumerate(COLS):
        ax = fig.add_axes([(lw + j * cw) / W, y0 / H, (cw - 0.03) / W, rh / H])
        ax.imshow(load(demo, mode, idx, k, crop))
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor('#E8740C' if k == 'b' else '#d0d5db'); s.set_linewidth(2.0 if k == 'b' else 0.5)
fig.savefig(os.path.join(OUT, 'fig_qual.pdf'), dpi=300)
fig.savefig(os.path.join(OUT, 'fig_qual.png'), dpi=150)
for task, (demo, mode, idx, crop) in FIG1.items():
    for k in ('a', 'b'):
        load(demo, mode, idx, k, crop).resize((480, 360), Image.LANCZOS).save(os.path.join(OUT, 'fig1_%s_%s.jpg' % (task, k)), quality=92)
print('wrote fig_qual.pdf and Fig. 1 thumbnails')
