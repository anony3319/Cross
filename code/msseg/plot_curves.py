"""Validation-mIoU curves from training logs (no GPU).  One line per run, read from exp/<tag>/train.log
("Evaluation original" lines, one every eval_every epochs).  Writes a PNG and a PDF for the paper.
usage:  python plot_curves.py fmb_blk_unimatch_s0:UniMatch fmb_blk_D_s0:PLGJCL --out figs/val_curves_s0
"""
import argparse
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

STYLE = [dict(color='#6b6b6b', ls='--', marker='o'), dict(color='#1f5fbf', ls='-', marker='s'),
         dict(color='#c4581a', ls='-.', marker='^'), dict(color='#2e8b57', ls=':', marker='D')]


def curve(log, every):
    v = [float(m.group(1)) for m in re.finditer(r'Evaluation original \*+ >>>> MeanIoU: ([0-9.]+)', open(log).read())]
    return [every * (i + 1) for i in range(len(v))], v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+', help='tag:label')
    ap.add_argument('--exp', default='exp')
    ap.add_argument('--every', type=int, default=10)
    ap.add_argument('--out', default='figs/val_curves')
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.2, 3.0), dpi=200)
    for k, r in enumerate(a.runs):
        tag, lab = (r.split(':', 1) + [r])[:2]
        x, y = curve(os.path.join(a.exp, tag, 'train.log'), a.every)
        if not y:
            print('no evaluations in %s' % tag)
            continue
        st = STYLE[k % len(STYLE)]
        ax.plot(x, y, lw=2, ms=5, label=lab, **st)
        ax.annotate('%.1f' % y[-1], (x[-1], y[-1]), textcoords='offset points', xytext=(6, -3), fontsize=8,
                    color='#222222')
    ax.set_xlabel('epoch')
    ax.set_ylabel('validation mIoU (%)')
    ax.grid(axis='y', color='#e3e3e3', lw=0.8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig('%s.%s' % (a.out, ext))
    print('wrote %s.png / .pdf' % a.out)


if __name__ == '__main__':
    main()
