"""Results chart for the paper (fig_gains.pdf), from tables/results.json via latex/tables_numbers.json."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
N = json.load(open('latex/tables_numbers.json'))
BLUE, ORANGE, GREEN, INK, MUTE = '#1497D4', '#E8740C', '#1E8F4E', '#1B2430', '#6B7684'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.edgecolor': '#c8ced6', 'axes.linewidth': 0.6,
                     'xtick.color': INK, 'ytick.color': MUTE})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.45, 1.55), gridspec_kw={'width_ratios': [1, 1.05]})
labs = ['UniMatch, 5%', 'UniMatch, 10%', 'UniMatch V2']
keys = ['vfive', 'vten', 'vtwo']
g = [sum(N['seg_main'][k]['ours']) / 2 - sum(N['seg_main'][k]['base']) / 2 for k in keys]
a1.barh(range(3), g, height=0.55, color=ORANGE)
for i, v in enumerate(g):
    a1.text(v + 0.03, i, '+%.2f' % v, va='center', fontsize=6.6, color=GREEN, fontweight='bold')
a1.set_yticks(range(3)); a1.set_yticklabels(labs, fontsize=6.4); a1.invert_yaxis(); a1.set_xlim(0, 1.25)
a1.set_xlabel('mIoU gain over baseline', color=MUTE, fontsize=6.5)
a1.set_title('(a) FMB segmentation', fontsize=7.3, color=INK, loc='left')
P = N['det']['pairs']; order = ['s0 fullut-vs-UTlocked', 's0 full-vs-twin', 's1 full-vs-UT', 's1 full-vs-twin']
names = ['split 0, run 1', 'split 0, twin', 'split 1, run 1', 'split 1, twin']
y = range(4)
a2.barh([i + 0.19 for i in y], [P[k]['AP50'] for k in order], height=0.36, color=ORANGE, label='AP$_{50}$')
a2.barh([i - 0.19 for i in y], [P[k]['AP'] for k in order], height=0.36, color='#F6B77C', label='AP')
for i, k in enumerate(order):
    a2.text(P[k]['AP50'] + 0.04, i + 0.19, '+%.2f' % P[k]['AP50'], va='center', fontsize=6.2, color=GREEN, fontweight='bold')
a2.set_yticks(list(y)); a2.set_yticklabels(names, fontsize=6.2); a2.invert_yaxis(); a2.set_xlim(0, 2.15)
a2.set_xlabel('gain over paired baseline', color=MUTE, fontsize=6.5)
a2.legend(frameon=False, loc='lower right', fontsize=6.2, handlelength=1, borderaxespad=0.1)
a2.set_title('(b) M3FD: 4/4 paired wins', fontsize=7.3, color=INK, loc='left')
for a in (a1, a2):
    a.spines['top'].set_visible(False); a.spines['right'].set_visible(False); a.tick_params(length=2)
    a.axvline(0, color=INK, lw=0.6); a.grid(axis='x', color='#eef1f4', lw=0.6); a.set_axisbelow(True)
fig.tight_layout(pad=0.3, w_pad=0.8)
fig.savefig('latex/fig_gains.pdf', bbox_inches='tight', pad_inches=0.02); fig.savefig('latex/fig_gains.png', dpi=250, bbox_inches='tight', pad_inches=0.02)
