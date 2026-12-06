"""Fills the project page template (webpage/template.html) with the numbers of results_reported/numbers.json and the
per-frame test comparisons of logs/per_frame_comparisons. No number on the page is typed by hand.
usage: python build_webpage.py <repo root> <page dir with media/manifest.json>"""
import csv, json, sys
import numpy as np
ROOT, PAGE = sys.argv[1], sys.argv[2]
N = json.load(open(ROOT + '/results_reported/numbers.json'))
M = json.load(open(PAGE + '/media/manifest.json'))
PF = ROOT + '/logs/per_frame_comparisons/'
CLIP = {'segv2': ('seg_v2_s1', 61, 'miou'), 'segv1': ('seg_v1_s0', 220, 'miou'), 'det': ('det_s0', 600, 'f1')}
for d in M['demos']:
    src, r0, k = CLIP[d['id']]
    c = d['conds'][0]
    rows = list(csv.DictReader(open(PF + src + '/full/frames.csv')))
    clip = rows[r0:r0 + len(c['gain'])]
    assert [round(float(r['gain']), 2) for r in clip] == c['gain']
    c['va'] = [round(float(r[k + '_a']), 1) for r in clip]
    c['vb'] = [round(float(r[k + '_b']), 1) for r in clip]
    c['frame0'] = r0 + 1
    if k == 'f1':
        c['fpa'] = [int(float(r['fp_a'])) for r in clip]; c['fpb'] = [int(float(r['fp_b'])) for r in clip]
    c['split'] = src.split('_')[-1]
wins = {}
for name, srcs in (('UniMatch', ('seg_v1_s0', 'seg_v1_s1')), ('UniMatch V2', ('seg_v2_s0', 'seg_v2_s1')), ('Detection', ('det_s0', 'det_s1'))):
    w = l = 0
    for s in srcs:
        for r in csv.DictReader(open(PF + s + '/full/frames.csv')):
            g = float(r['gain']); w += g > 0; l += g < 0
    wins[name] = [w, l]
fp = {}
for s in ('det_s0', 'det_s1'):
    R = list(csv.DictReader(open(PF + s + '/full/frames.csv')))
    fp[s] = {k: int(sum(float(r[k]) for r in R)) for k in ('fp_a', 'fp_b', 'tp_a', 'tp_b', 'gt')}
R = json.load(open(ROOT + '/results_reported/results.json'))
VAR = {k: {m: v[m] for m in ('AP', 'AP50')} for k, v in R['det_variants_s0_test'].items()}
SR = R['seg']
sm = lambda t: float(np.mean([SR[t + '_s0']['test_miou'], SR[t + '_s1']['test_miou']]))
ABL = {}
for key, t in (('base', 'fmb_blk_unimatch'), ('cls', 'fmb_blk_abl_plgonly'), ('xs', 'fmb_blk_abl_jepaonly'), ('both', 'fmb_blk_D')):
    ABL['abl%sfive' % key] = sm(t + '_p5'); ABL['abl%sten' % key] = sm(t)
D = {'var': VAR, 'seg': N['seg_main'], 'sup': float(N['TabSupFull']), 'det': N['det'], 'segclass': N['seg_class'], 'detclass': N['det_class'],
     'robust': N['robust'], 'abl': ABL,
     'wins': wins, 'fp': fp, 'manifest': M}
html = open(ROOT + '/webpage/template.html').read().replace('/*DATA*/null', json.dumps(D, separators=(',', ':')))
open(PAGE + '/index.html', 'w').write(html)
print('wrote', PAGE + '/index.html', len(html), 'bytes')
