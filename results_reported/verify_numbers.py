"""Recomputes every number of the paper from the per-run result files of this repository and checks it against the
value printed in the paper. No GPU, no dependencies beyond NumPy.

usage:  python results_reported/verify_numbers.py               (from the repository root or anywhere)
        python results_reported/verify_numbers.py --tex PATH    (also checks the macros of the paper's tables.tex)

Covered: Table I (per split, mean, supervised reference), Table II, Table III, Table IV, Table V with the control run,
the false-positive and matched-object counts of Section IV-B, per-class gains quoted in the text, the per-frame
statistics behind Fig. 2, the video and the project page, and the re-evaluation of the final segmentation models.
"""
import csv
import json
import os
import re
import sys

import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(H)
FAIL = []


def check(label, value, printed, nd=2):
    """value: recomputed; printed: the number as it appears in the paper (string or number)."""
    ok = ('%.*f' % (nd, value)) == ('%.*f' % (nd, float(printed))) if not isinstance(printed, str) else ('%.*f' % (nd, value)) == printed
    print('  %-58s %10s   paper %-8s %s' % (label, '%.*f' % (nd, value), printed, 'ok' if ok else 'MISMATCH'))
    if not ok:
        FAIL.append(label)


def j(*p):
    return json.load(open(os.path.join(H, *p)))


det = lambda n: j('det', n, 'test', 'eval_results.json')['bbox']  # noqa: E731
segr = lambda n: j('seg', n, 'result.json')  # noqa: E731
seg = lambda n: segr(n)['test_miou']  # noqa: E731
m = lambda *v: float(np.mean(v))  # noqa: E731


def mix(n):
    t = j('mixpl', n, 'result.json')['test_teacher']
    return {'AP': 100 * t['coco/bbox_mAP'], 'AP50': 100 * t['coco/bbox_mAP_50']}


print('Table I  FMB segmentation, test mIoU')
T1 = [('UniMatch 5%', 'fmb_blk_unimatch_p5', 'fmb_blk_D_p5', '48.27', '48.74', '0.47'),
      ('UniMatch 10%', 'fmb_blk_unimatch', 'fmb_blk_D', '52.51', '53.15', '0.64'),
      ('UniMatch V2 10%', 'fmb_blk_v2_unimatch', 'fmb_blk_v2_plgjcl', '64.15', '65.03', '0.87')]
for lab, a, b, pa, pb, pg in T1:
    A = [seg(a + '_s0'), seg(a + '_s1')]; B = [seg(b + '_s0'), seg(b + '_s1')]
    check('%s baseline' % lab, m(*A), pa); check('%s + CroSS' % lab, m(*B), pb); check('%s gain' % lab, m(*B) - m(*A), pg)
check('supervised DeepLabV3+, all labels (mean)', m(seg('fmb_blk_supervised_full'), seg('fmb_blk_supervised_full_s1')), '61.07')

print('Table II  M3FD detection, test AP / AP50')
RUNS = {'UT': {'s0': ('m3fd_base_p10_s0', 'm3fd_v2pseudo_ctl_p10_s0'), 's1': ('m3fd_base_p10_s1', 'm3fd_v2pseudo_ctl_p10_s1')},
        'CroSS': {'s0': ('m3fd_v2pseudo_fullut_p10_s0', 'm3fd_v2pseudo_full_p10_s0'), 's1': ('m3fd_v2pseudo_full_p10_s1',)}}
T = {k: {s: {mt: m(*(det(n)[mt] for n in ns)) for mt in ('AP', 'AP50')} for s, ns in v.items()} for k, v in RUNS.items()}
T['MixPL'] = {'s0': mix('m3fd_mixpl_base_p10_s0'), 's1': mix('m3fd_mixpl_base_p10_s1')}
for k in T:
    T[k]['mean'] = {mt: m(T[k]['s0'][mt], T[k]['s1'][mt]) for mt in ('AP', 'AP50')}
P2 = {'MixPL': ('17.20', '34.90', '15.40', '33.20', '16.30', '34.05'), 'UT': ('20.20', '39.96', '18.21', '37.05', '19.21', '38.50'),
      'CroSS': ('20.39', '40.98', '18.54', '37.75', '19.46', '39.36')}
for k, pv in P2.items():
    for i, (s, mt) in enumerate([(s, mt) for s in ('s0', 's1', 'mean') for mt in ('AP', 'AP50')]):
        check('%s %s %s' % (k, s, mt), T[k][s][mt], pv[i])
check('AP50 gain over Unbiased Teacher', T['CroSS']['mean']['AP50'] - T['UT']['mean']['AP50'], '0.86')
check('AP gain over Unbiased Teacher', T['CroSS']['mean']['AP'] - T['UT']['mean']['AP'], '0.26')
check('AP50 gain over MixPL', T['CroSS']['mean']['AP50'] - T['MixPL']['mean']['AP50'], '5.31')

print('Table III  run-level comparisons (CroSS minus Unbiased Teacher)')
for o, b, pa, pb in [('m3fd_v2pseudo_fullut_p10_s0', 'm3fd_base_p10_s0', '0.30', '0.61'), ('m3fd_v2pseudo_full_p10_s0', 'm3fd_v2pseudo_ctl_p10_s0', '0.08', '1.42'),
                     ('m3fd_v2pseudo_full_p10_s1', 'm3fd_base_p10_s1', '0.60', '1.05'), ('m3fd_v2pseudo_full_p10_s1', 'm3fd_v2pseudo_ctl_p10_s1', '0.05', '0.35')]:
    check('%s - %s  AP' % (o[13:], b[5:]), det(o)['AP'] - det(b)['AP'], pa)
    check('%s - %s  AP50' % (o[13:], b[5:]), det(o)['AP50'] - det(b)['AP50'], pb)
# which comparisons share a burn-in checkpoint: CroSS runs that resumed from model_0002499 copied from the baseline's start
for o in ('m3fd_v2pseudo_fullut_p10_s0', 'm3fd_v2pseudo_full_p10_s0', 'm3fd_v2pseudo_full_p10_s1', 'm3fd_v2pseudo_ctl_p10_s0', 'm3fd_v2pseudo_ctl_p10_s1'):
    first = re.search(r'Loading from (\S+)', open(os.path.join(H, 'det', o, 'log.txt')).read())
    print('  %-34s %s' % (o, 'resumed from the shared iteration-2,499 checkpoint' if first and 'model_0002499' in first.group(1) else 'trained from ImageNet (its burn-in is the shared one)'))

for o in sorted(os.listdir(os.path.join(H, 'det'))):
    cfg = open(os.path.join(H, 'det', o, 'config.yaml')).read()
    if 'SPIKE_CLIP_NORM' in cfg:
        st = [json.loads(x) for x in open(os.path.join(H, 'det', o, 'metrics.json')) if x.strip()]
        c = max(x.get('clipped_steps', 0) for x in st)
        print('  gradient guard (norm > 10) in %-30s acted on %d of 15,000 steps (%.2f%%)' % (o, c, c / 150))
        if c / 150 > 0.3 + 1e-9:
            FAIL.append('guard ' + o)
print('Table IV  contribution of each term (UniMatch, mean of two splits)')
for lab, t, p5, p10 in [('baseline', 'fmb_blk_unimatch', '48.27', '52.51'), ('class-level contrast', 'fmb_blk_abl_plgonly', '48.81', '52.68'),
                        ('cross-sensor prediction', 'fmb_blk_abl_jepaonly', '49.11', '53.10'), ('both (CroSS)', 'fmb_blk_D', '48.74', '53.15')]:
    check('%s, 5%%' % lab, m(seg(t + '_p5_s0'), seg(t + '_p5_s1')), p5); check('%s, 10%%' % lab, m(seg(t + '_s0'), seg(t + '_s1')), p10)

print('Table V  detection design choices, split 0 (test)')
for lab, n, pa, pb in [('control (Unbiased Teacher)', 'ctl', '19.97', '39.55'), ('final', 'full', '20.04', '40.97'), ('cap 0.10', 'fullc10', '19.99', '39.78'),
                       ('scale-specific queues', 'fullsc', '19.97', '39.49'), ('Lambda 0.5', 'fullL5', '19.57', '39.15'), ('detached', 'fulldh', '19.50', '38.72')]:
    r = det('m3fd_v2pseudo_%s_p10_s0' % n)
    check(lab + ' AP', r['AP'], pa); check(lab + ' AP50', r['AP50'], pb)

print('Per-class gains quoted in the text')
v2a = np.mean([segr('fmb_blk_v2_unimatch_s%d' % s)['test_iou'] for s in (0, 1)], 0)
v2b = np.mean([segr('fmb_blk_v2_plgjcl_s%d' % s)['test_iou'] for s in (0, 1)], 0)
check('UniMatch V2 truck IoU gain', v2b[9] - v2a[9], '8.4', 1); check('UniMatch V2 bus IoU gain', v2b[10] - v2a[10], '8.8', 1)
tr = lambda k: m(m(*(det(n)['AP-Truck'] for n in RUNS[k]['s0'])), m(*(det(n)['AP-Truck'] for n in RUNS[k]['s1'])))  # noqa: E731
check('M3FD truck AP gain', tr('CroSS') - tr('UT'), '1.69')

print('Low light (visible image x0.25 at test time)')
dk = lambda n: m(*(json.load(open(os.path.join(H, 'seg', '%s_s%d' % (n, k), 'robust_v2.json')))['test_dark'] for k in (0, 1)))  # noqa: E731
check('UniMatch V2 gain in low light', dk('fmb_blk_v2_plgjcl') - dk('fmb_blk_v2_unimatch'), '1.45')
RB = j('results.json')['det_robust']
dd = [RB[o]['vis_dark']['AP50'] - RB[b]['vis_dark']['AP50'] for b, o in (('UT_s0', 'FULLUT_s0'), ('CTL_s0', 'FULL_s0'))]
check('Unbiased Teacher AP50 gain in low light', (np.mean(dd) + RB['FULL_s1']['vis_dark']['AP50'] - RB['UT_s1']['vis_dark']['AP50']) / 2, '1.16')
cl = [RB[o]['clean']['AP50'] - RB[b]['clean']['AP50'] for b, o in (('UT_s0', 'FULLUT_s0'), ('CTL_s0', 'FULL_s0'))]
check('same evaluation, normal light (smaller)', (np.mean(cl) + RB['FULL_s1']['clean']['AP50'] - RB['UT_s1']['clean']['AP50']) / 2, '1.03')
nv = lambda n: m(*(json.load(open(os.path.join(H, 'seg', '%s_s%d' % (n, k), 'robust_v2.json')))['test_full'] for k in (0, 1)))  # noqa: E731
check('UniMatch V2 same evaluation, normal light (smaller)', nv('fmb_blk_v2_plgjcl') - nv('fmb_blk_v2_unimatch'), '0.86')

print('False positives and matched objects (score >= 0.5, 800 test images, CroSS vs. run A)')
PF = os.path.join(ROOT, 'logs', 'per_frame_comparisons')
S = {k: 0 for k in ('fp_a', 'fp_b', 'tp_a', 'tp_b')}
for s in ('det_s0', 'det_s1'):
    for r in csv.DictReader(open(os.path.join(PF, s, 'full', 'frames.csv'))):
        for k in S:
            S[k] += float(r[k])
check('false positives, Unbiased Teacher', S['fp_a'], '6383', 0); check('false positives, CroSS', S['fp_b'], '5938', 0)
check('fewer false positives', S['fp_a'] - S['fp_b'], '445', 0); check('reduction (%)', 100 * (S['fp_a'] - S['fp_b']) / S['fp_a'], '7', 0)
check('matched objects, Unbiased Teacher', S['tp_a'], '9741', 0); check('matched objects, CroSS', S['tp_b'], '9735', 0)

print('Per-frame test statistics (video, project page) and re-evaluation of the final models')
for s, w, l in [('seg_v1_s0', 185, 94), ('seg_v1_s1', 165, 115), ('seg_v2_s0', 131, 148), ('seg_v2_s1', 164, 116), ('det_s0', 344, 191), ('det_s1', 298, 258)]:
    g = [float(r['gain']) for r in csv.DictReader(open(os.path.join(PF, s, 'full', 'frames.csv')))]
    check('%s frames CroSS better' % s, sum(x > 0 for x in g), str(w), 0); check('%s frames baseline better' % s, sum(x < 0 for x in g), str(l), 0)
    info = json.load(open(os.path.join(PF, s, 'info.json')))
    if 'run_a' in info:
        check('%s logged test mIoU of run A' % s, info['test_miou_a_reported'], '%.4f' % seg(info['run_a']), 4)
re_eval = []
for n in ('fmb_blk_unimatch', 'fmb_blk_D', 'fmb_blk_v2_unimatch', 'fmb_blk_v2_plgjcl'):
    for s in (0, 1):
        f = os.path.join(H, 'seg', '%s_s%d' % (n, s))
        rf = [x for x in ('robust.json', 'robust_v2.json') if os.path.exists(os.path.join(f, x))]
        if rf:
            r = json.load(open(os.path.join(f, rf[0])))
            v = r.get('test_full', r.get('full'))
            if v is not None:
                re_eval.append(abs(v - seg('%s_s%d' % (n, s))))
                print('  re-evaluation %-24s %.3f vs logged %.3f' % ('%s_s%d' % (n, s), v, seg('%s_s%d' % (n, s))))
if re_eval:
    print('  re-evaluated final models: %d, largest difference to the logged test mIoU %.3f' % (len(re_eval), max(re_eval)))
    if max(re_eval) > 0.06:
        FAIL.append('re-evaluation')

print('Data splits (data_splits/)')
DS = os.path.join(ROOT, 'data_splits')
if os.path.isdir(os.path.join(DS, 'FMB')):
    rd = lambda *p: [x.strip() for x in open(os.path.join(DS, *p)) if x.strip()]  # noqa: E731
    for d, nl in (('splits_blk', 122), ('splits_blk_p5', 61), ('splits_blk_full', 1098)):
        Hd, Te = rd('FMB', d, 'holdout.txt'), rd('FMB', d, 'test.txt')
        check('FMB %s test pairs' % d, len(Te), '280', 0); check('FMB %s validation pairs' % d, len(Hd), '122', 0)
        for sd in ('s0', 's1'):
            L, U = rd('FMB', d, sd, 'labeled.txt'), rd('FMB', d, sd, 'unlabeled.txt')
            check('FMB %s %s labelled pairs' % (d, sd), len(L), str(nl), 0)
            check('FMB %s %s labelled + unlabelled' % (d, sd), len(L) + len(U), '1098', 0)
            check('FMB %s %s overlap between sets' % (d, sd), len((set(L) | set(U)) & set(Hd)) + len(set(L) & set(U)), '0', 0)
if os.path.isdir(os.path.join(DS, 'M3FD', 'semi_val')):
    img = lambda f: [i['file_name'] for i in json.load(open(os.path.join(DS, 'M3FD', 'semi_val', f)))['images']]  # noqa: E731
    fr = lambda names: {int(os.path.basename(n)[:5]) for n in names}  # noqa: E731
    te, va = img('test.json'), img('val.json')
    check('M3FD test images', len(te), '800', 0); check('M3FD validation images', len(va), '390', 0)
    check('M3FD test objects (= per-frame logs)', len(json.load(open(os.path.join(DS, 'M3FD', 'semi_val', 'test.json')))['annotations']), '7965', 0)
    ev = fr(te) | fr(va)
    for sd in ('s0', 's1'):
        L, U = img('labeled_p10_%s.json' % sd), img('unlabeled_p10_%s.json' % sd)
        check('M3FD %s labelled images' % sd, len(L), '285', 0)
        tr = fr(L) | fr(U)
        check('M3FD %s overlap between sets' % sd, len(tr & ev) + len(set(L) & set(U)) + len(set(te) & set(va)), '0', 0)
        check('M3FD %s nearest training frame to test/validation' % sd, min(min(abs(t - e) for e in ev) for t in tr), '11', 0)
else:
    print('  data_splits/ not present: skipped')

if '--tex' in sys.argv:
    tex = open(sys.argv[sys.argv.index('--tex') + 1]).read()
    mac = dict(re.findall(r'\\newcommand\{\\(\w+)\}\{([-0-9.]+)\}', tex))
    want = {'segvfivegain': '0.47', 'segvtengain': '0.64', 'segvtwogain': '0.87', 'segvtwoours': '65.03', 'TabSupFull': '61.07',
            'detAPfiftygain': '0.86', 'detAPgain': '0.26', 'detAPfiftyovermixpl': '5.31', 'detpairswonAP': '4', 'detpairswonAPfifty': '4',
            'detpairsshared': '3', 'robvtwodark': '1.45', 'robdetdarkAPfifty': '1.16', 'ablxsgainfive': '0.83', 'vtwotruck': '8.4', 'vtwobus': '8.8', 'dettruck': '1.69',
            'detvarbelow': '3', 'detctlAPfifty': '39.55'}
    print('tables.tex macros')
    for k, v in want.items():
        ok = mac.get(k) == v
        print('  %-24s %-8s %s' % (k, mac.get(k), 'ok' if ok else 'MISMATCH (expected %s)' % v))
        if not ok:
            FAIL.append('macro ' + k)

print()
print('ALL CHECKS PASSED' if not FAIL else '%d CHECK(S) FAILED: %s' % (len(FAIL), ', '.join(FAIL)))
sys.exit(1 if FAIL else 0)
