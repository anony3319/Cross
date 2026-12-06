"""Builds every paper / webpage number from the two result bundles (no hand-typed numbers)."""
import glob, json, os, sys
import numpy as np
B = sys.argv[1]; OUT = sys.argv[2]
def g(p):
    f = glob.glob(os.path.join(B, '*', '*', p)); assert f, p; return f[0]
def det_test(n):
    r = json.load(open(g('det_output/%s/test/eval_results.json' % n))); return r['bbox']
def seg(n): return json.load(open(g('seg_exp/%s/result.json' % n)))
def mixpl(n):
    t = json.load(open(g('mixpl_work_dirs/%s/result.json' % n)))['test_teacher']
    return {'AP': 100 * t['coco/bbox_mAP'], 'AP50': 100 * t['coco/bbox_mAP_50'], 'AP75': 100 * t['coco/bbox_mAP_75'],
            'APs': 100 * t['coco/bbox_mAP_s'], 'APm': 100 * t['coco/bbox_mAP_m'], 'APl': 100 * t['coco/bbox_mAP_l']}
R = {}
# ---------------- detection
D = {k: det_test(v) for k, v in dict(ut_s0a='m3fd_base_p10_s0', ut_s0b='m3fd_v2pseudo_ctl_p10_s0', plg_s0a='m3fd_v2pseudo_fullut_p10_s0',
     plg_s0b='m3fd_v2pseudo_full_p10_s0', ut_s1a='m3fd_base_p10_s1', ut_s1b='m3fd_v2pseudo_ctl_p10_s1', plg_s1='m3fd_v2pseudo_full_p10_s1').items()}
D['mixpl_s0'], D['mixpl_s1'] = mixpl('m3fd_mixpl_base_p10_s0'), mixpl('m3fd_mixpl_base_p10_s1')
keys = [k for k in D['ut_s0a']]
mean = lambda *rs: {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
ut = {'s0': mean(D['ut_s0a'], D['ut_s0b']), 's1': mean(D['ut_s1a'], D['ut_s1b'])}
pl = {'s0': mean(D['plg_s0a'], D['plg_s0b']), 's1': D['plg_s1']}
mx = {'s0': D['mixpl_s0'], 's1': D['mixpl_s1']}
for t in (ut, pl): t['mean'] = mean(t['s0'], t['s1'])
mx['mean'] = mean(mx['s0'], mx['s1'])
R['det'] = {'runs': D, 'UT': ut, 'PLGJCL': pl, 'MixPL': mx,
            'pairs': {'s0 fullut-vs-UTlocked': {k: D['plg_s0a'][k] - D['ut_s0a'][k] for k in ('AP', 'AP50')},
                      's0 full-vs-twin': {k: D['plg_s0b'][k] - D['ut_s0b'][k] for k in ('AP', 'AP50')},
                      's1 full-vs-UT': {k: D['plg_s1'][k] - D['ut_s1a'][k] for k in ('AP', 'AP50')},
                      's1 full-vs-twin': {k: D['plg_s1'][k] - D['ut_s1b'][k] for k in ('AP', 'AP50')}}}
V = {n: det_test(n) for n in ['m3fd_v2pseudo_ctl_p10_s0', 'm3fd_v2pseudo_full_p10_s0', 'm3fd_v2pseudo_fullc10_p10_s0',
     'm3fd_v2pseudo_fullsc_p10_s0', 'm3fd_v2pseudo_fullL5_p10_s0', 'm3fd_v2pseudo_fulldh_p10_s0']}
R['det_variants_s0_test'] = V
# robustness
rb = {}
import re
for f in glob.glob(os.path.join(B, '*', '*', 'det_top', 'robust_*.out')):
    txt = open(f).read()
    for m, c, ap, ap50 in re.findall(r'ROBUST (\S+)\s+(\S+)\s+AP ([\d.]+) AP50 ([\d.]+)', txt):
        rb.setdefault(m, {})[c] = {'AP': float(ap), 'AP50': float(ap50)}
    hdr = re.findall(r'\nmodel\s+(clean.*)\n', txt)  # the final summary table (survives the log tail)
    if hdr:
        cs = hdr[-1].split()
        for line in txt[txt.rindex('\nmodel '):].splitlines()[1:]:
            p = line.split()
            if len(p) == len(cs) + 1 and all('/' in v for v in p[1:]):
                for c, v in zip(cs, p[1:]):
                    a, b = v.split('/'); rb.setdefault(p[0], {})[c] = {'AP': float(a), 'AP50': float(b)}
R['det_robust'] = rb
# ---------------- segmentation
S = {}
for n in ['fmb_blk_unimatch_s0', 'fmb_blk_unimatch_s1', 'fmb_blk_D_s0', 'fmb_blk_D_s1', 'fmb_blk_unimatch_p5_s0', 'fmb_blk_unimatch_p5_s1',
          'fmb_blk_D_p5_s0', 'fmb_blk_D_p5_s1', 'fmb_blk_v2_unimatch_s0', 'fmb_blk_v2_unimatch_s1', 'fmb_blk_v2_plgjcl_s0',
          'fmb_blk_v2_plgjcl_s1', 'fmb_blk_abl_jepaonly_s0', 'fmb_blk_abl_jepaonly_s1', 'fmb_blk_abl_plgonly_s0', 'fmb_blk_abl_plgonly_s1',
          'fmb_blk_abl_jepaonly_p5_s0', 'fmb_blk_abl_jepaonly_p5_s1', 'fmb_blk_abl_plgonly_p5_s0', 'fmb_blk_abl_plgonly_p5_s1',
          'fmb_blk_supervised_s0', 'fmb_blk_supervised_full', 'fmb_blk_supervised_full_s1', 'fmb_blk_unimatch_rgb_s0']:
    r = seg(n); S[n] = {'test_miou': r['test_miou'], 'test_iou': r['test_iou'], 'val_miou': r.get('val_miou')}
    rp = glob.glob(os.path.join(B, '*', '*', 'seg_exp', n, 'robust*.json'))
    for f in rp:
        if 'teacher' not in f: S[n]['robust'] = json.load(open(f))
R['seg'] = S
json.dump(R, open(OUT, 'w'), indent=1)
print('wrote', OUT)
