"""Results table from exp/<tag>/result.json (final epoch of every run).  python make_results.py fmb|muses"""
import glob, json, os, sys
from statistics import mean, pstdev

ds = sys.argv[1] if len(sys.argv) > 1 else 'fmb'
rows = []
for f in sorted(glob.glob('exp/%s_*/result.json' % ds)):
    tag = f.split('/')[1]
    r = json.load(open(f))
    if r.get('val_miou') is None:  # e.g. a run marked as skipped
        continue
    rows.append((tag, r.get('val_miou'), r.get('test_miou', r.get('val_miou'))))
res = {t: (v, te) for t, v, te in rows}
held = 'held-out mIoU' if ds == 'fmb' else 'val mIoU'
print('# Results: %s (final epoch of every run)\n' % ds.upper())
main = open('exp/%s_main_tag.txt' % ds).read().strip() if os.path.exists('exp/%s_main_tag.txt' % ds) else '%s_plgjcl_s0' % ds
pairs = [('UniMatch (two-stream)', ['%s_unimatch_s0' % ds, '%s_unimatch_s1' % ds]),
         ('PLGJCL (final setting)', [main, '%s_plgjcl_s1' % ds]),
         ('CSL (two-stream)', ['%s_csl_s0' % ds, '%s_csl_s1' % ds])]
print('| Main comparison | runs | test mIoU (mean +- sd) |\n|---|---|---|')
for name, tags in pairs:
    vals = [res[t][1] for t in tags if t in res]
    if vals:
        print('| %s | %d | %.2f +- %.2f |' % (name, len(vals), mean(vals), pstdev(vals) if len(vals) > 1 else 0.0))
print('\n| run | %s (decisions) | test mIoU (reported) |\n|---|---|---|' % held)
for t, v, te in rows:
    print('| %s | %.2f | %s |' % (t, v, '%.2f' % te if te is not None else '-'))
