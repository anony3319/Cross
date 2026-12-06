"""Pre-push check of the release: required files present, no identifying strings, numbers verified.
usage: python tools_paper/check_release.py [extra words to forbid, e.g. your user name, lab, cluster, university]"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REQUIRED = {  # path: why it is needed 
    'data_prep/prep_fmb_blocks.py': 'FMB block splits (README section 3.1)',
    'data_splits/FMB/splits_blk/test.txt': 'exact FMB 10 % lists',
    'data_splits/FMB/splits_blk_p5/s0/labeled.txt': 'exact FMB 5 % lists',
    'data_splits/FMB/splits_blk_full/s0/labeled.txt': 'exact FMB all-label lists',
    'data_splits/M3FD/semi_val/test.json': 'exact M3FD splits',
    'env_cross.yml': 'exact main environment (conda env export)',
    'env_mixpl.yml': 'exact MixPL environment',
    'results_reported/verify_numbers.py': 'number verification',
    'logs/per_frame_comparisons/det_s0/full/frames.csv': 'false-positive counts and per-frame statistics',
}
missing = [(p, w) for p, w in REQUIRED.items() if not os.path.exists(os.path.join(ROOT, p))]
print('Required files')
for p, w in REQUIRED.items():
    print('  %-52s %s' % (p, 'MISSING  <- ' + w if (p, w) in missing else 'ok'))

words = ['/home/', '/scratch/', '/Users/', '/gpfs/', '/lustre/'] + sys.argv[1:]
pat = re.compile('|'.join(re.escape(w) for w in words), re.I)
hits = []
for dp, dn, fn in os.walk(ROOT):
    dn[:] = [d for d in dn if d not in ('.git', '__pycache__')]
    for f in fn:
        p = os.path.join(dp, f)
        if os.path.getsize(p) > 20_000_000 or f == 'check_release.py':
            continue
        try:
            t = open(p, encoding='utf-8', errors='ignore').read()
        except OSError:
            continue
        for mt in pat.finditer(t):
            hits.append((os.path.relpath(p, ROOT), t[max(0, mt.start() - 30):mt.end() + 30].replace('\n', ' ')))
print('\nAnonymity scan (%s): %d hit(s)' % (', '.join(words), len(hits)))
for p, ctx in hits[:30]:
    print('  %s: ...%s...' % (p, ctx))

print('\nNumber verification')
r = subprocess.run([sys.executable, os.path.join(ROOT, 'results_reported', 'verify_numbers.py')], capture_output=True, text=True)
print('  ' + r.stdout.strip().splitlines()[-1])
ok = not missing and not hits and r.returncode == 0
print('\n' + ('READY TO PUSH' if ok else 'NOT READY: fix the items above'))
sys.exit(0 if ok else 1)
