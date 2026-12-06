"""Sensor-failure evaluation of FINISHED UniMatch V2 runs (added; no training; same for every method).

Same conditions as eval_robust.py (its corrupt() is imported, so the corruptions are identical):
  full    both sensors (= the normal number; must reproduce result.json)
  dark    visible image darkened (night / under-exposure); infrared unchanged
  no_ir   infrared camera dead (its channels blank), fused model as is
  no_vis  visible camera dead (its channels blank), fused model as is
Same evaluation as the V2 training script (its evaluate(): resize to a multiple of 14, predict, resize back), on the
reported model (the EMA teacher, 'model_ema' in latest.pth), on the run's validation and test lists.
Results: exp/<tag>/robust_v2.json and a table; the 'full' test number is checked against result.json.
usage (GPU node, env ltp, inside msseg/):
  python eval_robust_v2.py fmb_blk_v2_unimatch_s0 fmb_blk_v2_plgjcl_s0 fmb_blk_v2_unimatch_s1 fmb_blk_v2_plgjcl_s1
  (--splits test to skip validation; --modes full to only check the clean number)
"""
import argparse
import json
import os
import sys

import torch
import yaml
from torch.utils.data import DataLoader

_argv = sys.argv
sys.argv = sys.argv[:1]  # the training module may parse arguments when imported
import unimatch_v2_plgjcl as V2  # noqa: E402
sys.argv = _argv
from eval_robust import corrupt  # noqa: E402
from dataset.ms import MSSemiDataset  # noqa: E402
from v2.dpt_ms import TwoSensorDPT  # noqa: E402

MODES = ['full', 'dark', 'no_ir', 'no_vis']


class Corrupted(torch.nn.Module):
    """The model, fed with one sensor corrupted (corruption applied on CPU exactly as in eval_robust.py)."""

    def __init__(self, net, mode):
        super().__init__()
        self.net, self.mode = net, mode

    def forward(self, x):
        if self.mode != 'full':
            x = corrupt(x.detach().cpu(), self.mode).to(x.device)
        return self.net(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tags', nargs='+')
    ap.add_argument('--exp', default='exp')
    ap.add_argument('--splits', default='val,test')
    ap.add_argument('--modes', default=','.join(MODES))
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    modes = []
    for m in a.modes.split(','):  # keep only conditions eval_robust.corrupt() knows (checked on a dummy input)
        try:
            if m != 'full':
                corrupt(torch.zeros(1, 6, 28, 28), m)
            modes.append(m)
        except Exception as e:  # noqa: BLE001
            print('skip condition %s (eval_robust.corrupt: %s)' % (m, e))
    a.modes = ','.join(modes)
    rows = []
    for tag in a.tags:
        d = os.path.join(a.exp, tag)
        if not os.path.exists(os.path.join(d, 'result.json')):
            print('skip %s (not finished)' % tag)
            continue
        cfg = yaml.load(open(os.path.join(d, 'config.yaml')), Loader=yaml.Loader)
        res = json.load(open(os.path.join(d, 'result.json')))
        net = TwoSensorDPT(cfg)
        ck = torch.load(os.path.join(d, 'latest.pth'), map_location='cpu', weights_only=False)
        sd = ck['model_ema']
        del ck
        net.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in sd.items()})
        net.to(dev).eval()
        out_path = os.path.join(d, 'robust_v2.json')
        out = json.load(open(out_path)) if os.path.exists(out_path) else {}
        for split in a.splits.split(','):
            lst = res.get('%s_list' % split)
            if not lst:
                continue
            loader = DataLoader(MSSemiDataset(cfg, 'val', id_path=lst), batch_size=1, num_workers=2, shuffle=False)
            for m in a.modes.split(','):
                with torch.no_grad():
                    miou, _ = V2.evaluate(Corrupted(net, m), loader, cfg)
                out['%s_%s' % (split, m)] = miou
                json.dump(out, open(out_path, 'w'), indent=1)
                print('ROBUST %-26s %-5s %-7s mIoU %.2f' % (tag, split, m, miou), flush=True)
        if 'test_full' in out and 'test_miou' in res:
            ok = abs(out['test_full'] - res['test_miou']) < 0.05
            print('CHECK %s clean test %.2f vs result.json %.2f -> %s' % (tag, out['test_full'], res['test_miou'],
                                                                         'OK' if ok else 'MISMATCH'))
        rows.append((tag, out))
    print('\ntest mIoU per condition')
    print('%-26s' % 'run' + ''.join('%-9s' % m for m in MODES))
    for tag, out in rows:
        print('%-26s' % tag + ''.join('%-9s' % ('%.2f' % out['test_' + m] if 'test_' + m in out else '-') for m in MODES))


if __name__ == '__main__':
    main()
