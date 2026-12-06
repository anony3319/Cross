"""Start a PLGJCL run from a plain Unbiased Teacher checkpoint (added).

Keeps the model weights (student + EMA teacher), the iteration and the LR-scheduler state; drops the optimizer state
(its parameter list differs: PLGJCL adds training-only heads), so SGD momentum restarts.  The PLGJCL heads and
queues start fresh, exactly as they do at the end of the burn-in of a PLGJCL run.
usage: python tools/start_from_ut.py <ut checkpoint .pth> <new output folder>
then:  INIT_FROM=<new output folder> ... bash scripts/run_m3fd.sh
"""
import os
import sys

import torch

src, out = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu", weights_only=False)
kept = {k: v for k, v in ck.items() if k != "optimizer"}
os.makedirs(out, exist_ok=True)
name = os.path.basename(src)
torch.save(kept, os.path.join(out, name))
with open(os.path.join(out, "last_checkpoint"), "w") as f:
    f.write(name)
print("iteration", kept.get("iteration"), "| kept:", sorted(kept.keys()), "| dropped: optimizer ->", os.path.join(out, name))
