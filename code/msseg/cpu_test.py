"""Runs unimatch_plgjcl.py / unimatch.py on CPU (dummy data): GPU and DDP calls are stubbed."""
import os, sys, runpy
import torch, torch.distributed as dist
from torch import nn
torch.Tensor.cuda = lambda self, *a, **k: self
nn.Module.cuda = lambda self, *a, **k: self
nn.SyncBatchNorm.convert_sync_batchnorm = staticmethod(lambda m, *a, **k: m)
class FakeDDP(nn.Module):
    def __init__(self, module, *a, **k):
        super().__init__(); self.module = module
    def forward(self, *a, **k): return self.module(*a, **k)
nn.parallel.DistributedDataParallel = FakeDDP
import util.dist_helper as dh
def setup(backend="gloo", port=None):
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1"); os.environ.setdefault("MASTER_PORT", "29599")
    dist.init_process_group("gloo", rank=0, world_size=1); return 0, 1
dh.setup_distributed = setup
os.environ["LOCAL_RANK"] = "0"
script = sys.argv[1]; sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
