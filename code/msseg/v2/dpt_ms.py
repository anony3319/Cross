"""Two-sensor UniMatch V2 model (DINOv2 + DPT) with PLGJCL's heads.

Input: the 7-channel tensor of dataset/ms.py (visible 3, second sensor 3, validity 1).
ONE DINOv2 encoder (shared weights, the official pretrained ViT) encodes each sensor; at each of the 4 DPT
layers the two token maps are fused by a linear layer initialised to their average; the official DPT head is
unchanged.  This mirrors the two-stream DeepLabV3+ of the ResNet runs.

model(x)                 = logits (the official DPT forward on the fused features)
model(x, comp_drop=True) = UniMatch V2's complementary-dropout forward
With regions / pixels / feat / xs the same computation also returns, in this order: the PLGJCL embeddings of the
regions and pixels, the decoder feature (input of the classifier, resized to 1/4 of the input), and the
cross-sensor outputs (projection of each sensor's last-layer tokens; with xs='keys' also each sensor's decoder
feature, i.e. the DPT head run on that sensor alone).
"""
import torch
import torch.nn.functional as F
from torch import nn

from plgjcl.head import ProjectionHead
from v2.backbone.dinov2 import DINOv2
from v2.dpt import DPTHead

MODEL_CONFIGS = {
    'small': {'features': 64, 'out_channels': [48, 96, 192, 384]},
    'base': {'features': 128, 'out_channels': [96, 192, 384, 768]},
}
LAYERS = {'small': [2, 5, 8, 11], 'base': [2, 5, 8, 11]}
AMP = {'on': False}


def region_pool(feat, img_idx, weights):  # identical to unimatch_plgjcl.region_pool
    if img_idx.numel() == 0:
        return feat.new_zeros(0, feat.shape[1])
    B, C, h, w = feat.shape
    m = F.interpolate(weights[:, None].float(), size=(h, w), mode="area")[:, 0]
    R = m.shape[0]
    M = m.new_zeros(B, R, h * w)
    M[img_idx, torch.arange(R, device=m.device)] = m.reshape(R, -1)
    num = torch.bmm(M, feat.float().reshape(B, C, h * w).transpose(1, 2)).sum(0)
    return num / m.sum((1, 2)).clamp(min=1e-6)[:, None]


def head_forward(head, feats, ph, pw):
    """The official DPTHead.forward, also returning path_1 (the classifier's input)."""
    out = []
    for i, x in enumerate(feats):
        x = x.permute(0, 2, 1).reshape((x.shape[0], x.shape[-1], ph, pw))
        x = head.projects[i](x)
        x = head.resize_layers[i](x)
        out.append(x)
    l1, l2, l3, l4 = out
    s = head.scratch
    l1, l2, l3, l4 = s.layer1_rn(l1), s.layer2_rn(l2), s.layer3_rn(l3), s.layer4_rn(l4)
    p4 = s.refinenet4(l4, size=l3.shape[2:])
    p3 = s.refinenet3(p4, l3, size=l2.shape[2:])
    p2 = s.refinenet2(p3, l2, size=l1.shape[2:])
    p1 = s.refinenet1(p2, l1)
    return s.output_conv(p1), p1


class TwoSensorDPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        size = cfg['backbone'].split('_')[-1]
        self.size = size
        self.backbone = DINOv2(model_name=size)
        self.backbone.grad_ckpt = bool(cfg.get('grad_checkpoint', False))  # memory only; same result
        D = self.backbone.embed_dim
        mc = MODEL_CONFIGS[size]
        self.head = DPTHead(cfg['nclass'], D, mc['features'], False, out_channels=mc['out_channels'])
        self.fuse = nn.ModuleList()
        for _ in range(4):
            lin = nn.Linear(2 * D, D, bias=False)
            with torch.no_grad():
                eye = torch.eye(D) * 0.5
                lin.weight.copy_(torch.cat([eye, eye], 1))
            self.fuse.append(lin)
        self.binomial = torch.distributions.binomial.Binomial(probs=0.5)
        plg = cfg.get('plg', {})
        self.proj = ProjectionHead(mc['features'], plg.get('proj_hidden', 2048), plg.get('proj_dim', 128))
        xs = plg.get('xs', {})
        self.xs_mode = xs.get('mode', 'jepa')
        d, hid = int(xs.get('dim', 128)), int(xs.get('hidden', 512))
        self.xs_head = nn.Sequential(nn.Conv2d(D, hid, 1, bias=False), nn.BatchNorm2d(hid), nn.ReLU(True),
                                     nn.Conv2d(hid, d, 1))
        self.xs_pred = nn.Sequential(nn.Conv2d(d, hid, 1, bias=False), nn.BatchNorm2d(hid), nn.ReLU(True),
                                     nn.Conv2d(hid, d, 1))

    def _encode(self, x):
        n = x.shape[0]
        both = self.backbone.get_intermediate_layers(torch.cat([x[:, :3], x[:, 3:6]], 0), LAYERS[self.size])
        fv = [f[:n] for f in both]
        fa = [f[n:] for f in both]
        fused = [self.fuse[i](torch.cat([fv[i], fa[i]], -1)) for i in range(4)]
        return fused, fv, fa

    def _comp_drop(self, feats):  # official UniMatch V2 complementary dropout (device-agnostic)
        bs, dim = feats[0].shape[0], feats[0].shape[-1]
        m1 = self.binomial.sample((bs // 2, dim)).to(feats[0].device) * 2.0
        m2 = 2.0 - m1
        num_kept = int(bs // 2 * (1 - 0.5))
        kept = torch.randperm(bs // 2)[:num_kept]
        m1[kept, :] = 1.0
        m2[kept, :] = 1.0
        mask = torch.cat((m1, m2))
        return [f * mask.unsqueeze(1).to(f.dtype) for f in feats]

    def forward(self, x, comp_drop=False, regions=None, pixels=None, feat=False, xs=False):
        with torch.autocast('cuda' if x.is_cuda else 'cpu', dtype=torch.bfloat16, enabled=AMP['on']):
            res = self._forward(x, comp_drop, regions, pixels, feat, xs)
        if isinstance(res, tuple):
            return tuple(r if not torch.is_tensor(r) else r.float() for r in res)
        return res.float()

    def _forward(self, x, comp_drop, regions, pixels, feat, xs):
        H, W = x.shape[-2:]
        ph, pw = H // 14, W // 14
        fused, fv, fa = self._encode(x)
        if comp_drop:
            fused = self._comp_drop(fused)
        out, p1 = head_forward(self.head, fused, ph, pw)
        out = F.interpolate(out, (ph * 14, pw * 14), mode='bilinear', align_corners=True)
        if regions is None and not feat and not xs:
            return out
        h4, w4 = -(-H // 4), -(-W // 4)
        f4 = F.interpolate(p1, (h4, w4), mode='bilinear', align_corners=True)
        res = [out]
        if regions is not None:
            res.append(self._embed(f4, regions, pixels))
        res.append(f4)
        if xs:
            res.append(self._xs_out(x, fv, fa, ph, pw, (h4, w4), xs == 'keys'))
        return tuple(res)

    def _embed(self, feat, regions, pixels):
        z = region_pool(feat, regions[0], regions[1])
        if pixels is not None and pixels[0].numel():
            b, y, xx = pixels
            h, w = feat.shape[-2:]
            z = torch.cat([z, feat.permute(0, 2, 3, 1)[b, y.clamp(max=h - 1), xx.clamp(max=w - 1)].float()])
        return F.normalize(self.proj(z.float()), dim=1)

    def _xs_out(self, x, fv, fa, ph, pw, size4, keys):
        tok = lambda t: t.permute(0, 2, 1).reshape(t.shape[0], t.shape[-1], ph, pw)  # noqa: E731
        o = {'zv': self.xs_head(tok(fv[-1])), 'za': self.xs_head(tok(fa[-1])), 'valid': x[:, 6:7]}
        if self.xs_mode == 'jepa':
            o['pv'], o['pa'] = self.xs_pred(o['zv']), self.xs_pred(o['za'])
        if keys:  # each sensor alone through the same DPT head: cross-sensor class keys
            o['fv'] = F.interpolate(head_forward(self.head, fv, ph, pw)[1], size4, mode='bilinear', align_corners=True)
            o['fa'] = F.interpolate(head_forward(self.head, fa, ph, pw)[1], size4, mode='bilinear', align_corners=True)
        return o

    @torch.no_grad()
    def embed_regions(self, feat, regions):
        return F.normalize(self.proj(region_pool(feat, regions[0], regions[1]).float()), dim=1)
