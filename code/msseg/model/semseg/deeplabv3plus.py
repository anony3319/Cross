import model.backbone.resnet as resnet
from model.backbone.xception import xception

import torch
from torch import nn
import torch.nn.functional as F

AMP = {'on': False}  # bf16 autocast for every forward (set from cfg['amp'] by the training script)


def to_float(x):
    """Cast forward outputs back to float32 (losses and PLGJCL statistics stay in full precision)."""
    if torch.is_tensor(x):
        return x.float() if x.is_floating_point() else x
    if isinstance(x, (tuple, list)):
        return type(x)(to_float(v) for v in x)
    if isinstance(x, dict):
        return {k: to_float(v) for k, v in x.items()}
    return x


class DeepLabV3Plus(nn.Module):
    def __init__(self, cfg):
        super(DeepLabV3Plus, self).__init__()

        if 'resnet' in cfg['backbone']:
            self.backbone = resnet.__dict__[cfg['backbone']](pretrained=True, 
                                                             replace_stride_with_dilation=cfg['replace_stride_with_dilation'])
        else:
            assert cfg['backbone'] == 'xception'
            self.backbone = xception(pretrained=True)

        low_channels = 256
        high_channels = 2048
        if cfg.get('streams'):  # multi-sensor input (7-channel tensors from dataset/ms.py)
            self.backbone = StreamBackbone(self.backbone, cfg['streams'], low_channels, high_channels)

        self.head = ASPPModule(high_channels, cfg['dilations'])

        self.reduce = nn.Sequential(nn.Conv2d(low_channels, 48, 1, bias=False),
                                    nn.BatchNorm2d(48),
                                    nn.ReLU(True))

        self.fuse = nn.Sequential(nn.Conv2d(high_channels // 8 + 48, 256, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(256),
                                  nn.ReLU(True),
                                  nn.Conv2d(256, 256, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(256),
                                  nn.ReLU(True))

        self.classifier = nn.Conv2d(256, cfg['nclass'], 1, bias=True)

    def forward(self, x, need_fp=False):
        with torch.autocast('cuda' if x.is_cuda else 'cpu', dtype=torch.bfloat16, enabled=AMP['on']):
            return to_float(self._forward(x, need_fp))

    def _forward(self, x, need_fp=False):
        h, w = x.shape[-2:]

        feats = self.backbone.base_forward(x)
        c1, c4 = feats[0], feats[-1]

        if need_fp:
            outs = self._decode(torch.cat((c1, nn.Dropout2d(0.5)(c1))),
                                torch.cat((c4, nn.Dropout2d(0.5)(c4))))
            outs = F.interpolate(outs, size=(h, w), mode="bilinear", align_corners=True)
            out, out_fp = outs.chunk(2)

            return out, out_fp

        out = self._decode(c1, c4)
        out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=True)

        return out

    def _decode(self, c1, c4):
        c4 = self.head(c4)
        c4 = F.interpolate(c4, size=c1.shape[-2:], mode="bilinear", align_corners=True)

        c1 = self.reduce(c1)

        feature = torch.cat([c1, c4], dim=1)
        feature = self.fuse(feature)

        out = self.classifier(feature)

        return out


class StreamBackbone(nn.Module):
    """Multi-sensor wrapper around the (ImageNet-pretrained) ResNet.
    Input: 7 channels = visible (0-2), second sensor (3-5), second-sensor validity (6).
      streams='rgb' : visible only            streams='aux' : second sensor only
      streams='two' : both sensors pass through the SAME (shared-weight) ResNet; the low-level (c1) and
                      high-level (c4) features are fused by a 1x1 convolution initialised to the average
                      of the two sensors, so training starts from the pretrained features.
    The per-sensor features of the last forward are kept in self.last (used by cross-sensor PLGJCL)."""

    def __init__(self, net, streams, low_ch, high_ch):
        super().__init__()
        assert streams in ('rgb', 'aux', 'two'), streams
        self.net, self.streams, self.last = net, streams, None
        if streams == 'two':
            self.fuse_low = nn.Conv2d(2 * low_ch, low_ch, 1, bias=False)
            self.fuse_high = nn.Conv2d(2 * high_ch, high_ch, 1, bias=False)
            for conv, ch in ((self.fuse_low, low_ch), (self.fuse_high, high_ch)):
                eye = torch.eye(ch)[:, :, None, None] * 0.5
                conv.weight.data.copy_(torch.cat([eye, eye], 1))

    def base_forward(self, x):
        if x.shape[1] == 3:  # plain 3-channel input
            return self.net.base_forward(x)
        vis, aux, valid = x[:, :3], x[:, 3:6], x[:, 6:7]
        if self.streams == 'rgb':
            return self.net.base_forward(vis)
        if self.streams == 'aux':
            return self.net.base_forward(aux)
        b = x.shape[0]
        f = self.net.base_forward(torch.cat([vis, aux]))
        c1v, c1a = f[0][:b], f[0][b:]
        c4v, c4a = f[-1][:b], f[-1][b:]
        self.last = {'c1v': c1v, 'c4v': c4v, 'c1a': c1a, 'c4a': c4a, 'valid': valid}
        c1 = self.fuse_low(torch.cat([c1v, c1a], 1))
        c4 = self.fuse_high(torch.cat([c4v, c4a], 1))
        return [c1, c4]


def ASPPConv(in_channels, out_channels, atrous_rate):
    block = nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=atrous_rate,
                                    dilation=atrous_rate, bias=False),
                          nn.BatchNorm2d(out_channels),
                          nn.ReLU(True))
    return block


class ASPPPooling(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ASPPPooling, self).__init__()
        self.gap = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                 nn.Conv2d(in_channels, out_channels, 1, bias=False),
                                 nn.BatchNorm2d(out_channels),
                                 nn.ReLU(True))

    def forward(self, x):
        h, w = x.shape[-2:]
        pool = self.gap(x)
        return F.interpolate(pool, (h, w), mode="bilinear", align_corners=True)


class ASPPModule(nn.Module):
    def __init__(self, in_channels, atrous_rates):
        super(ASPPModule, self).__init__()
        out_channels = in_channels // 8
        rate1, rate2, rate3 = atrous_rates

        self.b0 = nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, bias=False),
                                nn.BatchNorm2d(out_channels),
                                nn.ReLU(True))
        self.b1 = ASPPConv(in_channels, out_channels, rate1)
        self.b2 = ASPPConv(in_channels, out_channels, rate2)
        self.b3 = ASPPConv(in_channels, out_channels, rate3)
        self.b4 = ASPPPooling(in_channels, out_channels)

        self.project = nn.Sequential(nn.Conv2d(5 * out_channels, out_channels, 1, bias=False),
                                     nn.BatchNorm2d(out_channels),
                                     nn.ReLU(True))

    def forward(self, x):
        feat0 = self.b0(x)
        feat1 = self.b1(x)
        feat2 = self.b2(x)
        feat3 = self.b3(x)
        feat4 = self.b4(x)
        y = torch.cat((feat0, feat1, feat2, feat3, feat4), 1)
        return self.project(y)
