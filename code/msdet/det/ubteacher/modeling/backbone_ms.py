"""Two-sensor ResNet-FPN backbone (added for M3FD).

The input has 6 channels: visible (3) and second sensor (3).  ONE ResNet (shared weights, the ImageNet
R-50 of Unbiased Teacher) encodes each sensor; at every stage the two feature maps are fused by a 1x1
convolution initialised to their average; the FPN is unchanged.  This is the detection counterpart of the
two-stream DeepLabV3+ used for FMB.  The res5 maps of both sensors of the last forward are kept in
`bottom_up.last` for the cross-sensor term (PLGJCL.XS).
"""
import torch
from torch import nn

from detectron2.layers import ShapeSpec
from detectron2.modeling.backbone import BACKBONE_REGISTRY
from detectron2.modeling.backbone.fpn import FPN, LastLevelMaxPool
from detectron2.modeling.backbone.resnet import ResNet, build_resnet_backbone


class TwoSensorResNet(ResNet):
    """A detectron2 ResNet whose forward encodes both sensors (one batched pass) and fuses them.
    Built from an existing ResNet so that parameter names match the pretrained checkpoint."""

    @classmethod
    def convert(cls, net: ResNet):
        net.__class__ = cls
        net.fuse = nn.ModuleDict()
        for name, spec in net.output_shape().items():
            c = spec.channels
            conv = nn.Conv2d(2 * c, c, 1, bias=False)
            with torch.no_grad():
                eye = torch.eye(c).view(c, c, 1, 1) * 0.5
                conv.weight.copy_(torch.cat([eye, eye], 1))
            net.fuse[name] = conv
        net.keep_last = False
        net.last = None
        return net

    def forward(self, x):
        n = x.shape[0]
        both = ResNet.forward(self, torch.cat([x[:, :3], x[:, 3:6]], 0))
        if self.keep_last:
            self.last = (both["res5"][:n], both["res5"][n:])
        return {k: self.fuse[k](torch.cat([v[:n], v[n:]], 1)) for k, v in both.items()}


@BACKBONE_REGISTRY.register()
def build_two_sensor_resnet_fpn_backbone(cfg, input_shape: ShapeSpec):
    bottom_up = TwoSensorResNet.convert(build_resnet_backbone(cfg, ShapeSpec(channels=3)))
    return FPN(
        bottom_up=bottom_up,
        in_features=cfg.MODEL.FPN.IN_FEATURES,
        out_channels=cfg.MODEL.FPN.OUT_CHANNELS,
        norm=cfg.MODEL.FPN.NORM,
        top_block=LastLevelMaxPool(),
        fuse_type=cfg.MODEL.FPN.FUSE_TYPE,
    )
