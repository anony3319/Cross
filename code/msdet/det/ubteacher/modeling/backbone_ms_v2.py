"""Two-sensor ResNet-FPN backbone that also keeps each sensor's stage maps C3-C5 (PLGJCL v2, added).
Same weights, same output and same FPN as build_two_sensor_resnet_fpn_backbone."""
import torch

from detectron2.layers import ShapeSpec
from detectron2.modeling.backbone import BACKBONE_REGISTRY
from detectron2.modeling.backbone.fpn import FPN, LastLevelMaxPool
from detectron2.modeling.backbone.resnet import ResNet, build_resnet_backbone

from .backbone_ms import TwoSensorResNet

STAGES = ('res3', 'res4', 'res5')  # trainable stages (res2 is frozen: MODEL.BACKBONE.FREEZE_AT = 2)


class TwoSensorResNetMS(TwoSensorResNet):
    def forward(self, x):
        n = x.shape[0]
        both = ResNet.forward(self, torch.cat([x[:, :3], x[:, 3:6]], 0))
        if self.keep_last:
            self.last = (both["res5"][:n], both["res5"][n:])
        if getattr(self, "keep_all", False):
            self.sensor_stages = [(both[k][:n], both[k][n:]) for k in STAGES]
        return {k: self.fuse[k](torch.cat([v[:n], v[n:]], 1)) for k, v in both.items()}


@BACKBONE_REGISTRY.register()
def build_two_sensor_resnet_fpn_backbone_ms(cfg, input_shape: ShapeSpec):
    bottom_up = TwoSensorResNet.convert(build_resnet_backbone(cfg, ShapeSpec(channels=3)))
    bottom_up.__class__ = TwoSensorResNetMS
    bottom_up.keep_all, bottom_up.sensor_stages = False, None
    return FPN(
        bottom_up=bottom_up,
        in_features=cfg.MODEL.FPN.IN_FEATURES,
        out_channels=cfg.MODEL.FPN.OUT_CHANNELS,
        norm=cfg.MODEL.FPN.NORM,
        top_block=LastLevelMaxPool(),
        fuse_type=cfg.MODEL.FPN.FUSE_TYPE,
    )
