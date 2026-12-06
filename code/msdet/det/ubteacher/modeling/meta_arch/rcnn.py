# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import torch
from detectron2.modeling.meta_arch.build import META_ARCH_REGISTRY
from detectron2.modeling.meta_arch.rcnn import GeneralizedRCNN


def _tile_gather(x, perm, nt, ng):
    """Reorder nt x nt tiles across groups of ng images: out[g, i, tile] = x[g, perm[g, i, tile], tile].
    x [B, C, H, W] with H, W divisible by nt; perm [B // ng, ng, nt, nt]."""
    b, c, h, w = x.shape
    idx = perm.view(b // ng, ng, 1, nt, nt)
    idx = idx.repeat_interleave(c, 2).repeat_interleave(h // nt, 3).repeat_interleave(w // nt, 4)
    return torch.gather(x.view(b // ng, ng, c, h, w), 1, idx).view(b, c, h, w)


def mix_unmix_features(backbone, images, nt, ng, generator=None):
    """MUM (Kim et al., CVPR 2022, github.com/JongMokKim/mix-unmix): mix image tiles across
    groups of ng images, run the backbone, then put every feature tile back in its own image."""
    b, _, h, w = images.shape
    perm = torch.argsort(torch.rand(b // ng, ng, nt, nt, generator=generator), dim=1).to(images.device)
    inv = torch.argsort(perm, dim=1)
    feats = backbone(_tile_gather(images, perm, nt, ng))
    out = {}
    for name, f in feats.items():
        fh, fw = f.shape[-2:]
        th, tw = max(fh // nt * nt, nt), max(fw // nt * nt, nt)
        g = f if (th, tw) == (fh, fw) else torch.nn.functional.interpolate(f, size=(th, tw), mode="bilinear")
        g = _tile_gather(g, inv, nt, ng)
        out[name] = g if (th, tw) == (fh, fw) else torch.nn.functional.interpolate(g, size=(fh, fw), mode="bilinear")
    return out


@META_ARCH_REGISTRY.register()
class TwoStagePseudoLabGeneralizedRCNN(GeneralizedRCNN):
    def forward(
        self, batched_inputs, branch="supervised", given_proposals=None, val_mode=False,
        nt=4, ng=4,
    ):
        if branch == "embed":
            # PLGJCL (added): batched_inputs is a tensor of normalised patches [P, 3, s, s].
            # Encoder f = the ResNet bottom-up of the FPN backbone; h = self.plg_proj.
            feats = self.backbone.bottom_up(batched_inputs)["res5"]
            z = self.plg_proj(feats.float().mean((2, 3)))
            return torch.nn.functional.normalize(z, dim=1)

        if (not self.training) and (not val_mode):
            return self.inference(batched_inputs)

        images = self.preprocess_image(batched_inputs)

        if "instances" in batched_inputs[0]:
            gt_instances = [x["instances"].to(self.device) for x in batched_inputs]
        else:
            gt_instances = None

        if branch == "supervised_mix_unmix" and len(batched_inputs) % ng == 0:
            # MUM, ported: student on pseudo-labeled strong views
            features = mix_unmix_features(self.backbone, images.tensor, nt, ng)
        else:
            features = self.backbone(images.tensor)

        if branch in ("supervised", "supervised_mix_unmix"):
            # Region proposal network
            proposals_rpn, proposal_losses = self.proposal_generator(
                images, features, gt_instances
            )

            # # roi_head lower branch
            _, detector_losses = self.roi_heads(
                images, features, proposals_rpn, gt_instances, branch=branch
            )

            losses = {}
            losses.update(detector_losses)
            losses.update(proposal_losses)
            return losses, [], [], None

        elif branch == "unsup_data_weak":
            # Region proposal network
            proposals_rpn, _ = self.proposal_generator(
                images, features, None, compute_loss=False
            )

            # roi_head lower branch (keep this for further production)  # notice that we do not use any target in ROI head to do inference !
            proposals_roih, ROI_predictions = self.roi_heads(
                images,
                features,
                proposals_rpn,
                targets=None,
                compute_loss=False,
                branch=branch,
            )

            return {}, proposals_rpn, proposals_roih, ROI_predictions

        elif branch == "val_loss":

            # Region proposal network
            proposals_rpn, proposal_losses = self.proposal_generator(
                images, features, gt_instances, compute_val_loss=True
            )

            # roi_head lower branch
            _, detector_losses = self.roi_heads(
                images,
                features,
                proposals_rpn,
                gt_instances,
                branch=branch,
                compute_val_loss=True,
            )

            losses = {}
            losses.update(detector_losses)
            losses.update(proposal_losses)
            return losses, [], [], None

    # def inference(self, batched_inputs, detected_instances=None, do_postprocess=True):
    #     assert not self.training

    #     images = self.preprocess_image(batched_inputs)
    #     features = self.backbone(images.tensor)

    #     if detected_instances is None:
    #         if self.proposal_generator:
    #             proposals, _ = self.proposal_generator(images, features, None)
    #         else:
    #             assert "proposals" in batched_inputs[0]
    #             proposals = [x["proposals"].to(self.device) for x in batched_inputs]

    #         results, _ = self.roi_heads(images, features, proposals, None)
    #     else:
    #         detected_instances = [x.to(self.device) for x in detected_instances]
    #         results = self.roi_heads.forward_with_given_boxes(
    #             features, detected_instances
    #         )

    #     if do_postprocess:
    #         return GeneralizedRCNN._postprocess(
    #             results, batched_inputs, images.image_sizes
    #         )
    #     else:
    #         return results
