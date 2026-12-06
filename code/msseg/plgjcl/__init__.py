"""Class-level contrast guided by pseudo-labels (training-only term of CroSS).


Modules
-------
queues      class-specific key queues E_c
loss        Pseudo Label Guided Joint Contrastive Loss
hnm         hard negative mining in embedding space
thresholds  stochastic-approximation patch qualification thresholds
patches     class-wise patch extraction for segmentation
            and box patches for detection
augment     GPU augmentations used to build key views of a patch (as in JCL)
head        projection head h and masked average pooling
regions     class-wise windows on the decoder feature map (v2, feature-level masking);
            v3: several window sizes, hard query selection, pixel-level queries
ema         mean-teacher / momentum-encoder update (Eqs. 6-8)
dist        small distributed helpers (variable-length all-gather)
"""

from .queues import ClassQueues
from .loss import plgjcl_loss, PLGJCLCriterion, sigmoid_rampup, silhouette_cos, gaussian_class_scores
from .regions import (window_regions, multiscale_regions, hard_cap, pixel_queries, mask_regions,
                      select_regions, cat_regions, UnreliableQueue)
from .hnm import mine_hard_negative_stats
from .thresholds import SAThresholds
from .patches import extract_seg_patches, extract_box_patches, cap_patches_balanced
from .augment import make_key_views
from .head import ProjectionHead, masked_avg_pool
from .ema import ema_update, bn_stats_frozen

__all__ = [
    "ClassQueues",
    "plgjcl_loss",
    "PLGJCLCriterion",
    "sigmoid_rampup",
    "silhouette_cos",
    "gaussian_class_scores",
    "window_regions",
    "multiscale_regions",
    "hard_cap",
    "pixel_queries",
    "mask_regions",
    "select_regions",
    "cat_regions",
    "UnreliableQueue",
    "mine_hard_negative_stats",
    "SAThresholds",
    "extract_seg_patches",
    "extract_box_patches",
    "cap_patches_balanced",
    "make_key_views",
    "ProjectionHead",
    "masked_avg_pool",
    "ema_update",
    "bn_stats_frozen",
]
