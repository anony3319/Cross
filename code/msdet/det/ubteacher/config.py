# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
from detectron2.config import CfgNode as CN


def add_ubteacher_config(cfg):
    """
    Add config for semisupnet.
    """
    _C = cfg
    _C.TEST.VAL_LOSS = True

    _C.MODEL.RPN.UNSUP_LOSS_WEIGHT = 1.0
    _C.MODEL.RPN.LOSS = "CrossEntropy"
    _C.MODEL.ROI_HEADS.LOSS = "CrossEntropy"

    _C.SOLVER.IMG_PER_BATCH_LABEL = 1
    _C.SOLVER.IMG_PER_BATCH_UNLABEL = 1
    _C.SOLVER.FACTOR_LIST = (1,)

    _C.DATASETS.TRAIN_LABEL = ("coco_2017_train",)
    _C.DATASETS.TRAIN_UNLABEL = ("coco_2017_train",)
    _C.DATASETS.CROSS_DATASET = False
    _C.TEST.EVALUATOR = "COCOeval"

    _C.SEMISUPNET = CN()

    # Output dimension of the MLP projector after `res5` block
    _C.SEMISUPNET.MLP_DIM = 128

    # Semi-supervised training
    _C.SEMISUPNET.Trainer = "ubteacher"
    _C.SEMISUPNET.BBOX_THRESHOLD = 0.7
    _C.SEMISUPNET.PSEUDO_BBOX_SAMPLE = "thresholding"
    _C.SEMISUPNET.TEACHER_UPDATE_ITER = 1
    _C.SEMISUPNET.BURN_UP_STEP = 12000
    _C.SEMISUPNET.EMA_KEEP_RATE = 0.0
    _C.SEMISUPNET.UNSUP_LOSS_WEIGHT = 4.0
    _C.SEMISUPNET.SUP_LOSS_WEIGHT = 0.5
    _C.SEMISUPNET.LOSS_WEIGHT_TYPE = "standard"

    # dataloader
    # supervision level
    _C.DATALOADER.SUP_PERCENT = 100.0  # 5 = 5% dataset as labeled set
    _C.DATALOADER.RANDOM_DATA_SEED = 0  # random seed to read data
    _C.DATALOADER.RANDOM_DATA_SEED_PATH = "dataseed/COCO_supervision.txt"

    _C.EMAMODEL = CN()
    _C.EMAMODEL.SUP_CONSIST = True

    # MUM mix/unmix of unlabeled strong views (Kim et al. CVPR 2022), ported
    _C.SEMISUPNET.MIX_UNMIX = False
    _C.SEMISUPNET.NT = 4              # tiles per side
    _C.SEMISUPNET.NG = 4              # images per mixing group (micro-batch must be divisible)
    _C.SEMISUPNET.DYNAMIC_EMA = 0     # MUM: EMA keep rate ramps linearly 0.5 -> EMA_KEEP_RATE over this many iters

    # gradient accumulation (added): effective batch = IMG_PER_BATCH_* x ACCUM_STEPS per optimizer
    # step, so a 40 GB card can keep Unbiased Teacher's 8 + 8 batch, LR and schedule
    _C.SOLVER.ACCUM_STEPS = 1
    _C.SOLVER.SPIKE_CLIP_NORM = 0.0   # > 0: scale back steps whose gradient norm exceeds it (spike guard; off = upstream)

    # ---- PLGJCL: class-level contrast guided by pseudo-labels
    _C.PLGJCL = CN()
    _C.PLGJCL.ENABLED = True
    _C.PLGJCL.WEIGHT = 0.5            # loss weight  [FSCE, CVPR 2021: contrastive proposal loss weight 0.5]
    _C.PLGJCL.TAU = 0.2               # [FSCE ablation: 0.2 beats 0.07 and 0.5 for box-level contrast; also JCL]
    _C.PLGJCL.LAMBDA_MAX = 2.0        # [JCL] ramped linearly over training
    _C.PLGJCL.PSI = -1.0              # <= 0 -> queue length
    _C.PLGJCL.PROJ_DIM = 128          # [JCL, FSCE]
    _C.PLGJCL.PROJ_HIDDEN = 2048
    _C.PLGJCL.QUEUE_LEN = 512
    _C.PLGJCL.MIN_QUEUE = 16
    _C.PLGJCL.PATCH_SIZE = 128
    _C.PLGJCL.MAX_PATCHES = 64        # per GPU per step, class-balanced
    _C.PLGJCL.N_KEY_VIEWS = 2
    _C.PLGJCL.KEY_EMA_DURING_BURNIN = 0.999  # key encoder = EMA of the student during warm-up
    _C.PLGJCL.SA_ENABLED = True       # stochastic-approximation threshold on box area / image area
    _C.PLGJCL.SA_TARGET = 0.8         # Lambda
    _C.PLGJCL.SA_A0 = 0.1
    _C.PLGJCL.SA_POWER = 0.6
    _C.PLGJCL.HNM_ENABLED = True
    _C.PLGJCL.HNM_R = 3
    _C.PLGJCL.HNM_SHRINK = "oas"      # Oracle Approximating Shrinkage, or a fixed float as a string
    _C.PLGJCL.HNM_MIN_SURVIVORS = 8
    _C.PLGJCL.HNM_DISCARD = "auto"     # auto | strict (strict rule only) | off
    _C.PLGJCL.RAMPUP_ITERS = 2000     # sigmoid ramp of WEIGHT (Laine & Aila 2017, Mean Teacher)
    _C.PLGJCL.SEED = 0
    # PLGJCL-clean and weight control (added for AODRaw; all off by default = previous behaviour)
    _C.PLGJCL.CLEAN = False           # contrast ground-truth boxes only: no pseudo-box patches as queries or keys
    _C.PLGJCL.FADE_END = 0.0          # > 0: weight fades (cosine) to 0 at this fraction of MAX_ITER
    _C.PLGJCL.WEIGHT_RATIO = 0.0      # > 0: cap the PLGJCL loss at this fraction of the detection losses
    # ---- multi-sensor (visible + second sensor), added for M3FD
    _C.INPUT.TWO_SENSOR = False       # True: read "aux_file_name" too; the model sees 6 channels (visible, aux)
    _C.PLGJCL.XS = CN()               # cross-sensor term on aligned res5 cells (as in the FMB segmentation runs)
    _C.PLGJCL.XS.ENABLED = False
    _C.PLGJCL.XS.MODE = "jepa"        # jepa | contrastive
    _C.PLGJCL.XS.WEIGHT = 0.5
    _C.PLGJCL.XS.TAU = 0.2
    _C.PLGJCL.XS.CELLS_PER_IMAGE = 64
    _C.PLGJCL.XS.DIM = 128
    _C.PLGJCL.XS.HIDDEN = 512
    _C.PLGJCL.XS.VAR_WEIGHT = 1.0
    _C.PLGJCL.XS.RAMPUP_ITERS = 1000  # sigmoid ramp after the burn-in
    _C.PLGJCL.XS.WEIGHT_RATIO = 0.0   # > 0 (v2): cap the cross-sensor loss at this fraction of the detection losses
    # ---- PLGJCL v2 (added): both components at detection granularity (plgjcl/det_v2.py)
    _C.PLGJCL.V2 = CN()
    _C.PLGJCL.V2.ENABLED = False
    _C.PLGJCL.V2.PSEUDO = False       # variant 'pseudo': confident pseudo-boxes also feed the class term
    _C.PLGJCL.V2.XS_STAGE_WEIGHTS = (1.0, 1.0, 1.0)  # cross-sensor term on C3, C4, C5; (0, 0, 1) = C5 only (FMB: res5)
    _C.PLGJCL.V2.SA = False           # class-wise self-adaptive size thresholds on the object class term
    _C.PLGJCL.V2.KEY_VIEWS = 1        # 2: each class key averages the teacher embedding of the weak and strong view
    _C.PLGJCL.V2.SCALE_BUCKETS = 1    # > 1: separate class queues per object scale (FPN level: P2 small, ..., capped)
    _C.PLGJCL.V2.DETACH_HEAD = False  # True: the class term does not update the box head (shared with box regression)
