# M3FD (visible + infrared, 6 classes) semi-supervised detection with MixPL, Faster R-CNN R50-FPN (added).
# The official MixPL Faster R-CNN config (projects/MixPL/configs/mixpl_faster-rcnn_r50-caffe_fpn_180k_coco-s1-p10.py
# + mixpl_coco_detection.py), changed only where M3FD / one GPU / two sensors require it:
#   * two-sensor backbone (one shared MSRA caffe ResNet-50, stage-wise 1x1 fusion initialised to the average) and
#     6-channel data preprocessing; every augmentation applied identically to both sensors (PerSensor);
#   * image scales for M3FD's 1024x768 images: test at 640 short side (as the Unbiased Teacher M3FD runs), training
#     scale jitter with MixPL's relative range (short side 0.5x-1.5x of the test size; COCO: 400-1200 vs 800);
#   * one GPU: 2 labelled + 8 unlabelled images per iteration (MixPL's 1:4 ratio), SGD lr 0.01 constant (MixPL);
#   * datasets, iterations, PLGJCL switches: set by train_m3fd.py.
# semi_train_cfg is MixPL's (mixup, mosaic 400-800, erasing, cache 8, threshold 0.7, unsup weight 2, EMA hook).
_base_ = ['../../../configs/_base_/models/faster-rcnn_r50_fpn.py', '../../../configs/_base_/default_runtime.py']

custom_imports = dict(imports=['projects.MixPL.mixpl', 'projects.MSMixPL.msmixpl'], allow_failed_imports=False)

MEAN6 = [103.530, 116.280, 123.675, 103.530, 116.280, 123.675]   # visible BGR, infrared BGR (caffe)
STD6 = [1.0] * 6

detector = _base_.model
detector.data_preprocessor = dict(type='TwoSensorDetDataPreprocessor', mean=MEAN6, std=STD6, bgr_to_rgb=False,
                                  pad_size_divisor=32)
detector.backbone = dict(
    type='TwoSensorResNet', depth=50, num_stages=4, out_indices=(0, 1, 2, 3), frozen_stages=1,
    norm_cfg=dict(type='BN', requires_grad=False), norm_eval=True, style='caffe',
    init_cfg=dict(type='Pretrained', checkpoint='RESNET50_MSRA'))
detector.roi_head.bbox_head.num_classes = 6

model = dict(
    _delete_=True,
    type='MSMixPL',
    detector=detector,
    data_preprocessor=dict(type='MultiBranchDataPreprocessor', data_preprocessor=detector['data_preprocessor']),
    semi_train_cfg=dict(
        compile=True, least_num=1, cache_size=8, mixup=True, mosaic=True,
        mosaic_shape=[(400, 400), (800, 800)], mosaic_weight=0.5,
        erase=True, erase_patches=(1, 20), erase_ratio=(0, 0.1), erase_thr=0.7,
        cls_pseudo_thr=0.7, freeze_teacher=True, sup_weight=1.0, unsup_weight=2.0,
        min_pseudo_bbox_wh=(1e-2, 1e-2),
        # PLGJCL (added).  Settings of the Unbiased Teacher M3FD runs (det/configs/m3fd/m3fd_plgjcl.yaml).
        plg=dict(enabled=False, xs_enabled=False, seed=0, max_iters=20000, burn_iters=4000,
                 weight=0.5, tau=0.2, lambda_max=2.0, proj_dim=128, proj_hidden=2048, queue_len=512, min_queue=16,
                 patch_size=128, max_patches=64, n_key_views=2, sa_target=0.8, sa_a0=0.1, sa_power=0.6,
                 hnm=True, hnm_r=3, hnm_shrink='oas', hnm_min_survivors=8, hnm_discard='auto',
                 rampup=1000, fade_end=1.0, weight_ratio=0.2,
                 xs_weight=0.5, xs_tau=0.2, xs_cells=64, xs_dim=128, xs_hidden=512, xs_var_weight=1.0,
                 xs_rampup=1000)),
    semi_test_cfg=dict(predict_on='teacher'))

color_space = [
    [dict(type='ColorTransform')], [dict(type='AutoContrast')], [dict(type='Equalize')], [dict(type='Sharpness')],
    [dict(type='Posterize')], [dict(type='Solarize')], [dict(type='Color')], [dict(type='Contrast')],
    [dict(type='Brightness')],
]
geometric = [
    [dict(type='Rotate')], [dict(type='ShearX')], [dict(type='ShearY')], [dict(type='TranslateX')],
    [dict(type='TranslateY')],
]
scale = [(1066, 320), (1066, 960)]
test_scale = (1066, 640)
branch_field = ['sup', 'unsup_teacher', 'unsup_student']
sup_pipeline = [
    dict(type='LoadTwoSensorImages'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PerSensor', transforms=[
        dict(type='RandomResize', scale=scale, keep_ratio=True),
        dict(type='RandomFlip', prob=0.5),
        dict(type='RandAugment', aug_space=color_space, aug_num=1)]),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
    dict(type='MultiBranch', branch_field=branch_field, sup=dict(type='PackDetInputs'))
]
meta = ('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor', 'flip', 'flip_direction', 'homography_matrix')
weak_pipeline = [
    dict(type='PerSensor', transforms=[
        dict(type='RandomResize', scale=scale, keep_ratio=True),
        dict(type='RandomFlip', prob=0.5)]),
    dict(type='PackDetInputs', meta_keys=meta),
]
strong_pipeline = [
    dict(type='PerSensor', transforms=[
        dict(type='RandomResize', scale=scale, keep_ratio=True),
        dict(type='RandomFlip', prob=0.5),
        dict(type='RandomOrder', transforms=[
            dict(type='RandAugment', aug_space=color_space, aug_num=1),
            dict(type='RandAugment', aug_space=geometric, aug_num=1)])]),
    dict(type='FilterAnnotations', min_gt_bbox_wh=(1e-2, 1e-2)),
    dict(type='PackDetInputs', meta_keys=meta),
]
unsup_pipeline = [
    dict(type='LoadTwoSensorImages'),
    dict(type='LoadAnnotations', with_bbox=True),   # empty: unlabelled images carry no annotations
    dict(type='MultiBranch', branch_field=branch_field, unsup_teacher=weak_pipeline, unsup_student=strong_pipeline),
]
test_pipeline = [
    dict(type='LoadTwoSensorImages'),
    dict(type='PerSensor', transforms=[dict(type='Resize', scale=test_scale, keep_ratio=True)]),
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor')),
]

dataset_type = 'M3FDTwoSensorDataset'
labeled_dataset = dict(type=dataset_type, data_root='', ann_file='LABELED_JSON', data_prefix=dict(img='M3FD_ROOT/'),
                       filter_cfg=dict(filter_empty_gt=True, min_size=32), pipeline=sup_pipeline)
unlabeled_dataset = dict(type=dataset_type, data_root='', ann_file='UNLABELED_JSON', data_prefix=dict(img='M3FD_ROOT/'),
                         filter_cfg=dict(filter_empty_gt=False), drop_annotations=True, pipeline=unsup_pipeline)
train_dataloader = dict(
    batch_size=10, num_workers=6, persistent_workers=True,
    sampler=dict(type='GroupMultiSourceSampler', batch_size=10, source_ratio=[1, 4]),
    dataset=dict(type='ConcatDataset', datasets=[labeled_dataset, unlabeled_dataset]))
val_dataloader = dict(
    batch_size=1, num_workers=2, persistent_workers=True, drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type=dataset_type, data_root='', ann_file='VAL_JSON', data_prefix=dict(img='M3FD_ROOT/'),
                 test_mode=True, pipeline=test_pipeline))
test_dataloader = dict(
    batch_size=1, num_workers=2, persistent_workers=False, drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(type=dataset_type, data_root='', ann_file='TEST_JSON', data_prefix=dict(img='M3FD_ROOT/'),
                 test_mode=True, pipeline=test_pipeline))
val_evaluator = dict(type='CocoMetric', ann_file='VAL_JSON', metric='bbox', format_only=False)
test_evaluator = dict(type='CocoMetric', ann_file='TEST_JSON', metric='bbox', format_only=False)

train_cfg = dict(type='IterBasedTrainLoop', max_iters=20000, val_interval=2000)
val_cfg = dict(type='TeacherStudentValLoop')
test_cfg = dict(type='TestLoop')
param_scheduler = [dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=500)]
optim_wrapper = dict(type='OptimWrapper',  # fp32, as the official MixPL config (fp16 overflowed)
                     optimizer=dict(type='SGD', lr=0.01, momentum=0.9, weight_decay=0.0001),
                     clip_grad=dict(max_norm=20, norm_type=2))
log_processor = dict(by_epoch=False)
default_hooks = dict(
    logger=dict(type='LoggerHook', interval=50),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=1000, max_keep_ckpts=1, save_last=True))
custom_hooks = [dict(type='MeanTeacherHook', momentum=0.0002, gamma=4)]
resume = True
