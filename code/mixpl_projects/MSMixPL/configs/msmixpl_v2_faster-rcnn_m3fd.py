# MixPL + PLGJCL v2 on M3FD (see msmixpl/model_v2.py and plgjcl/det_v2.py).  Identical to
# msmixpl_faster-rcnn_m3fd.py (same detector, data, schedule, MixPL settings and PLGJCL weights) except:
#   * the model is MSMixPLv2 and the backbone TwoSensorResNetMS (same weights and output, keeps each stage);
#   * plg.v2 switches on the v2 terms; plg.v2_pseudo selects variant 'pseudo' (set by train_m3fd.py).
_base_ = ['./msmixpl_faster-rcnn_m3fd.py']
model = dict(
    type='MSMixPLv2',
    detector=dict(backbone=dict(type='TwoSensorResNetMS')),
    semi_train_cfg=dict(plg=dict(v2=False, v2_pseudo=False)))
