# Data preparation

| script | dataset | what it does |
|---|---|---|
| `prep_fmb_blocks.py` | FMB | label conversion (0..13, 255 = ignore), validation segments cut from the training sequences like the official test segments, labelled / unlabelled lists per seed (the splits used in the paper) |
| `prep_fmb.py` | FMB | label conversion and a frame-level random split (used only in early development runs listed in LOGS.md) |
| `prep_m3fd.py` | M3FD | XML to COCO conversion, test blocks with guard frames, train / test json |
| `../code/msdet/det/tools/make_m3fd_val.py` | M3FD | validation blocks inside the training part, labelled / unlabelled json per seed (the splits used in the paper) |
| `viz_samples.py` | both | visual check: visible, infrared and labels side by side |

Commands and outputs: README.md, section 3.
