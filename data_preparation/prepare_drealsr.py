"""DRealSR x8 test set from the official 4x test pairs (Test_x4/test_LR/*_x1.png, Test_x4/test_HR/*_x4.png).

python prepare_drealsr.py --root /path/DRealSR/Test_x4 --out ../data/DRealSR_x8
LR = centre 256x256 crop of the captured LR, bicubic (antialiased) down to 128x128.
GT = the matching 1024x1024 crop of the captured HR (HR = 4 x LR, so the crop is 4x the LR crop), unchanged.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument('--root', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
out = Path(a.out)
(out / 'GT').mkdir(parents=True, exist_ok=True)
(out / 'LR').mkdir(parents=True, exist_ok=True)
for f in sorted(Path(a.root, 'test_LR').glob('*_x1.png')):
    name = f.name.replace('_x1.png', '.png')
    lr = Image.open(f).convert('RGB')
    hr = Image.open(Path(a.root, 'test_HR', f.name.replace('_x1.png', '_x4.png'))).convert('RGB')
    w, h = lr.size
    left, top = w // 2 - 128, h // 2 - 128
    x = torch.from_numpy(np.asarray(lr.crop((left, top, left + 256, top + 256))).copy()).permute(2, 0, 1)[None] / 255.
    x = F.interpolate(x.float(), size=(128, 128), mode='bicubic', align_corners=False, antialias=True)
    Image.fromarray((x.clamp(0, 1) * 255).round()[0].permute(1, 2, 0).byte().numpy()).save(out / 'LR' / name)
    hr.crop((4 * left, 4 * top, 4 * left + 1024, 4 * top + 1024)).save(out / 'GT' / name)
    print(name, flush=True)
