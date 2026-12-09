"""DIV2K-Val x8 test set: 1024x1024 GT and 128x128 LR (Real-ESRGAN first-order degradation, InvSR testing setting).

python prepare_div2k.py --hr /path/DIV2K_valid_HR --out ../data/DIV2K_x8
GT = centre 1024 crop of each HR image (bicubic enlarge first if its short side < 1024), no sharpening.
LR = degradation of the GT, per-image seed 12345 + 5000 + id.
"""
import argparse
import random
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

from degradation import Degrader

p = argparse.ArgumentParser()
p.add_argument('--hr', required=True, help='folder with the DIV2K HR images (0801.png ... 0900.png)')
p.add_argument('--out', required=True)
p.add_argument('--size', type=int, default=1024)
p.add_argument('--lr_size', type=int, default=128)
a = p.parse_args()

torch.set_num_threads(1)          # bit-stable on CPU
cfg = OmegaConf.load(Path(__file__).with_name('degradation_testing_realesrgan.yaml'))
deg = Degrader(OmegaConf.to_container(cfg.opts), OmegaConf.to_container(cfg.degradation), a.lr_size)
out = Path(a.out)
(out / 'GT').mkdir(parents=True, exist_ok=True)
(out / 'LR').mkdir(parents=True, exist_ok=True)
for f in sorted(Path(a.hr).glob('*.png')):
    im = Image.open(f).convert('RGB')
    w, h = im.size
    if min(w, h) < a.size:        # enlarge so that the short side is exactly `size`
        r = a.size / min(w, h)
        im = im.resize((a.size if w <= h else max(a.size, round(w * r)),
                        a.size if h <= w else max(a.size, round(h * r))), Image.BICUBIC)
        w, h = im.size
    left, top = (w - a.size) // 2, (h - a.size) // 2
    gt = np.asarray(im)[top:top + a.size, left:left + a.size]
    seed = 12345 + 5000 + int(f.stem)
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    lq = deg(torch.from_numpy(np.ascontiguousarray(gt)).permute(2, 0, 1)[None].float() / 255.)
    Image.fromarray(gt).save(out / 'GT' / f.name)
    Image.fromarray((lq[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()).save(out / 'LR' / f.name)
    print(f.name, flush=True)
