"""Real-ESRGAN degradation (testing setting of InvSR) with a fixed square LR size.

Adapted from ResShift basicsr/data/realesrgan_dataset.py (RealESRGANDataset kernel sampling + degrade_fun); the only
change is that the LR size is an explicit lr_size (128) instead of H // sf. Random draws happen in the same order.
"""
import math
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as _tvf

sys.modules.setdefault('torchvision.transforms.functional_tensor', _tvf)   # basicsr import on new torchvision
from basicsr.data.degradations import (circular_lowpass_kernel, random_add_gaussian_noise_pt,  # noqa: E402
                                       random_add_poisson_noise_pt, random_mixed_kernels)
from basicsr.utils import DiffJPEG                     # noqa: E402
from basicsr.utils.img_process_util import filter2D   # noqa: E402


def _kernel(o, size_key, prefix):
    size = random.choice(list(range(3, o[size_key], 2)))
    if np.random.uniform() < o['sinc_prob' + prefix]:
        omega = np.random.uniform(np.pi / 3, np.pi) if size < 13 else np.random.uniform(np.pi / 5, np.pi)
        k = circular_lowpass_kernel(omega, size, pad_to=False)
    else:
        k = random_mixed_kernels(o['kernel_list' + prefix], o['kernel_prob' + prefix], size,
                                 o['blur_sigma' + prefix], o['blur_sigma' + prefix], [-math.pi, math.pi],
                                 o['betag_range' + prefix], o['betap_range' + prefix], noise_range=None)
    pad = (o[size_key] - size) // 2
    return torch.FloatTensor(np.pad(k, ((pad, pad), (pad, pad))))


class Degrader:
    def __init__(self, opts, deg, lr_size=128):
        self.o, self.d, self.lr = opts, deg, lr_size
        self.jpeg = DiffJPEG(differentiable=False)

    def _resize(self, out, prob, rng, size=None):
        kind = random.choices(['up', 'down', 'keep'], prob)[0]
        scale = random.uniform(1, rng[1]) if kind == 'up' else random.uniform(rng[0], 1) if kind == 'down' else 1
        mode = random.choice(['area', 'bilinear', 'bicubic'])
        if size is None:
            return F.interpolate(out, scale_factor=scale, mode=mode)
        return F.interpolate(out, size=(int(size * scale), int(size * scale)), mode=mode)

    def _noise(self, out, sfx):
        d = self.d
        if random.random() < d['gaussian_noise_prob' + sfx]:
            return random_add_gaussian_noise_pt(out, sigma_range=d['noise_range' + sfx], clip=True, rounds=False,
                                                gray_prob=d['gray_noise_prob' + sfx])
        return random_add_poisson_noise_pt(out, scale_range=d['poisson_scale_range' + sfx],
                                           gray_prob=d['gray_noise_prob' + sfx], clip=True, rounds=False)

    @torch.no_grad()
    def __call__(self, gt):
        """gt: (1, 3, H, W) float in [0, 1] -> LR (1, 3, lr_size, lr_size)."""
        o, d, L = self.o, self.d, self.lr
        k1, k2 = _kernel(o, 'blur_kernel_size', ''), _kernel(o, 'blur_kernel_size2', '2')
        sinc = torch.zeros(o['blur_kernel_size2'], o['blur_kernel_size2'])
        sinc[o['blur_kernel_size2'] // 2, o['blur_kernel_size2'] // 2] = 1
        if np.random.uniform() < o['final_sinc_prob']:
            size = random.choice(list(range(3, o['blur_kernel_size2'], 2)))
            sinc = torch.FloatTensor(circular_lowpass_kernel(np.random.uniform(np.pi / 3, np.pi), size,
                                                             pad_to=o['blur_kernel_size2']))
        # first order: blur, resize, noise, JPEG
        out = self._resize(filter2D(gt, k1), d['resize_prob'], d['resize_range'])
        out = self._noise(out, '')
        out = self.jpeg(out.clamp(0, 1), quality=out.new_zeros(1).uniform_(*d['jpeg_range']))
        # second order (probability 0 in the testing setting, kept so the random draws match)
        if random.random() < d['second_order_prob']:
            if random.random() < d['second_blur_prob']:
                out = filter2D(out, k2)
            out = self._noise(self._resize(out, d['resize_prob2'], d['resize_range2'], L), '2')
        # final: resize to lr_size + sinc filter and JPEG, in random order
        if random.random() < 0.5:
            out = filter2D(F.interpolate(out, size=(L, L), mode=random.choice(['area', 'bilinear', 'bicubic'])), sinc)
            out = self.jpeg(out.clamp(0, 1), quality=out.new_zeros(1).uniform_(*d['jpeg_range2']))
        else:
            out = self.jpeg(out.clamp(0, 1), quality=out.new_zeros(1).uniform_(*d['jpeg_range2']))
            out = filter2D(F.interpolate(out, size=(L, L), mode=random.choice(['area', 'bilinear', 'bicubic'])), sinc)
        return (out * 255.0).round().clamp(0, 255) / 255.
