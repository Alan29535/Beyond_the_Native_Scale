"""DiffBIR v2 (non-tiled) + UHFC + OPR at an arbitrary scale, e.g. 128x128 LR -> 1024x1024 (x8).

python run_diffbir.py --lr ../data/DIV2K_x8/LR --out ../results/DiffBIR_DIV2K_x8         # UHFC + OPR (ours)
python run_diffbir.py --lr ... --out ... --eta 0 --opr_k 0                                # plain non-tiled DiffBIR
DiffBIR settings are the official v2 command: BSRNet stage 1, spaced sampler 50 steps, CFG 4, fp32, no captioner.
"""
import argparse
import contextlib
import os
import sys
import types
import typing
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from uhfc_opr import opr, uhfc

ROOT = Path(__file__).resolve().parents[1] / 'DiffBIR'
p = argparse.ArgumentParser()
p.add_argument('--lr', required=True)
p.add_argument('--out', required=True)
p.add_argument('--scale', type=float, default=8)
p.add_argument('--seed', type=int, default=12345)
p.add_argument('--eta', type=float, default=5.0, help='UHFC step size (0 = off)')
p.add_argument('--uhfc_steps', type=int, default=5, help='UHFC on the first steps')
p.add_argument('--M', type=int, default=5, help='UHFC probes')
p.add_argument('--opr_k', type=int, default=8, help='OPR last K steps (0 = off)')
a = p.parse_args()
a.lr, a.out = Path(a.lr).resolve(), Path(a.out).resolve()

os.chdir(ROOT)                      # DiffBIR loads configs/ and weights/ relative to its root
sys.path.insert(0, str(ROOT))
# small compatibility aliases for newer torch / torchvision / lightning (no numerical change)
torch.Tuple = typing.Tuple
import torchvision.transforms.functional as _tvf  # noqa: E402
sys.modules.setdefault('torchvision.transforms.functional_tensor', _tvf)
try:
    import pytorch_lightning.utilities.distributed  # noqa: F401
except ImportError:
    from pytorch_lightning.utilities.rank_zero import rank_zero_only
    sys.modules['pytorch_lightning.utilities.distributed'] = types.SimpleNamespace(rank_zero_only=rank_zero_only)

import inference                                     # noqa: E402
from diffbir.inference import BSRInferenceLoop       # noqa: E402
from diffbir.pipeline import pad_to_multiples_of     # noqa: E402
from diffbir.sampler import SpacedSampler            # noqa: E402
from diffbir.utils.common import wavelet_reconstruction  # noqa: E402

sys.argv = ['inference.py', '--task', 'sr', '--version', 'v2', '--sampler', 'spaced', '--steps', '50',
            '--captioner', 'none', '--pos_prompt', '',
            '--neg_prompt', 'low quality, blurry, low-resolution, noisy, unsharp, weird textures',
            '--cfg_scale', '4', '--precision', 'fp32', '--upscale', '4', '--input', '.', '--output', '.']
args = inference.parse_args()
loop = BSRInferenceLoop(args)
pipe, cldm, diffusion = loop.pipeline, loop.cldm, loop.diffusion
dev, N, S = args.device, 50, 4.0


@contextlib.contextmanager
def batched_sdpa():
    """For the UHFC backward only: run DiffBIR's 3-D attention calls as 4-D so PyTorch can use the memory-efficient
    kernel (same attention, without storing the full n x n matrix; otherwise the backward does not fit in 24 GB)."""
    orig = F.scaled_dot_product_attention
    F.scaled_dot_product_attention = lambda q, k, v, *x, **kw: (
        orig(q[None], k[None], v[None], *x, **kw)[0] if q.dim() == 3 else orig(q, k, v, *x, **kw))
    try:
        yield
    finally:
        F.scaled_dot_product_attention = orig


def crop(c, box):
    if box is None:
        return c
    y0, y1, x0, x1 = box
    return {'c_txt': c['c_txt'], 'c_img': c['c_img'][:, :, y0:y1, x0:x1]}


def run(lr):
    h, w = lr.shape[:2]
    H, W = round(h * a.scale), round(w * a.scale)
    pipe.upscale = H / h
    pipe.set_output_size((1, 3, h, w))
    for f in (torch.manual_seed, torch.cuda.manual_seed_all, np.random.seed):
        f(a.seed)
    with torch.no_grad():
        lq = torch.tensor(lr[None], dtype=torch.float32, device=dev).div(255).permute(0, 3, 1, 2).contiguous()
        cond_img = pipe.apply_cleaner(lq, False, args.cleaner_tile_size, args.cleaner_tile_stride)  # stage 1
        h0, w0 = cond_img.shape[2:]
        padded = pad_to_multiples_of(cond_img, multiple=64)
        cond = cldm.prepare_condition(padded, [args.pos_prompt], False, args.vae_encoder_tile_size)
        uncond = cldm.prepare_condition(padded, [args.neg_prompt], False, args.vae_encoder_tile_size)
        h1, w1 = cond['c_img'].shape[2:]
        cond['c_img'] = pad_to_multiples_of(cond['c_img'], multiple=8)
        uncond['c_img'] = pad_to_multiples_of(uncond['c_img'], multiple=8)
        cldm.control_scales = [1.0] * 13
    sp = SpacedSampler(diffusion.betas, diffusion.parameterization, args.rescale_cfg)
    sp.make_schedule(N)
    sp = sp.to(dev)
    ts = np.flip(sp.timesteps)

    def tt(j, shape0=1):
        return (torch.full((shape0,), int(ts[j]), device=dev, dtype=torch.long),
                torch.full((shape0,), N - 1 - j, device=dev, dtype=torch.long))

    def denoise(x, j, box=None):                                # two passes + CFG (SpacedSampler.apply_model)
        mt, _ = tt(j)
        mc, mu = cldm(x, mt, crop(cond, box)), cldm(x, mt, crop(uncond, box))
        return mu + S * (mc - mu)

    def step(x, e, j, gen=None):                                # SpacedSampler.p_sample
        _, ti = tt(j)
        x0 = sp._predict_xstart_from_eps(x, ti, e)
        mean, var = sp.q_posterior_mean_variance(x0, x, ti)
        noise = torch.randn_like(x) if gen is None else torch.randn(x.shape, generator=gen, device=dev)
        return mean + (j < N - 1) * torch.sqrt(var) * noise

    def vjp(x, v):                                              # (1 - s) VJP_uncond + s VJP_cond, one graph each
        x = x.detach().requires_grad_(True)
        mt, _ = tt(jj)
        g = torch.zeros_like(x)
        for c, wgt in ((cond, S), (uncond, 1 - S)):
            with batched_sdpa(), torch.enable_grad():
                g += torch.autograd.grad((cldm(x, mt, c) * (wgt * v)).sum(), x)[0]
        return g

    z = torch.randn((1, 4) + tuple(cond['c_img'].shape[2:]), device=dev)
    ugen = torch.Generator(device=dev).manual_seed(a.seed + 1)
    for jj in range(N):
        with torch.no_grad():
            eps = denoise(z, jj)
        if jj < a.uhfc_steps and a.eta > 0:
            ab = float(sp.sqrt_alphas_cumprod[N - 1 - jj].double() ** 2)
            eps = uhfc(eps, z, ab, lambda x: denoise(x, jj), vjp, ugen, M=a.M, eta=a.eta)
        with torch.no_grad():
            z = step(z, eps, jj)

    if a.opr_k > 0:
        rgen = torch.Generator(device=dev).manual_seed(a.seed + 2)

        def renoise(zz, n, j):
            ab = float(sp.sqrt_alphas_cumprod[N - 1 - j].double() ** 2)
            return ab ** 0.5 * zz + (1 - ab) ** 0.5 * n

        with torch.no_grad():
            z = opr(z, a.opr_k, renoise, lambda zw, box, j: denoise(zw, j, box),
                    lambda zz, e, j: step(zz, e, j, rgen), rgen, N=N)

    with torch.no_grad():
        x = cldm.vae_decode(z[..., :h1, :w1], False, args.vae_decoder_tile_size // 8)[:, :, :h0, :w0]
        x = F.interpolate(wavelet_reconstruction((x + 1) / 2, cond_img), size=(H, W), mode='bicubic', antialias=True)
    return Image.fromarray((x * 255.0).clamp(0, 255).to(torch.uint8)[0].permute(1, 2, 0).cpu().numpy())


out_dir = Path(a.out)
out_dir.mkdir(parents=True, exist_ok=True)
files = sorted(f for f in Path(a.lr).iterdir() if f.suffix.lower() in ('.png', '.jpg', '.jpeg'))
for k, f in enumerate(files, 1):
    if (out_dir / f'{f.stem}.png').exists():
        continue
    run(np.asarray(Image.open(f).convert('RGB'))).save(out_dir / f'{f.stem}.png')
    print(f'[{k}/{len(files)}] {f.name}', flush=True)
