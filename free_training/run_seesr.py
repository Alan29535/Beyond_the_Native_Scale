"""SeeSR (non-tiled) + UHFC + OPR at an arbitrary scale, e.g. 128x128 LR -> 1024x1024 (x8).

python run_seesr.py --lr ../data/DIV2K_x8/LR --out ../results/SeeSR_DIV2K_x8          # UHFC + OPR (ours)
python run_seesr.py --lr ... --out ... --eta 0 --opr_k 0                                # plain non-tiled SeeSR
SeeSR settings are the official ones: DDPM 50 steps, CFG 5.5, fp16, start from the LR latent, AdaIN colour fix.
"""
import argparse
import copy
import os
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from uhfc_opr import opr, uhfc

ROOT = Path(__file__).resolve().parents[1] / 'SeeSR'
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

os.chdir(ROOT)                      # SeeSR loads preset/models/... relative to its root
sys.path.insert(0, str(ROOT))
from accelerate import Accelerator  # noqa: E402
import test_seesr as T              # noqa: E402

args = Namespace(pretrained_model_path='preset/models/stable-diffusion-2-base', seesr_model_path='preset/models/seesr',
                 ram_ft_path='preset/models/DAPE.pth', prompt='', added_prompt='clean, high-resolution, 8k',
                 negative_prompt='dotted, noise, blur, lowres, smooth', mixed_precision='fp16', guidance_scale=5.5,
                 conditioning_scale=1.0, process_size=512, upscale=4, num_inference_steps=50, start_point='lr',
                 start_steps=999, align_method='adain', vae_decoder_tiled_size=224, vae_encoder_tiled_size=1024,
                 latent_tiled_size=96, latent_tiled_overlap=4)
acc = Accelerator(mixed_precision='fp16')
pipe = T.load_seesr_pipeline(args, acc, enable_xformers_memory_efficient_attention=False)
tagger = T.load_tag_model(args, acc.device)
dev, N, S = acc.device, 50, args.guidance_scale


def denoise(x, t, c, img):
    """[uncond, cond] ControlNet + UNet pass, then CFG (as in pipeline_seesr.py)."""
    B = x.shape[0]
    xin = sched.scale_model_input(torch.cat([x] * 2), t)
    pe = torch.cat([c['pe'][i:i + 1].expand(B, *c['pe'].shape[1:]) for i in (0, 1)])
    ram = torch.cat([c['ram'][i:i + 1].expand(B, *c['ram'].shape[1:]) for i in (0, 1)])
    down, mid = pipe.controlnet(xin, t, encoder_hidden_states=pe, controlnet_cond=img, conditioning_scale=1.0,
                                guess_mode=False, return_dict=False, image_encoder_hidden_states=ram)
    e = pipe.unet(xin, t, encoder_hidden_states=pe, down_block_additional_residuals=down,
                  mid_block_additional_residual=mid, return_dict=False, image_encoder_hidden_states=ram)[0]
    u, co = e.chunk(2)
    return u + S * (co - u)


def run(lr):
    global sched
    H, W = round(lr.shape[0] * a.scale), round(lr.shape[1] * a.scale)
    # SeeSR is a x4 model: resize the LR to (H/4, W/4), tag it, then x4 PIL resize (official test_seesr.py)
    x = torch.from_numpy(lr).permute(2, 0, 1)[None].float() / 255.
    x = F.interpolate(x, size=(H // 4, W // 4), mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
    vi = Image.fromarray((x[0].permute(1, 2, 0).numpy() * 255.).round().astype(np.uint8))
    with torch.no_grad():
        prompt, ram = T.get_validation_prompt(args, vi, tagger)
    vi = vi.resize((vi.size[0] * 4, vi.size[1] * 4))
    vi = vi.resize((vi.size[0] // 8 * 8, vi.size[1] // 8 * 8))
    torch.manual_seed(a.seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)
    with torch.no_grad(), torch.autocast('cuda'):
        pe, ram = pipe._encode_prompt(prompt + args.added_prompt, dev, 1, True, args.negative_prompt,
                                      prompt_embeds=None, negative_prompt_embeds=None, ram_encoder_hidden_states=ram)
        img = pipe.prepare_image(image=vi, width=W, height=H, batch_size=1, num_images_per_prompt=1, device=dev,
                                 dtype=pipe.controlnet.dtype, do_classifier_free_guidance=True, guess_mode=False)
        c = {'pe': pe, 'ram': ram}
        sched = copy.deepcopy(pipe.scheduler)
        sched.set_timesteps(N, device=dev)
        ts = sched.timesteps
        z = pipe.prepare_latents(1, 4, H, W, pe.dtype, dev, gen, None)
        lr_lat = pipe.vae.encode(img * 2 - 1).latent_dist.sample() * pipe.vae.config.scaling_factor
        z = sched.add_noise(lr_lat[0:1], z, torch.tensor([999], device=dev))
    kw = pipe.prepare_extra_step_kwargs(gen, 0.0)
    ugen = torch.Generator(device=dev).manual_seed(a.seed + 1)

    def vjp(xm, v):                                             # d/dx sum(eps(x) * v), one probe graph
        xm = xm.detach().to(z.dtype).requires_grad_(True)
        with torch.enable_grad(), torch.autocast('cuda'):
            loss = (denoise(xm, t, c, img).float() * v).sum()
        return torch.autograd.grad(loss, xm)[0]

    for j, t in enumerate(ts):
        with torch.no_grad(), torch.autocast('cuda'):
            eps = denoise(z, t, c, img)
        if j < a.uhfc_steps and a.eta > 0:
            ab = float(sched.alphas_cumprod[int(t)])
            def f(xm):
                with torch.autocast('cuda'):
                    return denoise(xm.to(z.dtype), t, c, img)
            eps = uhfc(eps, z, ab, f, vjp, ugen, M=a.M, eta=a.eta).to(eps.dtype)   # wavelets in float32
        with torch.no_grad():
            z = sched.step(eps, t, z, **kw).prev_sample

    if a.opr_k > 0:
        rgen = torch.Generator(device=dev).manual_seed(a.seed + 2)
        sched = copy.deepcopy(pipe.scheduler)
        sched.set_timesteps(N, device=dev)
        rkw = pipe.prepare_extra_step_kwargs(rgen, 0.0)

        def renoise(zz, n, j):
            return sched.add_noise(zz, n.to(zz.dtype), ts[j:j + 1])

        @torch.no_grad()
        def win_eps(zw, box, j):
            y0, y1, x0, x1 = box
            with torch.autocast('cuda'):
                return denoise(zw, ts[j], c, img[:, :, 8 * y0:8 * y1, 8 * x0:8 * x1])

        @torch.no_grad()
        def step(zz, e, j):
            return sched.step(e.to(pe.dtype), ts[j], zz, **rkw).prev_sample

        z = opr(z, a.opr_k, renoise, win_eps, step, rgen, N=N)

    with torch.no_grad(), torch.autocast('cuda'):
        out = pipe.vae.decode(z / pipe.vae.config.scaling_factor, return_dict=False)[0]
        out = pipe.image_processor.postprocess(out, output_type='pil', do_denormalize=[True])[0]
    return T.adain_color_fix(out, vi)


out_dir = Path(a.out)
out_dir.mkdir(parents=True, exist_ok=True)
files = sorted(f for f in Path(a.lr).iterdir() if f.suffix.lower() in ('.png', '.jpg', '.jpeg'))
for k, f in enumerate(files, 1):
    if (out_dir / f'{f.stem}.png').exists():
        continue
    run(np.asarray(Image.open(f).convert('RGB'))).save(out_dir / f'{f.stem}.png')
    print(f'[{k}/{len(files)}] {f.name}', flush=True)
