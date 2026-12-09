"""UHFC + OPR: the two training-free modules, independent of the backbone.

UHFC (first denoising steps): re-noise the clean estimate M times, measure the variance of the high-frequency
(LH, HL, HH) wavelet bands of the M noise predictions, and move the high-frequency bands of the noise prediction
a step eta along the gradient of this variance (gradient ascent). The LL band is not changed.
OPR (last K steps): re-noise the finished latent to step N-K and redo the last K steps with the denoiser applied
on overlapping native-size windows; the window predictions are averaged and one global step is taken.
"""
import torch
import torch.nn.functional as F

# Daubechies-4 analysis filters (identical to pywt.Wavelet('db4')); synthesis filters are their reverses.
DB4_LO = [-0.010597401784997278, 0.032883011666982945, 0.030841381835986965, -0.18703481171888114,
          -0.02798376941698385, 0.6308807679295904, 0.7148465705525415, 0.23037781330885523]
DB4_HI = [-0.23037781330885523, 0.7148465705525415, -0.6308807679295904, -0.02798376941698385,
          0.18703481171888114, 0.030841381835986965, -0.032883011666982945, -0.010597401784997278]


def _dwt1(x):
    """One-level DWT along the last dim, symmetric extension (same as pywt mode='symmetric')."""
    n, L = x.shape[-1], len(DB4_LO)
    m = (n + L - 1) // 2
    idx = torch.arange(2 - L, 2 * m, device=x.device) % (2 * n)
    idx = torch.where(idx >= n, 2 * n - 1 - idx, idx)
    w = torch.tensor([DB4_LO[::-1], DB4_HI[::-1]], device=x.device, dtype=x.dtype).unsqueeze(1)
    y = F.conv1d(x[..., idx].reshape(-1, 1, idx.numel()), w, stride=2)
    return y[:, 0].reshape(*x.shape[:-1], m), y[:, 1].reshape(*x.shape[:-1], m)


def _idwt1(lo, hi):
    n, L = lo.shape[-1], len(DB4_LO)
    w = torch.tensor([DB4_LO[::-1], DB4_HI[::-1]], device=lo.device, dtype=lo.dtype).unsqueeze(1)
    y = F.conv_transpose1d(torch.stack([lo, hi], -2).reshape(-1, 2, n), w, stride=2)[:, 0, L - 2:2 * n]
    return y.reshape(*lo.shape[:-1], y.shape[-1])


def dwt2(x):
    """x (B, C, H, W) -> LL, (LH, HL, HH)."""
    lo, hi = _dwt1(x)
    ll, lh = (t.transpose(-1, -2) for t in _dwt1(lo.transpose(-1, -2)))
    hl, hh = (t.transpose(-1, -2) for t in _dwt1(hi.transpose(-1, -2)))
    return ll, (lh, hl, hh)


def idwt2(ll, bands, size):
    lh, hl, hh = bands
    lo = _idwt1(ll.transpose(-1, -2), lh.transpose(-1, -2)).transpose(-1, -2)
    hi = _idwt1(hl.transpose(-1, -2), hh.transpose(-1, -2)).transpose(-1, -2)
    return _idwt1(lo, hi)[..., :size[0], :size[1]]


def uhfc(eps, x_t, abar, eps_fn, vjp_fn, generator, M=5, eta=5.0):
    """Uncertainty-guided High-Frequency Calibration of one noise prediction.

    eps      noise prediction after CFG at the current step,  x_t  current latent,  abar  alpha_bar_t
    eps_fn   x -> noise prediction after CFG (same step, same condition)
    vjp_fn   (x, v) -> d/dx sum(eps_fn(x) * v)   (backbone supplies it so memory stays low)
    J = sum over LH/HL/HH, channels, positions of the unbiased variance over the M probes; returns eps' with
    HF' = HF + eta * dJ/dHF. One probe graph at a time (same gradient as one big graph).
    """
    eps, x_t = eps.detach().float(), x_t.detach().float()
    size, s = eps.shape[-2:], (1 - abar) ** 0.5
    ll, hf = dwt2(eps)
    noises = [torch.randn(x_t.shape, generator=generator, device=x_t.device) for _ in range(M)]
    # probe m: x0 = (x_t - s eps) / sqrt(abar),  x_m = sqrt(abar) x0 + s n_m = x_t - s eps + s n_m
    probes = [x_t - s * eps + s * n for n in noises]
    with torch.no_grad():
        E = [eps_fn(x).float() for x in probes]
        D = [torch.stack([dwt2(e)[1][k] for e in E]) for k in range(3)]       # (M, B, C, h, w) per band
    grad = [torch.zeros_like(h) for h in hf]
    for m in range(M):
        # dJ/dE_m = DWT^T( 2/(M-1) * (D_k(E_m) - mean_m D_k) )
        e = E[m].clone().requires_grad_(True)
        with torch.enable_grad():
            loss = sum((dwt2(e)[1][k] * (2.0 / (M - 1)) * (D[k][m] - D[k].mean(0))).sum() for k in range(3))
            v = torch.autograd.grad(loss, e)[0]
        g_x = vjp_fn(probes[m], v).float()                                      # dJ/dx_m (through the denoiser)
        h = [b.clone().requires_grad_(True) for b in hf]
        with torch.enable_grad():                                               # dx_m/deps = -s, eps = IDWT(LL, HF)
            g = torch.autograd.grad((-s * idwt2(ll, h, size) * g_x).sum(), h)
        grad = [a + b for a, b in zip(grad, g)]
    return idwt2(ll, [h + eta * g for h, g in zip(hf, grad)], size)


def windows(L, size=64, stride=32):
    if L <= size:
        return [(0, L)]
    n = int((L - size) / stride - 1e-6) + 2
    return [(s, s + size) for s in sorted({min(i * stride, L - size) for i in range(n)})]


def opr(z, K, renoise_fn, window_eps_fn, step_fn, generator, N=50, size=64, stride=32):
    """Overlapping Patch Refinement of the finished latent z.

    renoise_fn(z, n, j)         sqrt(abar_j) z + sqrt(1 - abar_j) n   at step j of the same schedule
    window_eps_fn(zw, box, j)   noise prediction (after CFG) of one window; box = (y0, y1, x0, x1) in latent pixels
    step_fn(z, eps, j)          the backbone's own sampler update
    """
    z = renoise_fn(z, torch.randn(z.shape, generator=generator, device=z.device), N - K)
    H, W = z.shape[-2:]
    boxes = [(y0, y1, x0, x1) for y0, y1 in windows(H, size, stride) for x0, x1 in windows(W, size, stride)]
    for j in range(N - K, N):
        acc = torch.zeros(z.shape, device=z.device)
        cnt = torch.zeros(H, W, device=z.device)
        for (y0, y1, x0, x1) in boxes:
            acc[..., y0:y1, x0:x1] += window_eps_fn(z[..., y0:y1, x0:x1], (y0, y1, x0, x1), j).float()
            cnt[y0:y1, x0:x1] += 1
        z = step_fn(z, acc / cnt, j)
    return z
