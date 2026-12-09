# Beyond the Native Scale: Training-Free Multi-Scale SR with UHFC + OPR

Training-free ×8 super-resolution with frozen diffusion SR models (SeeSR, DiffBIR v2).
Model weights and architectures stay unchanged. Two modules act only during sampling:

- **UHFC** (Uncertainty-guided High-Frequency Calibration), in the first 5 of 50 steps. It re-noises the clean
  estimate M = 5 times and measures the variance of the high-frequency wavelet bands (LH, HL, HH, db4) of the noise
  predictions. It then moves the high-frequency part of the noise prediction a step η = 5 along the gradient of this
  variance. The LL band is not changed.
- **OPR** (Overlapping Patch Refinement), in the last K = 8 steps. It re-noises the finished latent and redoes these
  steps on overlapping 64×64 latent windows (the native 512×512 size, stride 32). The window predictions are
  averaged and one global sampler step is taken.

## Folder

```
data_preparation/   prepare_div2k.py, prepare_drealsr.py, degradation.py (+ degradation config)
free_training/      uhfc_opr.py (the two modules), run_seesr.py, run_diffbir.py
SeeSR/              original SeeSR code (no weights)
DiffBIR/            original DiffBIR code (no weights)
results/
  results.xlsx              all numbers of the report (per seed): DIV2K x8, DRealSR x8, val30 parameter selection, runtime
  make_tables.py            rebuilds the report tables from results.xlsx
  images_x8_DRealSR/<id>/   5 example images: LR, GT, SeeSR_{tiled,nontiled,ours}, DiffBIR_{tiled,nontiled,ours}
```

## Reproduce the main table

One command (only needs `pip install openpyxl`):

```bash
python results/make_tables.py          # Table 1 (main table)
python results/make_tables.py --all    # Tables 1-3 (main table, SeeSR ablation, DRealSR)
python results/make_tables.py --all --metrics all   # same, with all 12 metrics
```

The script reads the per-seed rows in `results/results.xlsx` and computes mean ± SD itself (sample SD).
Output of the first command:

| Model | Method | n | PSNR ↑ | SSIM ↑ | LPIPS ↓ | CLIPIQA ↑ | MUSIQ ↑ | NIQE ↓ |
|---|---|---|---|---|---|---|---|---|
| SeeSR | Tiled | 5 | 20.64 ± 0.02 | 0.5441 ± 0.0022 | 0.3472 ± 0.0023 | 0.7256 ± 0.0113 | 72.26 ± 0.22 | 4.171 ± 0.073 |
| SeeSR | Non-tiled | 5 | 20.66 ± 0.02 | 0.5455 ± 0.0019 | 0.3456 ± 0.0026 | 0.7020 ± 0.0097 | 71.37 ± 0.25 | 4.170 ± 0.072 |
| SeeSR | + UHFC + OPR (ours) | 5 | 20.77 ± 0.01 | 0.5533 ± 0.0018 | 0.3574 ± 0.0032 | 0.7118 ± 0.0119 | 71.02 ± 0.32 | 4.505 ± 0.074 |
| DiffBIR | Tiled | 3 | 20.31 ± 0.04 | 0.4914 ± 0.0094 | 0.4113 ± 0.0059 | 0.7656 ± 0.0061 | 73.25 ± 0.29 | 3.790 ± 0.150 |
| DiffBIR | Non-tiled | 3 | 20.81 ± 0.05 | 0.5256 ± 0.0071 | 0.3785 ± 0.0057 | 0.7277 ± 0.0097 | 70.28 ± 0.14 | 4.533 ± 0.127 |
| DiffBIR | + UHFC + OPR (ours) | 3 | 20.94 ± 0.05 | 0.5408 ± 0.0054 | 0.3888 ± 0.0017 | 0.7234 ± 0.0167 | 69.13 ± 0.13 | 5.254 ± 0.150 |

DIV2K-Val (0801-0900), x8, 100 images; n = number of seeds (SeeSR 12345/23456/34567/45678/56789, DiffBIR the first three).

## Visual comparisons

Five DRealSR ×8 examples. Click any image to view it at full resolution.

### IMG_143

| LR | GT |
| --- | --- |
| [<img src="results/images_x8_DRealSR/IMG_143/LR.png" alt="IMG_143: LR" width="240">](results/images_x8_DRealSR/IMG_143/LR.png) | [<img src="results/images_x8_DRealSR/IMG_143/GT.png" alt="IMG_143: GT" width="240">](results/images_x8_DRealSR/IMG_143/GT.png) |

| SeeSR tiled | SeeSR non-tiled | SeeSR + UHFC + OPR |
| --- | --- | --- |
| [<img src="results/images_x8_DRealSR/IMG_143/SeeSR_tiled.png" alt="IMG_143: SeeSR tiled" width="240">](results/images_x8_DRealSR/IMG_143/SeeSR_tiled.png) | [<img src="results/images_x8_DRealSR/IMG_143/SeeSR_nontiled.png" alt="IMG_143: SeeSR non-tiled" width="240">](results/images_x8_DRealSR/IMG_143/SeeSR_nontiled.png) | [<img src="results/images_x8_DRealSR/IMG_143/SeeSR_ours.png" alt="IMG_143: SeeSR + UHFC + OPR" width="240">](results/images_x8_DRealSR/IMG_143/SeeSR_ours.png) |

| DiffBIR tiled | DiffBIR non-tiled | DiffBIR + UHFC + OPR |
| --- | --- | --- |
| [<img src="results/images_x8_DRealSR/IMG_143/DiffBIR_tiled.png" alt="IMG_143: DiffBIR tiled" width="240">](results/images_x8_DRealSR/IMG_143/DiffBIR_tiled.png) | [<img src="results/images_x8_DRealSR/IMG_143/DiffBIR_nontiled.png" alt="IMG_143: DiffBIR non-tiled" width="240">](results/images_x8_DRealSR/IMG_143/DiffBIR_nontiled.png) | [<img src="results/images_x8_DRealSR/IMG_143/DiffBIR_ours.png" alt="IMG_143: DiffBIR + UHFC + OPR" width="240">](results/images_x8_DRealSR/IMG_143/DiffBIR_ours.png) |

### DSC_1045

| LR | GT |
| --- | --- |
| [<img src="results/images_x8_DRealSR/DSC_1045/LR.png" alt="DSC_1045: LR" width="240">](results/images_x8_DRealSR/DSC_1045/LR.png) | [<img src="results/images_x8_DRealSR/DSC_1045/GT.png" alt="DSC_1045: GT" width="240">](results/images_x8_DRealSR/DSC_1045/GT.png) |

| SeeSR tiled | SeeSR non-tiled | SeeSR + UHFC + OPR |
| --- | --- | --- |
| [<img src="results/images_x8_DRealSR/DSC_1045/SeeSR_tiled.png" alt="DSC_1045: SeeSR tiled" width="240">](results/images_x8_DRealSR/DSC_1045/SeeSR_tiled.png) | [<img src="results/images_x8_DRealSR/DSC_1045/SeeSR_nontiled.png" alt="DSC_1045: SeeSR non-tiled" width="240">](results/images_x8_DRealSR/DSC_1045/SeeSR_nontiled.png) | [<img src="results/images_x8_DRealSR/DSC_1045/SeeSR_ours.png" alt="DSC_1045: SeeSR + UHFC + OPR" width="240">](results/images_x8_DRealSR/DSC_1045/SeeSR_ours.png) |

| DiffBIR tiled | DiffBIR non-tiled | DiffBIR + UHFC + OPR |
| --- | --- | --- |
| [<img src="results/images_x8_DRealSR/DSC_1045/DiffBIR_tiled.png" alt="DSC_1045: DiffBIR tiled" width="240">](results/images_x8_DRealSR/DSC_1045/DiffBIR_tiled.png) | [<img src="results/images_x8_DRealSR/DSC_1045/DiffBIR_nontiled.png" alt="DSC_1045: DiffBIR non-tiled" width="240">](results/images_x8_DRealSR/DSC_1045/DiffBIR_nontiled.png) | [<img src="results/images_x8_DRealSR/DSC_1045/DiffBIR_ours.png" alt="DSC_1045: DiffBIR + UHFC + OPR" width="240">](results/images_x8_DRealSR/DSC_1045/DiffBIR_ours.png) |

### DSC_1326

| LR | GT |
| --- | --- |
| [<img src="results/images_x8_DRealSR/DSC_1326/LR.png" alt="DSC_1326: LR" width="240">](results/images_x8_DRealSR/DSC_1326/LR.png) | [<img src="results/images_x8_DRealSR/DSC_1326/GT.png" alt="DSC_1326: GT" width="240">](results/images_x8_DRealSR/DSC_1326/GT.png) |

| SeeSR tiled | SeeSR non-tiled | SeeSR + UHFC + OPR |
| --- | --- | --- |
| [<img src="results/images_x8_DRealSR/DSC_1326/SeeSR_tiled.png" alt="DSC_1326: SeeSR tiled" width="240">](results/images_x8_DRealSR/DSC_1326/SeeSR_tiled.png) | [<img src="results/images_x8_DRealSR/DSC_1326/SeeSR_nontiled.png" alt="DSC_1326: SeeSR non-tiled" width="240">](results/images_x8_DRealSR/DSC_1326/SeeSR_nontiled.png) | [<img src="results/images_x8_DRealSR/DSC_1326/SeeSR_ours.png" alt="DSC_1326: SeeSR + UHFC + OPR" width="240">](results/images_x8_DRealSR/DSC_1326/SeeSR_ours.png) |

| DiffBIR tiled | DiffBIR non-tiled | DiffBIR + UHFC + OPR |
| --- | --- | --- |
| [<img src="results/images_x8_DRealSR/DSC_1326/DiffBIR_tiled.png" alt="DSC_1326: DiffBIR tiled" width="240">](results/images_x8_DRealSR/DSC_1326/DiffBIR_tiled.png) | [<img src="results/images_x8_DRealSR/DSC_1326/DiffBIR_nontiled.png" alt="DSC_1326: DiffBIR non-tiled" width="240">](results/images_x8_DRealSR/DSC_1326/DiffBIR_nontiled.png) | [<img src="results/images_x8_DRealSR/DSC_1326/DiffBIR_ours.png" alt="DSC_1326: DiffBIR + UHFC + OPR" width="240">](results/images_x8_DRealSR/DSC_1326/DiffBIR_ours.png) |

### panasonic_197

| LR | GT |
| --- | --- |
| [<img src="results/images_x8_DRealSR/panasonic_197/LR.png" alt="panasonic_197: LR" width="240">](results/images_x8_DRealSR/panasonic_197/LR.png) | [<img src="results/images_x8_DRealSR/panasonic_197/GT.png" alt="panasonic_197: GT" width="240">](results/images_x8_DRealSR/panasonic_197/GT.png) |

| SeeSR tiled | SeeSR non-tiled | SeeSR + UHFC + OPR |
| --- | --- | --- |
| [<img src="results/images_x8_DRealSR/panasonic_197/SeeSR_tiled.png" alt="panasonic_197: SeeSR tiled" width="240">](results/images_x8_DRealSR/panasonic_197/SeeSR_tiled.png) | [<img src="results/images_x8_DRealSR/panasonic_197/SeeSR_nontiled.png" alt="panasonic_197: SeeSR non-tiled" width="240">](results/images_x8_DRealSR/panasonic_197/SeeSR_nontiled.png) | [<img src="results/images_x8_DRealSR/panasonic_197/SeeSR_ours.png" alt="panasonic_197: SeeSR + UHFC + OPR" width="240">](results/images_x8_DRealSR/panasonic_197/SeeSR_ours.png) |

| DiffBIR tiled | DiffBIR non-tiled | DiffBIR + UHFC + OPR |
| --- | --- | --- |
| [<img src="results/images_x8_DRealSR/panasonic_197/DiffBIR_tiled.png" alt="panasonic_197: DiffBIR tiled" width="240">](results/images_x8_DRealSR/panasonic_197/DiffBIR_tiled.png) | [<img src="results/images_x8_DRealSR/panasonic_197/DiffBIR_nontiled.png" alt="panasonic_197: DiffBIR non-tiled" width="240">](results/images_x8_DRealSR/panasonic_197/DiffBIR_nontiled.png) | [<img src="results/images_x8_DRealSR/panasonic_197/DiffBIR_ours.png" alt="panasonic_197: DiffBIR + UHFC + OPR" width="240">](results/images_x8_DRealSR/panasonic_197/DiffBIR_ours.png) |

### sony_116

| LR | GT |
| --- | --- |
| [<img src="results/images_x8_DRealSR/sony_116/LR.png" alt="sony_116: LR" width="240">](results/images_x8_DRealSR/sony_116/LR.png) | [<img src="results/images_x8_DRealSR/sony_116/GT.png" alt="sony_116: GT" width="240">](results/images_x8_DRealSR/sony_116/GT.png) |

| SeeSR tiled | SeeSR non-tiled | SeeSR + UHFC + OPR |
| --- | --- | --- |
| [<img src="results/images_x8_DRealSR/sony_116/SeeSR_tiled.png" alt="sony_116: SeeSR tiled" width="240">](results/images_x8_DRealSR/sony_116/SeeSR_tiled.png) | [<img src="results/images_x8_DRealSR/sony_116/SeeSR_nontiled.png" alt="sony_116: SeeSR non-tiled" width="240">](results/images_x8_DRealSR/sony_116/SeeSR_nontiled.png) | [<img src="results/images_x8_DRealSR/sony_116/SeeSR_ours.png" alt="sony_116: SeeSR + UHFC + OPR" width="240">](results/images_x8_DRealSR/sony_116/SeeSR_ours.png) |

| DiffBIR tiled | DiffBIR non-tiled | DiffBIR + UHFC + OPR |
| --- | --- | --- |
| [<img src="results/images_x8_DRealSR/sony_116/DiffBIR_tiled.png" alt="sony_116: DiffBIR tiled" width="240">](results/images_x8_DRealSR/sony_116/DiffBIR_tiled.png) | [<img src="results/images_x8_DRealSR/sony_116/DiffBIR_nontiled.png" alt="sony_116: DiffBIR non-tiled" width="240">](results/images_x8_DRealSR/sony_116/DiffBIR_nontiled.png) | [<img src="results/images_x8_DRealSR/sony_116/DiffBIR_ours.png" alt="sony_116: DiffBIR + UHFC + OPR" width="240">](results/images_x8_DRealSR/sony_116/DiffBIR_ours.png) |

## Setup

1. Install the requirements of the backbone you want to run (`SeeSR/requirements.txt`, `DiffBIR/requirements.txt`).
   Data preparation also needs `basicsr` and `omegaconf`.
2. Download the weights:
   - **SeeSR**: put `stable-diffusion-2-base/`, `seesr/`, `DAPE.pth` and `ram_swin_large_14m.pth` in
     `SeeSR/preset/models/`. See `SeeSR/README.md` for the links.
   - **DiffBIR v2**: `v2-1_512-ema-pruned.ckpt`, `v2.pth` and `BSRNet.pth` are downloaded automatically into
     `DiffBIR/weights/` on the first run.

## 1. Data preparation

```bash
cd data_preparation
# DIV2K-Val (0801-0900): 1024x1024 centre-crop GT, 128x128 LR (Real-ESRGAN degradation, fixed seeds)
python prepare_div2k.py --hr /path/to/DIV2K_valid_HR --out ../data/DIV2K_x8
# DRealSR (93 captured 4x test pairs): 256x256 LR crop -> 128x128, matching 1024x1024 HR crop as GT
python prepare_drealsr.py --root /path/to/DRealSR/Test_x4 --out ../data/DRealSR_x8
```

## 2. Training-free SR

```bash
cd free_training
python run_seesr.py   --lr ../data/DIV2K_x8/LR --out ../results/SeeSR_DIV2K_x8      # SeeSR + UHFC + OPR
python run_diffbir.py --lr ../data/DIV2K_x8/LR --out ../results/DiffBIR_DIV2K_x8    # DiffBIR + UHFC + OPR
```

Options (same for both scripts):

| Flag | Default | Meaning |
|---|---|---|
| `--scale` | 8 | output size = scale × LR size |
| `--eta` | 5.0 | UHFC step size (`0` turns UHFC off) |
| `--uhfc_steps` | 5 | UHFC on the first steps |
| `--M` | 5 | UHFC probes |
| `--opr_k` | 8 | OPR on the last K steps (`0` turns OPR off) |
| `--seed` | 12345 | random seed |

Baseline (plain non-tiled backbone): `--eta 0 --opr_k 0`. Ablations: `--opr_k 0` (UHFC only) or `--eta 0` (OPR only).
Experiments were run on an NVIDIA GeForce RTX 3090 GPU (24 GB VRAM).
UHFC back-propagates through the frozen denoiser, so it needs a 24 GB GPU (about 22 GB peak for SeeSR at ×8).

## Contribution Statement

### Junwei Yang
- Research conceptualization and development of UHFC and OPR.
- Code implementation, experiments, evaluation and results interpretation.
- Initial proposal, technical revisions and final report preparation.
- Presentation slide preparation and delivery (slides 8 onward).
### Kanapoj Ngambenjavichaikul
- Literature and reference searching, proposal review and revision.
- Identification and comparative assessment of candidate datasets.
- Presentation script preparation and delivery (slides 1–7).


## Acknowledgements

[SeeSR](https://github.com/cswry/SeeSR), [DiffBIR](https://github.com/XPixelGroup/DiffBIR), and the Real-ESRGAN
degradation from [ResShift](https://github.com/zsyOAOA/ResShift) / [InvSR](https://github.com/zsyOAOA/InvSR).
