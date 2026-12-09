"""Rebuild the report tables from results/results.xlsx.

    python results/make_tables.py            # Table 1 (main table)
    python results/make_tables.py --all      # Tables 1, 2 and 3
    python results/make_tables.py --metrics all   # all 12 metrics instead of the 6 in the report

Mean and SD are computed here from the per-seed rows (SD = sample standard deviation, n-1).
Requires: openpyxl.
"""
import argparse
import os
import statistics as st
from collections import OrderedDict

import openpyxl

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN6 = ['PSNR', 'SSIM', 'LPIPS', 'CLIPIQA', 'MUSIQ', 'NIQE']
ALL12 = ['PSNR', 'SSIM', 'MS-SSIM', 'FSIM', 'VIF', 'LR-PSNR', 'LPIPS', 'DISTS', 'GMSD', 'CLIPIQA', 'MUSIQ', 'NIQE']
LOWER = {'LPIPS', 'DISTS', 'GMSD', 'NIQE'}
DIGITS = {'PSNR': 2, 'LR-PSNR': 2, 'MUSIQ': 2, 'NIQE': 3}


def load(path, sheet):
    """Return {(model, method): {metric: [per-seed values]}}; Mean/SD rows are skipped."""
    ws = openpyxl.load_workbook(path, data_only=False)[sheet]
    rows = ws.iter_rows(values_only=True)
    header = list(next(rows))
    out = OrderedDict()
    for r in rows:
        if r[0] is None or not isinstance(r[2], int):  # empty row or Mean/SD formula row
            continue
        d = out.setdefault((r[0], r[1]), {m: [] for m in header[3:]})
        for m, v in zip(header[3:], r[3:]):
            d[m].append(float(v))
    return out


def fmt(vals, metric):
    k = DIGITS.get(metric, 4)
    mean = st.mean(vals)
    if len(vals) == 1:
        return f'{mean:.{k}f}'
    return f'{mean:.{k}f} ± {st.stdev(vals):.{k}f}'


def table(title, data, groups, metrics):
    print(f'\n{title}\n')
    print('| Model | Method | n | ' + ' | '.join(m + (' ↓' if m in LOWER else ' ↑') for m in metrics) + ' |')
    print('|' + '---|' * (3 + len(metrics)))
    for model, method in groups:
        d = data[(model, method)]
        n = len(d['PSNR'])
        print(f'| {model} | {method} | {n} | ' + ' | '.join(fmt(d[m], m) for m in metrics) + ' |')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xlsx', default=os.path.join(HERE, 'results.xlsx'))
    ap.add_argument('--all', action='store_true', help='print Tables 1, 2 and 3')
    ap.add_argument('--metrics', choices=['main', 'all'], default='main')
    a = ap.parse_args()
    metrics = MAIN6 if a.metrics == 'main' else ALL12

    div2k = load(a.xlsx, 'DIV2K_x8')
    t1 = [(m, x) for m in ('SeeSR', 'DiffBIR') for x in ('Tiled', 'Non-tiled', '+ UHFC + OPR (ours)')]
    table('Table 1. DIV2K-Val, x8 (100 images), mean ± SD over seeds', div2k, t1, metrics)
    if not a.all:
        return
    t2 = [('SeeSR', x) for x in ('Non-tiled', '+ UHFC alone', '+ OPR alone', '+ UHFC + OPR (ours)')]
    table('Table 2. Ablation, SeeSR, DIV2K-Val, x8, mean ± SD over 5 seeds', div2k, t2, metrics)
    drealsr = load(a.xlsx, 'DRealSR_x8')
    m3 = metrics if 'LR-PSNR' in metrics else metrics + ['LR-PSNR']
    table('Table 3. DRealSR, x8 (93 pairs), seed 12345', drealsr, list(drealsr.keys()), m3)


if __name__ == '__main__':
    main()
