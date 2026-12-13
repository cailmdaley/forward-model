"""North (DR9 90Prime/Mosaic3) against south (DECam) at equal res and S/N: measured radius a_K, total
response R_tot, noiseless type and the paired-noise response, per structure. Also the south control
run with the per-exposure-grid code against grid v2 on the same brick, as a regression check.

    python compare_north.py --north runs/grid_north.jsonl runs/grid_north_control.jsonl --v2 runs/grid_v2_decals.jsonl --out <dir>
"""
import argparse
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyse import load, style, logx

NORTH, SOUTH = '1493p527', '0090p262'


def table(df, brick):
    d = df[df.brick == brick].copy()
    d['resp_mean'] = [np.mean(r) if len(r) else np.nan for r in d.resp_noisy]
    d['resp_err'] = [np.std(r) / np.sqrt(len(r)) if len(r) > 1 else np.nan for r in d.resp_noisy]
    d['frac_exp'] = [np.mean([t == 'EXP' for t in ty]) for ty in d.types]
    return d.set_index(['struct', 'res', 'snr'])[['fwhm_r', 'type0', 'aK', 'Rtot', 'resp_mean', 'resp_err', 'frac_exp', 'e1g0', 're0']]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--north', nargs='+', required=True)
    p.add_argument('--v2', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    new, err = load(a.north)
    v2, _ = load([a.v2])
    v2 = v2[(v2.brick == SOUTH) & v2.struct.isin(new.struct.unique())]
    N, S, V = table(new, NORTH), table(new, SOUTH), table(v2, SOUTH)
    J = N.join(S, lsuffix='_n', rsuffix='_s', how='inner').join(V.add_suffix('_v2'), how='left')
    J.to_csv(f'{a.out}/north_vs_south.csv')
    summ = dict(n_err=len(err), fwhm_r_north=float(N.fwhm_r.iloc[0]), fwhm_r_south=float(S.fwhm_r.iloc[0]))
    for st in J.index.get_level_values(0).unique():
        j = J.loc[st]
        ok = j.aK_n.notna() & j.aK_s.notna()
        okv = j.aK_s.notna() & j.aK_v2.notna()
        summ[st] = dict(
            n_cells=int(len(j)), n_both_kernels=int(ok.sum()),
            dlnaK_north_south_median=float(np.median(np.log(j.aK_n[ok] / j.aK_s[ok]))),
            dlnaK_north_south_maxabs=float(np.max(np.abs(np.log(j.aK_n[ok] / j.aK_s[ok])))),
            dRtot_north_south_median=float(np.median((j.Rtot_n - j.Rtot_s)[ok])),
            dRtot_north_south_maxabs=float(np.max(np.abs((j.Rtot_n - j.Rtot_s)[ok]))),
            type0_agree=float(np.mean(j.type0_n == j.type0_s)),
            dresp_noisy_median=float(np.nanmedian(j.resp_mean_n - j.resp_mean_s)),
            control_vs_v2_dlnaK_maxabs=float(np.max(np.abs(np.log(j.aK_s[okv] / j.aK_v2[okv])))) if okv.any() else None,
            control_vs_v2_dRtot_maxabs=float(np.max(np.abs((j.Rtot_s - j.Rtot_v2)[okv]))) if okv.any() else None,
            control_vs_v2_type0_agree=float(np.mean(j.type0_s == j.type0_v2)),
        )
    json.dump(summ, open(f'{a.out}/north_summary.json', 'w'), indent=1)
    print(json.dumps(summ, indent=1))

    style()
    structs = list(J.index.get_level_values(0).unique())
    fig, axs = plt.subplots(2, len(structs), figsize=(4.6 * len(structs), 7), squeeze=False, sharex=True)
    snrs = sorted(J.index.get_level_values(2).unique())
    cm = plt.get_cmap('viridis')
    for c, st in enumerate(structs):
        j = J.loc[st].reset_index()
        for i, sn in enumerate(snrs):
            q = j[j.snr == sn].sort_values('res')
            col = cm(i / max(1, len(snrs) - 1))
            axs[0, c].plot(q.res, q.aK_s, color=col, lw=1.4, label=f'S/N {sn:g}')
            axs[0, c].plot(q.res, q.aK_n, color=col, lw=0, marker='o', ms=4)
            axs[1, c].plot(q.res, q.Rtot_s, color=col, lw=1.4)
            axs[1, c].plot(q.res, q.Rtot_n, color=col, lw=0, marker='o', ms=4)
        axs[0, c].set_title(st)
        logx(axs[1, c], [0.35, 0.5, 1, 2, 4, 8])
        axs[1, c].set_xlabel('res = r_half / PSFSIZE_R')
    axs[0, 0].set_ylabel('measured radius a_K / r_half')
    axs[1, 0].set_ylabel('total response R_tot')
    axs[0, 0].legend(fontsize=8, title='line: DECam 0090p262\ndots: 90Prime/Mosaic3 1493p527', title_fontsize=8)
    fig.tight_layout()
    fig.savefig(f'{a.out}/fig_north.png', dpi=150)


if __name__ == '__main__':
    main()
