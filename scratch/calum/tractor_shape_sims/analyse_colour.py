"""Colour gradients: do a_K, R_tot, SHAPE_R and the size verdict move when the truth's light is bluer
outside and its colours are those of each LSx z bin? Runs in the intrinsic_alignments venv on nibi.

    python analyse_colour.py --grid runs/grid_colour.jsonl --v2 runs/grid_v2_decals.jsonl --out colour/

Structures (tsims/experiment.py): exp_z{k} (q 0.5 disc in z-bin-k colours, no gradient), cgexp_z{k}
(the same disc with r_e and n changing with wavelength, beta from van der Wel et al. 2014 Eq. 1 at the
bin's median z and M*), cgtwist_z{k} (twist30 with that gradient), bd30_z{k} (bd30 with bulge = red-galaxy
and disc = blue-disc colours of bin k). Baselines from grid v2: exp_q50, twist30, bd30.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import analyse as A
from tsims.experiment import ZBIN, LAM, beta_vdw

BRICK = '0267p062'  # median DECaLS brick for the figures
FAM = {'disc': ['exp_q50', 'exp_z0', 'exp_z2', 'cgexp_z0', 'cgexp_z1', 'cgexp_z2'],
       'twist': ['twist30', 'cgtwist_z0', 'cgtwist_z2'],
       'bd30': ['bd30', 'bd30_z0', 'bd30_z2']}
NAME = dict(exp_q50='v2 disc (one colour)', exp_z0='z0 colours', exp_z2='z2 colours',
            cgexp_z0='gradient, z0', cgexp_z1='gradient, z1', cgexp_z2='gradient, z2',
            twist30='v2 twist (one colour)', cgtwist_z0='twist + gradient, z0', cgtwist_z2='twist + gradient, z2',
            bd30='v2 bd30', bd30_z0='bd30, z0 colours', bd30_z2='bd30, z2 colours')
LS = dict(exp_q50='-', twist30='-', bd30='-')


def per_z_kernel(df, structs):
    """kfun for consequence: galaxies in z bin k take structs[k]'s kernel map; a missing bin (None)
    takes the mean of its neighbours' kernels."""
    maps = {k: A.KernelMap(df, s) for k, s in enumerate(structs) if s is not None}

    def kfun(gal):
        args = (gal.res.to_numpy(), gal.snr_r.to_numpy(), gal.PSFSIZE_R.to_numpy(), A.is_north(gal.ra, gal.dec))
        K = {k: m(*args) for k, m in maps.items()}
        zb = gal.z_bin.to_numpy()
        out = np.zeros_like(next(iter(K.values())))
        for k in range(3):
            kk = K[k] if k in K else 0.5 * (K[k - 1] + K[k + 1])
            out[zb == k] = kk[zb == k]
        return out
    return kfun


def shape_r_ratio(df, struct):
    """Median noiseless SHAPE_R / r-band r_half over the resolved cells (res >= 1) of a structure."""
    r = df[(df.struct == struct) & (df.res >= 1.0) & df.type0.isin(['EXP', 'SER', 'DEV'])]
    return float(np.median(r.re0 / r.r_half))


def rest5000(df, cgs):
    """R_alt for consequence: each galaxy's radius moved to rest-frame 5000 A. SHAPE_R is taken to be
    f_k x the r-band size (f_k from the colour-gradient sims of its bin), the r band samples
    6420 / (1 + z) A, and R_e scales as lambda^beta with beta = beta_vdw(z, log M*) per galaxy."""
    f = {k: shape_r_ratio(df, s) for k, s in enumerate(cgs)}

    def R_alt(gal):
        print('rest5000: galaxies without log M* (beta = 0):', int(gal.logM.isna().sum()), 'of', len(gal))
        z = gal.z_est.to_numpy()
        beta = np.array([beta_vdw(zz, m) for zz, m in zip(z, gal.logM.to_numpy())])
        fk = np.array([f[k] for k in gal.z_bin.to_numpy()])
        return gal.R.to_numpy() / fk * (5000.0 * (1 + z) / LAM['r']) ** beta
    return R_alt, f


def fig_kernel_summary(df, out, snr=120):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 3, figsize=(11.5, 9.5), sharex=True)
    pal = ['#191919', '#257de0', '#f47230', '#00b894', '#6a4ce2', '#ee7fac']
    for j, (fam, ss) in enumerate(FAM.items()):
        for i, s in enumerate(ss):
            r = df[(df.struct == s) & (df.brick == BRICK) & (df.snr == snr)].sort_values('res')
            if not len(r):
                continue
            kw = dict(color=pal[i], marker='o', ms=3.5, lw=1.6, ls=LS.get(s, '-'), label=NAME[s])
            if s in LS:
                kw.update(lw=2.6, alpha=0.45, marker=None)
            axs[0, j].plot(r.res, r.aK, **kw)
            axs[1, j].plot(r.res, r.Rtot, **kw)
            axs[2, j].plot(r.res, r.re0 / r.r_half, **kw)
        axs[0, j].set_title(fam, fontsize=10)
        axs[0, j].legend(fontsize=7, frameon=False)
    for ax in axs.ravel():
        A.logx(ax, [0.25, 0.5, 1, 2, 4, 8])
    axs[0, 0].set_ylabel('measured radius a_K / r_half(r)')
    axs[1, 0].set_ylabel('total response R_tot')
    axs[2, 0].set_ylabel('SHAPE_R / r_half(r)')
    for ax in axs[2]:
        ax.set_xlabel('res = r_half / FWHM')
    fig.suptitle(f'Colour gradients: where DR10 reads the shape, how strongly, and its size (brick {BRICK}, S/N {snr}); '
                 'faint thick lines: one-colour v2 truths', fontsize=9.5)
    fig.tight_layout()
    fig.savefig(out / 'figC1_colour_kernels.png', dpi=150)
    plt.close(fig)


def fig_bands(rows, out):
    """Per-band light distribution in shells and S/N^2 share of each band, for the gradient discs at res 2."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(11.5, 3.4))
    bc = dict(g='#00b894', r='#f47230', i='#ee7fac', z='#6a4ce2')
    for ax, s in zip(axs, ['cgexp_z0', 'cgexp_z1', 'cgexp_z2']):
        d = rows.get(s)
        if d is None:
            continue
        nodes = np.array(d['nodes'])
        for b, lf in d['light_frac_band'].items():
            ax.plot(nodes, lf, color=bc[b], marker='o', ms=3, label=f"{b}: {100 * d['snr2_band'][b]:.0f}% of S/N²")
        A.logx(ax, [0.25, 0.5, 1, 2, 4])
        ax.set_title(NAME[s], fontsize=9.5)
        ax.set_xlabel('a / r_half(r)')
        ax.legend(fontsize=7, frameon=False)
    axs[0].set_ylabel('light fraction per shell')
    fig.tight_layout()
    fig.savefig(out / 'figC2_band_light.png', dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--grid', nargs='+', required=True)
    p.add_argument('--v2', nargs='+', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--cat', default='/scratch/cmurray/tractor_sims/cat/lsx_subsample.parquet')
    p.add_argument('--szd', default='/scratch/cmurray/ia_l11/des/unmatched/size_z_decline/szd_fits.json')
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    A.style()
    dfc, errs = A.load(a.grid)
    dv, _ = A.load(a.v2)
    dv = dv[dv.struct.isin(['exp_q50', 'twist30', 'bd30']) & dv.brick.isin(list(A.DECALS))]
    df = pd.concat([dv, dfc], ignore_index=True)
    print(len(dfc), 'colour configurations,', len(errs), 'errors')
    for e in errs[:3]:
        print(e['struct'], e['res'], e['snr_target'], e['error'][-400:])
    # raw per-band diagnostics at res 2, S/N 120, median brick
    rows = {}
    for f in a.grid:
        for line in open(f):
            d = json.loads(line)
            if 'error' not in d and d['brick'] == BRICK and d['res'] == 2.0 and d['snr_target'] == 120:
                rows[d['struct']] = d
    tab = df.drop(columns=['nodes', 'light', 'k', 'K', 'iso_a', 'iso_e', 'types', 'classes', 'res_meas', 'resp_noisy'])
    tab['resp_noisy_mean'] = [np.mean(x) if len(x) else np.nan for x in df.resp_noisy]
    tab['f_disc'] = [np.mean([y == 'disc' for y in c]) for c in df.classes]
    tab.to_csv(out / 'colour_summary.csv', index=False)
    fig_kernel_summary(df, out)
    fig_bands(rows, out)

    # differences against the one-colour baselines, over the cells both have kernels for
    diffs = {}
    for fam, ss in FAM.items():
        base = df[df.struct == ss[0]].set_index(['brick', 'res', 'snr'])
        for s in ss[1:]:
            t = df[df.struct == s].set_index(['brick', 'res', 'snr'])
            j = t.join(base, rsuffix='_b', how='inner')
            j = j[np.isfinite(j.aK) & np.isfinite(j.aK_b)]
            if not len(j):
                continue
            dl = np.log(j.aK / j.aK_b)
            diffs[s] = dict(vs=ss[0], n=len(j), dln_aK_med=float(np.median(dl)), dln_aK_p5_95=np.percentile(dl, [5, 95]).tolist(),
                            dRtot_med=float(np.median(j.Rtot - j.Rtot_b)),
                            dln_shape_r_med=float(np.nanmedian(np.log(j.re0 / j.re0_b))),
                            shape_r_over_rhalf=shape_r_ratio(df, s),
                            n_dropped=int(df[(df.struct == s)].kernel_off_catalogue.sum()))
    print(json.dumps(diffs, indent=1))

    # consequence: the size verdict with each z bin's own colour kernel, and with rest-5000 A radii
    cat = pd.read_parquet(a.cat)
    res = {}
    sets = {'exp_q50 (v2)': (None, 'exp_q50'),
            'exp, z colours': (['exp_z0', None, 'exp_z2'], 'exp_z0'),
            'exp + gradient': (['cgexp_z0', 'cgexp_z1', 'cgexp_z2'], 'cgexp_z0'),
            'twist + gradient': (['cgtwist_z0', None, 'cgtwist_z2'], 'cgtwist_z0'),
            'bd30, z colours': (['bd30_z0', None, 'bd30_z2'], 'bd30_z0')}
    R_alt, fk = rest5000(df, ['cgexp_z0', 'cgexp_z1', 'cgexp_z2'])
    # The bd truths' isophotal r_half was found on a 0.02 R_unit grid, where the point-sampled bulge
    # cusp pulls it in: converged (0.0067) it is 0.80 (bd30) and 0.94 (bd10), not 0.706 and 0.908.
    # A cell labelled (res, r_half) is then a galaxy of true res x RH and shells at a / (RH r_half_true).
    RH = dict(bd30=0.80 / 0.706)
    rl = df[df.struct == 'bd30'].copy()
    rl['struct'] = 'bd30_relab'
    rl['res'] = rl.res * RH['bd30']
    rl['nodes'] = [np.asarray(n) / RH['bd30'] for n in rl.nodes]
    df = pd.concat([df, rl], ignore_index=True)
    sets['bd30 relabelled r_half'] = (None, 'bd30_relab')
    sets['bd30 (v2)'] = (None, 'bd30')
    for name, (zs, s0) in sets.items():
        if not (df.struct == s0).any():
            continue
        kf = per_z_kernel(df, zs) if zs else None
        tag = name.replace(' ', '_').replace(',', '').replace('+', 'plus').replace('(', '').replace(')', '')
        D, fits = A.consequence(df, cat, a.szd, out, struct=s0, kfun=kf, R_alt=R_alt)
        (out / f'consequence_{s0}.json').rename(out / f'consequence_{tag}.json')
        (out / f'consequence_cells_{s0}.csv').rename(out / f'consequence_cells_{tag}.csv')
        res[name] = {m: (round(f['chi2'], 2), f['dof']) for m, f in fits.items()}
        res[name]['cells_aK'] = [round(x, 3) for x in D.aK]
        res[name]['cells_Rtot'] = [round(x, 3) for x in D.Rtot]
    res['shape_r_over_rhalf_per_bin'] = fk
    print(json.dumps(res, indent=1))
    json.dump(dict(diffs=diffs, consequence=res, zbin=ZBIN), open(out / 'colour_summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
