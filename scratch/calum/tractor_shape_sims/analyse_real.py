"""Real (COSMOS) discs through DR10: where the Tractor reads them, which model it picks, and whether the
size verdict survives a kernel made from real morphologies.

    DESW=runs/desweight_v2.json python analyse_real.py runs/real_discs.jsonl --v2 runs/grid_v2_decals.jsonl runs/grid_v2_des.jsonl --out <dir>

Per configuration the kernel is kept as analyse.load keeps parametric ones: the converged refit must stay
on the catalogue solution (e within 0.01, r_e within 10 %), and its total must agree with the paired-noise
response through the whole pipeline (within 0.1 or 3 sigma). The population kernel at (res, S/N) is the
mean over galaxies whose noiseless fit is in the disc class, as the data sample is.
"""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import analyse as A


def load_real(f):
    recs, errs = [], []
    for line in open(f):
        d = json.loads(line)
        if 'error' in d:
            errs.append(d)
            continue
        nl, kb = d['noiseless'], d.get('kernel_base', {})
        r = dict(ident=d['ident'], res=d['res'], snr=d['snr_target'], eps0=d['eps0'], type0=nl['type'],
                 n0=nl.get('sersic', np.nan), cls0=A.struct_class(nl['type'], nl.get('sersic', np.nan)),
                 e0=np.hypot(nl.get('e1g', np.nan), nl.get('e2g', np.nan)), fwhm_r=d['fwhm_r'], **d['meta'])
        ok = ('K' in d and d.get('mask_npix', {}).get('centre_in', True) and 'e1g' in kb
              and abs(kb['e1g'] - nl['e1g']) <= 0.01 and abs(np.log(kb['re'] / nl['re'])) <= 0.1)
        resp = []
        ideal = (1 - d['eps0'] ** 2, 1 + d['eps0'] ** 2)
        types = []
        for z in d['noisy']:
            types.append(A.struct_class(z['0']['type'], z['0']['sersic']))
            p, m = z['p'], z['m']
            if p['type'] in ('EXP', 'DEV', 'SER') and m['type'] in ('EXP', 'DEV', 'SER'):
                c = 'e1g' if z['dir'] == 0 else 'e2g'
                resp.append((p[c] - m[c]) / (2 * 0.05) / ideal[z['dir']])
        r['resp_noisy'] = np.mean(resp) if resp else np.nan
        r['frac_disc_noisy'] = np.mean([t == 'disc' for t in types]) if types else np.nan
        r['k'] = None
        if ok:
            K = np.array(d['K'])
            k = 0.5 * (K[:, 0, 0] + K[:, 1, 1])
            if len(resp) > 1:
                dr = k.sum() - np.mean(resp)
                ok = not (abs(dr) > 0.1 and abs(dr) > 3 * np.std(resp) / np.sqrt(len(resp)))
            # a refit that never leaves its start (SER on the n = 0.5 bound) gives K = 0 in every shell; erratic
            # noisy fits can let it through the check above (found 30 Nov: 7 CANDELS kernels, 1 COSMOS disc)
            ok = ok and k.sum() >= 0.05  # (also drops R_tot < 0, whose a_K would be meaningless)
            if ok:
                r['k'] = k
        r['kernel_dropped'] = ('K' in d) and r['k'] is None
        r['Rtot'] = r['k'].sum() if r['k'] is not None else np.nan
        nodes = np.array(d['nodes'])
        r['aK'] = float(np.exp((r['k'] * np.log(nodes)).sum() / r['k'].sum())) if r['k'] is not None else np.nan
        recs.append(r)
    return pd.DataFrame(recs), errs, nodes


def main():
    p = argparse.ArgumentParser()
    p.add_argument('real')
    p.add_argument('--v2', nargs='+', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--brick', default='0267p062')
    p.add_argument('--cat', default='/scratch/cmurray/tractor_sims/cat/lsx_subsample.parquet')
    p.add_argument('--szd', default='/scratch/cmurray/ia_l11/des/unmatched/size_z_decline/szd_fits.json')
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    A.style()
    df, errs, nodes = load_real(a.real)
    v2, _ = A.load(a.v2)
    ress, snrs = sorted(df.res.unique()), sorted(df.snr.unique())
    an = v2[(v2.brick == a.brick) & (v2.struct == 'exp_q50') & v2.res.isin(ress) & v2.snr.isin(snrs)].set_index(['res', 'snr'])
    summ = dict(n_configs=len(df), n_errors=len(errs), n_galaxies=int(df.ident.nunique()),
                kernels_dropped=int(df.kernel_dropped.sum()), kernels_kept=int(df.k.notna().sum()))
    # population summaries per cell (disc-class noiseless fits)
    rows = []
    for (res, snr), g in df.groupby(['res', 'snr']):
        gd = g[(g.cls0 == 'disc') & g.k.notna()]
        km = np.mean(np.vstack(gd.k.to_numpy()), 0) if len(gd) else None
        rows.append(dict(res=res, snr=snr, n=len(g), n_disc_kernel=len(gd),
                         f_disc=float(np.mean(g.cls0 == 'disc')), f_rex=float(np.mean(g.type0 == 'REX')),
                         f_spheroid=float(np.mean(g.cls0 == 'spheroid')), f_intermediate=float(np.mean(g.cls0 == 'intermediate')),
                         aK_med=float(np.median(gd.aK)) if len(gd) else np.nan,
                         aK_p16=float(np.percentile(gd.aK, 16)) if len(gd) else np.nan,
                         aK_p84=float(np.percentile(gd.aK, 84)) if len(gd) else np.nan,
                         aK_meank=float(np.exp((km * np.log(nodes)).sum() / km.sum())) if km is not None else np.nan,
                         Rtot_mean=float(km.sum()) if km is not None else np.nan,
                         Rtot_p16=float(np.percentile(gd.Rtot, 16)) if len(gd) else np.nan,
                         Rtot_p84=float(np.percentile(gd.Rtot, 84)) if len(gd) else np.nan,
                         aK_exp=float(an.aK.get((res, snr), np.nan)), Rtot_exp=float(an.Rtot.get((res, snr), np.nan)),
                         k=km))
    P = pd.DataFrame(rows)
    P.drop(columns='k').to_csv(out / 'real_cells.csv', index=False)
    df.drop(columns='k').to_csv(out / 'real_configs.csv', index=False)
    ok = P.aK_meank.notna() & P.aK_exp.notna()
    summ['dlnaK_real_vs_exp'] = dict(median=float(np.median(np.log(P.aK_meank / P.aK_exp)[ok])),
                                     range=[float(np.min(np.log(P.aK_meank / P.aK_exp)[ok])), float(np.max(np.log(P.aK_meank / P.aK_exp)[ok]))])
    summ['dRtot_real_vs_exp'] = dict(median=float(np.median((P.Rtot_mean - P.Rtot_exp)[ok])),
                                     range=[float(np.min((P.Rtot_mean - P.Rtot_exp)[ok])), float(np.max((P.Rtot_mean - P.Rtot_exp)[ok]))])
    summ['aK_galaxy_spread_dex'] = float(np.nanmedian(np.log10(P.aK_p84 / P.aK_p16) / 2))

    # ---- figures: kernel radius and response against res; model classes against res
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    cm = plt.get_cmap('viridis')
    for i, sn in enumerate(snrs):
        q = P[P.snr == sn].sort_values('res')
        col = cm(i / max(1, len(snrs) - 1))
        axs[0].plot(q.res, q.aK_exp, color=col, lw=1.2, ls='--')
        axs[0].plot(q.res, q.aK_meank, color=col, lw=2, label=f'S/N {sn:g}')
        if sn == 120:
            axs[0].fill_between(q.res, q.aK_p16, q.aK_p84, color=col, alpha=0.18, lw=0)
        axs[1].plot(q.res, q.Rtot_exp, color=col, lw=1.2, ls='--')
        axs[1].plot(q.res, q.Rtot_mean, color=col, lw=2)
    axs[0].set_ylabel('measured radius a_K / r_half')
    axs[1].set_ylabel('total response R_tot')
    axs[0].legend(fontsize=8, title=f'solid: {df.ident.nunique()} COSMOS {out.name} (mean disc-class kernel)\ndashed: exp disc q 0.5\nband: 16–84 % of galaxies, S/N 120', title_fontsize=7.5, loc='upper left', bbox_to_anchor=(0.0, -0.18), ncol=3)
    q = P.groupby('res')[['f_disc', 'f_intermediate', 'f_spheroid', 'f_rex']].mean()
    for c, lab, col in (('f_disc', 'disc (EXP, SER n < 1.5)', '#1b64be'), ('f_intermediate', 'intermediate SER', '#6aabf1'),
                        ('f_spheroid', 'spheroid (DEV, SER n≥2.5)', '#b4501b'), ('f_rex', 'REX (no shape)', '#9a9a9a')):
        axs[2].plot(q.index, q[c], color=col, lw=2, label=lab)
    axs[2].set_ylabel('fraction of galaxies (noiseless fit, all S/N)')
    axs[2].legend(fontsize=8, loc='upper left', bbox_to_anchor=(1.0, 1.0))
    for ax in axs:
        A.logx(ax, [0.5, 1, 2, 4])
        ax.set_xlabel('res = r_half / PSFSIZE_R')
    fig.tight_layout()
    fig.savefig(out / 'fig_real_kernels.png', dpi=150)

    # ---- consequence: the real mean kernel in place of the analytic one
    cat = pd.read_parquet(a.cat)
    fw = {b: float(v2[v2.brick == b].fwhm_r.iloc[0]) for b in A.DECALS}
    res_rows = []
    for tag, kfun in (('real', lambda r: r.k), ('exp_q50_subgrid', None)):
        rr = []
        for r in P.itertuples():
            k = r.k if tag == 'real' else (an.k.get((r.res, r.snr)) if (r.res, r.snr) in an.index else None)
            for b in A.DECALS:  # seeing acts through res (v2: bricks agree to <= 0.05)
                rr.append(dict(brick=b, struct=tag, res=r.res, snr=r.snr, fwhm_r=fw[b], k=k, nodes=nodes))
        Dg = pd.DataFrame(rr)
        D, fits = A.consequence(Dg, cat, a.szd, out, tag)
        summ['chi2_' + tag] = {m: round(f['chi2'], 2) for m, f in fits.items()}
        res_rows.append((tag, D))
    json.dump(summ, open(out / 'real_summary.json', 'w'), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
