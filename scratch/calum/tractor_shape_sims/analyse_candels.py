"""Four-band CANDELS truths through DR10, against the same galaxies drawn with one image in every band
(their rest-r image, their own colours): does real colour structure move where DR10 reads the shape,
the response, the REX-edge selection response, or the size verdict? Runs in the intrinsic_alignments venv.

    DESW=runs/desweight_v2.json python analyse_candels.py --multi cand_multi.jsonl --mono cand_mono.jsonl \
        --truth <truth dir> --v2 runs/grid_v2_decals.jsonl runs/grid_v2_des.jsonl --real runs/real_discs.jsonl --out <dir>

Kernels are kept as analyse_real keeps them (converged refit on the catalogue solution, total within 0.1 or
3 sigma of the paired-noise response). The population kernel of LSx bin k at (res, S/N) is the mean over that
bin's galaxies whose noiseless fit is in the disc class. The REX-edge response is boundary_analyse's
metacal-style ratio T / F over noisy pairs whose unsheared fit is a disc: T counts a sheared side that left
the disc class as e = 0, F keeps only pairs with both sides in the class.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import analyse as A
from analyse_real import load_real

EPS = 0.05


def crossing(p):
    """R where the size model's piecewise-linear (in ln R) A(R) first changes sign (boundary_consequence)."""
    xs, p = np.log([2.5, 4.0, 6.0, 9.0, 14.0]), np.asarray(p)
    for i in range(len(p) - 1):
        if p[i] * p[i + 1] < 0:
            return float(np.exp(xs[i] + (xs[i + 1] - xs[i]) * p[i] / (p[i] - p[i + 1])))
    return None


def pairs(f):
    """One row per noisy pair: config, direction, unsheared class, T and F contributions."""
    rows = []
    for line in open(f):
        d = json.loads(line)
        if 'error' in d:
            continue
        ideal = (1 - d['eps0'] ** 2, 1 + d['eps0'] ** 2)
        for j, z in enumerate(d['noisy']):
            c0 = A.struct_class(z['0']['type'], z['0']['sersic'])
            if c0 != 'disc':
                continue
            c = 'e1g' if z['dir'] == 0 else 'e2g'
            ep = z['p'][c] if A.struct_class(z['p']['type'], z['p']['sersic']) == 'disc' else 0.0
            em = z['m'][c] if A.struct_class(z['m']['type'], z['m']['sersic']) == 'disc' else 0.0
            both = (A.struct_class(z['p']['type'], z['p']['sersic']) == 'disc') and (A.struct_class(z['m']['type'], z['m']['sersic']) == 'disc')
            left = [s for s in ('p', 'm') if A.struct_class(z[s]['type'], z[s]['sersic']) != 'disc']
            rows.append(dict(ident=d['ident'], res=d['res'], snr=d['snr_target'], zbin=d['meta'].get('zbin', -1), j=j, dir=z['dir'],
                             T=(ep - em) / (2 * EPS) / ideal[z['dir']], both=both,
                             F=((z['p'][c] - z['m'][c]) / (2 * EPS) / ideal[z['dir']]) if both else np.nan,
                             rex_side='REX' in (z['p']['type'], z['m']['type']), n_left=len(left)))
    return pd.DataFrame(rows)


def tf(P, boot=300, seed=0):
    """T / F with a bootstrap over galaxies."""
    if not len(P):
        return np.nan, np.nan
    r0 = P['T'].mean() / P.loc[P.both, 'F'].mean()
    ids = P.ident.unique()
    rng = np.random.default_rng(seed)
    g = {i: P[P.ident == i] for i in ids}
    bs = []
    for _ in range(boot):
        Q = pd.concat([g[i] for i in rng.choice(ids, len(ids))])
        bs.append(Q['T'].mean() / Q.loc[Q.both, 'F'].mean())
    return float(r0), float(np.std(bs))


def snr2(f):
    out = {}
    for line in open(f):
        d = json.loads(line)
        if 'error' not in d:
            out[(d['ident'], d['res'], d['snr_target'])] = d.get('snr2_band', {})
    return out


def pop(df, nodes):
    rows = []
    for (zb, res, snr), g in df.groupby(['zbin', 'res', 'snr']):
        gd = g[(g.cls0 == 'disc') & g.k.notna()]
        km = np.mean(np.vstack(gd.k.to_numpy()), 0) if len(gd) else None
        rows.append(dict(zbin=zb, res=res, snr=snr, n=len(g), n_disc_kernel=len(gd), f_disc=float(np.mean(g.cls0 == 'disc')),
                         f_rex=float(np.mean(g.type0 == 'REX')), f_spheroid=float(np.mean(g.cls0 == 'spheroid')),
                         f_intermediate=float(np.mean(g.cls0 == 'intermediate')),
                         aK_meank=float(np.exp((km * np.log(nodes)).sum() / km.sum())) if km is not None else np.nan,
                         Rtot_mean=float(km.sum()) if km is not None else np.nan, k=km))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--multi', required=True)
    p.add_argument('--mono', default=None, help='one-image control grid; without it the paired and mono parts are skipped')
    p.add_argument('--truth', required=True)
    p.add_argument('--v2', nargs='+', required=True)
    p.add_argument('--real', default=None, help='COSMOS one-band real-disc grid (analyse_real input), for reference')
    p.add_argument('--out', required=True)
    p.add_argument('--brick', default='0267p062')
    p.add_argument('--no-consequence', action='store_true')
    p.add_argument('--prod', default=None, help='run_prod output prefix (<prefix>_{multi,mono}.jsonl): production-fit kernels fill dropped ones')
    p.add_argument('--cat', default='/scratch/cmurray/tractor_sims/cat/lsx_subsample.parquet')
    p.add_argument('--szd', default='/scratch/cmurray/ia_l11/des/unmatched/size_z_decline/szd_fits.json')
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    A.style()
    meta = {m['ident']: m for m in json.load(open(f'{a.truth}/meta.json'))}
    M, errM, nodes = load_real(a.multi)
    O, errO = (load_real(a.mono)[:2]) if a.mono else (None, [])
    sets = (('multi', M),) + ((('mono', O),) if a.mono else ())
    for _, df in sets:
        df['zbin'] = df.ident.map(lambda i: meta[i]['zbin'])
        df['k_src'] = np.where(df.k.notna(), 'refit', '')
    prodsum = {}
    kept_refit = {t: int(df.k.notna().sum()) for t, df in sets}
    if a.prod:
        from analyse_prod import load_prod
        for tag, df in sets:
            P, perr = load_prod(f'{a.prod}_{tag}.jsonl')
            P = P.set_index(['ident', 'res', 'snr'])
            ctl = P[(P.role == 'control') & P.k.notna()]
            ix = df.set_index(['ident', 'res', 'snr'])
            both = [i for i in ctl.index if i in ix.index and ix.loc[i, 'k'] is not None]
            d_r = [float(np.sum(ctl.loc[i, 'k']) - np.sum(ix.loc[i, 'k'])) for i in both]
            d_a = [float(np.log(ctl.loc[i, 'aK'] / ix.loc[i, 'aK'])) for i in both]
            dr = P[P.k.notna()]  # fills only configurations without a kept refit kernel (a control can be a frozen refit)
            ks = list(df.k)
            src = list(df.k_src)
            pos = {i: n for n, i in enumerate(zip(df.ident, df.res, df.snr))}
            for i in dr.index:
                if i in pos and ks[pos[i]] is None:
                    ks[pos[i]], src[pos[i]] = dr.loc[i, 'k'], 'prod'
            df['k'], df['k_src'] = ks, src
            df['Rtot'] = [np.sum(k) if k is not None else np.nan for k in df.k]
            df['aK'] = [float(np.exp(np.sum(k * np.log(nodes)) / np.sum(k))) if k is not None and np.sum(k) > 0 else np.nan for k in df.k]
            prodsum[tag] = dict(n=len(P), errors=len(perr), dropped_recovered=f"{int(((P.role == 'dropped') & P.k.notna()).sum())}/{int((P.role == 'dropped').sum())}",
                                filled=int((df.k_src == 'prod').sum()),
                                control_n=len(both), control_dRtot_med=float(np.median(d_r)) if d_r else np.nan,
                                control_dlnaK_med=float(np.median(d_a)) if d_a else np.nan,
                                control_dlnaK_p16_84=np.percentile(d_a, [16, 84]).tolist() if d_a else [])
    summ = dict(n_galaxies=int(M.ident.nunique()), n_configs={t: len(df) for t, df in sets}, n_errors=dict(multi=len(errM), mono=len(errO)),
                kernels_kept=kept_refit,
                kernels_dropped={t: int(df.kernel_dropped.sum()) for t, df in sets},
                kernels_after_prod={t: int(df.k.notna().sum()) for t, df in sets}, prod=prodsum,
                truths=dict(z_C={k: [round(min(m['z_C'] for m in meta.values() if m['zbin'] == k), 2),
                                     round(max(m['z_C'] for m in meta.values() if m['zbin'] == k), 2)] for k in range(3)},
                            logM_median={k: float(np.median([m['logM'] for m in meta.values() if m['zbin'] == k])) for k in range(3)},
                            g_r_median={k: float(np.median([-2.5 * np.log10(m['col']['g']) for m in meta.values() if m['zbin'] == k])) for k in range(3)},
                            r_z_median={k: float(np.median([2.5 * np.log10(m['col']['z']) for m in meta.values() if m['zbin'] == k])) for k in range(3)},
                            colour_vs_catalogue_mag=float(np.median([abs(2.5 * np.log10(m['col'][b] / m['col_cat'][b])) for m in meta.values() for b in 'giz'])),
                            snr_half_r_median=float(np.median([m['snr_half_r'] for m in meta.values()])),
                            rhalf_over_taper_median=float(np.median([m['rhalf_over_taper'] for m in meta.values()]))))

    if a.mono:
        # ---- paired per configuration: four-band minus one-image
        J = M.set_index(['ident', 'res', 'snr']).join(O.set_index(['ident', 'res', 'snr']), rsuffix='_o', how='inner')
        J = J.reset_index()
        both = J.k.notna() & J.k_o.notna()
        J['dlnaK'] = np.where(both, np.log(J.aK / J.aK_o), np.nan)
        J['dRtot'] = np.where(both, J.Rtot - J.Rtot_o, np.nan)
        J['class_changed'] = J.cls0 != J.cls0_o
        S2 = snr2(a.multi)
        J['g_share'] = [S2.get((i, r, s), {}).get('g', np.nan) for i, r, s in zip(J.ident, J.res, J.snr)]
        J['z_share'] = [S2.get((i, r, s), {}).get('z', np.nan) for i, r, s in zip(J.ident, J.res, J.snr)]
        J.drop(columns=['k', 'k_o']).to_csv(out / 'candels_pairs.csv', index=False)
        pz = {}
        for zb in range(3):
            q = J[(J.zbin == zb) & both & J.dlnaK.notna()]  # a production kernel with R_tot <= 0 has no a_K
            if not len(q):
                pz[zb] = dict(n=0)
                continue
            pz[zb] = dict(n=int(len(q)), dlnaK_med=float(np.median(q.dlnaK)), dlnaK_p5_95=np.percentile(q.dlnaK, [5, 95]).tolist(),
                          dlnaK_mean=float(q.dlnaK.mean()), dlnaK_sem=float(q.dlnaK.std() / np.sqrt(q.ident.nunique())),
                          dlnaK_galaxy_mean=float(q.groupby('ident').dlnaK.median().mean()),
                          dlnaK_galaxy_sem=float(q.groupby('ident').dlnaK.median().std() / np.sqrt(q.ident.nunique())),
                          dRtot_med=float(np.median(q.dRtot)), dRtot_p5_95=np.percentile(q.dRtot, [5, 95]).tolist(),
                          class_changed=float(J[J.zbin == zb].class_changed.mean()),
                          g_share=float(J[J.zbin == zb].g_share.median()), z_share=float(J[J.zbin == zb].z_share.median()))
        summ['paired_multi_minus_mono'] = pz
        # by kernel source: refit/refit pairs share offsets, noise and fit; production jobs ran on their own dither
        # offsets (select_candels_prod seeds), and mixed pairs carry the production-minus-refit offset
        bysrc = {}
        for name, sel in (('refit/refit', (J.k_src == 'refit') & (J.k_src_o == 'refit')), ('prod/prod', (J.k_src == 'prod') & (J.k_src_o == 'prod')),
                          ('mixed', J.k_src != J.k_src_o)):
            bysrc[name] = {}
            for zb in range(3):
                q = J[sel & (J.zbin == zb) & both & J.dlnaK.notna()]
                g = q.groupby('ident').dlnaK.median()
                bysrc[name][zb] = dict(n=int(len(q)), dlnaK_galaxy_mean=float(g.mean()) if len(g) else np.nan,
                                       dlnaK_galaxy_sem=float(g.std() / np.sqrt(len(g))) if len(g) > 1 else np.nan,
                                       dRtot_med=float(q.dRtot.median()) if len(q) else np.nan)
        summ['paired_by_kernel_source'] = bysrc
        # per galaxy: which ones move (median over its configs)
        pg = J[both & J.dlnaK.notna()].groupby('ident').agg(dlnaK=('dlnaK', 'median'), dRtot=('dRtot', 'median'), zbin=('zbin', 'first')).reset_index()
        pg['z_C'] = pg.ident.map(lambda i: meta[i]['z_C'])
        pg['UV'] = pg.ident.map(lambda i: meta[i]['UV'])
        pg['VJ'] = pg.ident.map(lambda i: meta[i]['VJ'])
        pg.to_csv(out / 'candels_galaxies.csv', index=False)
        summ['galaxy_dlnaK_p5_50_95'] = np.percentile(pg.dlnaK, [5, 50, 95]).tolist()

    # ---- populations, against the exp disc and the COSMOS one-band real discs
    PM = pop(M, nodes)
    PO = pop(O, nodes) if a.mono else PM.iloc[:0]
    PM.drop(columns='k').to_csv(out / 'cells_multi.csv', index=False)
    if a.mono:
        PO.drop(columns='k').to_csv(out / 'cells_mono.csv', index=False)
    v2, _ = A.load(a.v2)
    an = v2[(v2.brick == a.brick) & (v2.struct == 'exp_q50')].set_index(['res', 'snr'])
    for P in (PM, PO):
        P['aK_exp'] = [float(an.aK.get((r, s), np.nan)) for r, s in zip(P.res, P.snr)]
        P['Rtot_exp'] = [float(an.Rtot.get((r, s), np.nan)) for r, s in zip(P.res, P.snr)]
    for tag, P in (('multi', PM),) + ((('mono', PO),) if a.mono else ()):
        ok = P.aK_meank.notna() & P.aK_exp.notna()
        summ[f'pop_{tag}_vs_exp'] = dict(dlnaK_med=float(np.median(np.log(P.aK_meank / P.aK_exp)[ok])) if ok.any() else np.nan,
                                          dRtot_med=float(np.median((P.Rtot_mean - P.Rtot_exp)[ok])) if ok.any() else np.nan,
                                          f_disc=float(P.f_disc.mean()), f_rex=float(P.f_rex.mean()),
                                          f_spheroid=float(P.f_spheroid.mean()), f_intermediate=float(P.f_intermediate.mean()))

    # ---- per galaxy: a_K relative to the exp disc at the same (res, S/N), against z_C, z_L and stretch
    kc = M[M.k.notna() & (M.cls0 == 'disc') & M.aK.notna()].copy()
    kc['aK_exp'] = [float(an.aK.get((r, s), np.nan)) for r, s in zip(kc.res, kc.snr)]
    kc['dln'] = np.log(kc.aK / kc.aK_exp)
    gm = kc.groupby('ident').agg(dln=('dln', 'median'), n=('dln', 'size')).reset_index()
    # small (res <= 1) and large (res >= 2) galaxies separately: the location model feeds on how a_K / a_K,exp
    # changes with res, which a median over all res hides
    for nm, sel in (('dln_small', kc.res <= 1.0), ('dln_large', kc.res >= 2.0)):
        gm[nm] = gm.ident.map(kc[sel].groupby('ident').dln.median())
    for c in ('zbin', 'z_C', 'z_L', 'stretch', 'logM', 'field', 'hst_id'):
        gm[c] = gm.ident.map(lambda i: meta[i].get(c))
    gm.to_csv(out / 'galaxy_aK_vs_exp.csv', index=False)
    byb = {}
    for zb in range(3):
        q = gm[gm.zbin == zb]
        byb[zb] = dict(n=int(len(q)), dlnaK_vs_exp_mean=float(q.dln.mean()) if len(q) else np.nan,
                       small=float(q.dln_small.mean()) if len(q) else np.nan, large=float(q.dln_large.mean()) if len(q) else np.nan,
                       sem=float(q.dln.std() / np.sqrt(len(q))) if len(q) > 1 else np.nan,
                       z_C_median=float(q.z_C.median()) if len(q) else np.nan, stretch_median=float(q.stretch.median()) if len(q) else np.nan)
    if len(gm) > 3:
        X = np.column_stack([np.ones(len(gm)), gm.z_C, gm.z_L])
        cf, *_ = np.linalg.lstsq(X, gm.dln, rcond=None)
        res_ = gm.dln - X @ cf
        cov = np.linalg.pinv(X.T @ X) * float(res_ @ res_) / max(len(gm) - 3, 1)
        byb['fit_dln_on_zC_zL'] = dict(coef=cf.tolist(), err=np.sqrt(np.diag(cov)).tolist())
    summ['galaxy_aK_vs_exp'] = byb

    if a.mono:
        # ---- REX edge
        TM, TO = pairs(a.multi), pairs(a.mono)
        rex = {}
        for name, sel in (('all', lambda P: P), ('z0', lambda P: P[P.zbin == 0]), ('z1', lambda P: P[P.zbin == 1]), ('z2', lambda P: P[P.zbin == 2]),
                          ('res<1', lambda P: P[P.res < 1]), ('res>=1', lambda P: P[P.res >= 1]),
                          ('snr<=60', lambda P: P[P.snr <= 60]), ('snr>=120', lambda P: P[P.snr >= 120])):
            if not (len(sel(TM)) and len(sel(TO))):
                continue
            rex[name] = dict(multi=tf(sel(TM)), mono=tf(sel(TO)), n_pairs=dict(multi=len(sel(TM)), mono=len(sel(TO))),
                             left_frac=dict(multi=float((sel(TM).n_left > 0).mean()), mono=float((sel(TO).n_left > 0).mean())))
        # paired: same noise, same galaxy
        k = ['ident', 'res', 'snr', 'j']
        TP = TM.merge(TO, on=k, suffixes=('', '_o'))
        rex['paired_T_minus'] = dict(mean=float((TP['T'] - TP['T_o']).mean()), sem=float((TP['T'] - TP['T_o']).groupby(TP.ident).mean().std() / np.sqrt(TP.ident.nunique())))
        summ['rex_edge_T_over_F'] = rex

    # ---- figure
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    pal = ['#257de0', '#f47230', '#00b894']
    for zb in range(3):
        for P, ls, lab in ((PM, '-', 'four-band'),) + (((PO, '--', 'one image'),) if a.mono else ()):
            q = P[(P.zbin == zb) & (P.snr == 120)].sort_values('res')
            axs[0].plot(q.res, q.aK_meank, color=pal[zb], ls=ls, lw=2, label=f'z{zb} {lab}')
            axs[1].plot(q.res, q.Rtot_mean, color=pal[zb], ls=ls, lw=2)
    q = PM[(PM.zbin == 0) & (PM.snr == 120)].sort_values('res')
    axs[0].plot(q.res, q.aK_exp, color='k', lw=1, ls=':', label='exp disc q 0.5')
    axs[1].plot(q.res, q.Rtot_exp, color='k', lw=1, ls=':')
    axs[0].set_ylabel('measured radius a_K / r_half(r)  (S/N 120)')
    axs[1].set_ylabel('total response R_tot  (S/N 120)')
    axs[0].legend(fontsize=7.5, ncol=2)
    for zb in range(3 if a.mono else 0):
        q = J[(J.zbin == zb) & both & J.dlnaK.notna()]  # a production kernel with R_tot <= 0 has no a_K
        if not len(q):
            continue
        g = q.groupby('res').dlnaK
        axs[2].errorbar(g.median().index * (1 + 0.03 * (zb - 1)), g.median(), yerr=[g.median() - g.quantile(0.16), g.quantile(0.84) - g.median()],
                        color=pal[zb], marker='o', ms=4, lw=1.5, capsize=2, label=f'z{zb}')
    axs[2].axhline(0, color='k', lw=0.8)
    axs[2].set_ylabel('Δ ln a_K, four-band − one image (same galaxy, same noise)')
    axs[2].legend(fontsize=8)
    for ax in axs:
        A.logx(ax, [0.5, 1, 2, 4])
        ax.set_xlabel('res = r_half(r) / PSFSIZE_R')
    fig.tight_layout()
    fig.savefig(out / 'fig_candels_kernels.png', dpi=150)

    if a.no_consequence:
        json.dump(summ, open(out / 'candels_summary.json', 'w'), indent=1, default=float)
        print(json.dumps(summ, indent=1, default=float))
        return
    # ---- consequence
    cat = pd.read_parquet(a.cat)
    fw = {b: float(v2[v2.brick == b].fwhm_r.iloc[0]) for b in A.DECALS}
    rows = []
    for tag, P in (('multi', PM),) + ((('mono', PO),) if a.mono else ()):
        for zb in range(3):
            for r in P[P.zbin == zb].itertuples():
                for b in A.DECALS:
                    rows.append(dict(brick=b, struct=f'{tag}_z{zb}', res=r.res, snr=r.snr, fwhm_r=fw[b], k=r.k, nodes=nodes))
        # all bins pooled: one kernel
        for (res, snr), g in (M if tag == "multi" else O).groupby(["res", "snr"]):
            gd = g[(g.cls0 == 'disc') & g.k.notna()]
            km = np.mean(np.vstack(gd.k.to_numpy()), 0) if len(gd) else None
            for b in A.DECALS:
                rows.append(dict(brick=b, struct=f'{tag}_all', res=res, snr=snr, fwhm_r=fw[b], k=km, nodes=nodes))
    if a.real:
        R_, _, _ = load_real(a.real)
        for (res, snr), g in R_.groupby(['res', 'snr']):
            gd = g[(g.cls0 == 'disc') & g.k.notna()]
            km = np.mean(np.vstack(gd.k.to_numpy()), 0) if len(gd) else None
            for b in A.DECALS:
                rows.append(dict(brick=b, struct='cosmos_real', res=res, snr=snr, fwhm_r=fw[b], k=km, nodes=nodes))
    for (res, snr) in sorted(set(zip(PM.res, PM.snr))):
        for b in A.DECALS:
            rows.append(dict(brick=b, struct='exp_q50_subgrid', res=res, snr=snr, fwhm_r=fw[b],
                             k=an.k.get((res, snr)) if (res, snr) in an.index else None, nodes=nodes))
    Dg = pd.DataFrame(rows)
    from analyse_colour import per_z_kernel
    cons = {}
    runs = [('exp_q50_subgrid', None), ('multi_all', None), ('mono_all', None),
            ('multi_z0', ['multi_z0', 'multi_z1', 'multi_z2']), ('mono_z0', ['mono_z0', 'mono_z1', 'mono_z2'])]
    if not a.mono:
        runs = [r for r in runs if not r[0].startswith('mono')]
    if a.real:
        runs.insert(1, ('cosmos_real', None))
    for s0, zs in runs:
        kf = per_z_kernel(Dg, zs) if zs else None
        tag = s0 if zs is None else s0.replace('_z0', '_perz')
        D, fits = A.consequence(Dg, cat, a.szd, out, struct=s0, kfun=kf)
        (out / f'consequence_{s0}.json').rename(out / f'consequence_{tag}.json')
        (out / f'consequence_cells_{s0}.csv').rename(out / f'consequence_cells_{tag}.csv')
        cons[tag] = {m: round(f['chi2'], 2) for m, f in fits.items()}
        cons[tag]['location_p'] = {m: [round(x, 2) for x in fits[m]['p']] for m in ('location', 'location_b', 'location_g')}
        cons[tag]['crossing_kpc'] = crossing(fits['size']['p'])
        cons[tag]['cells_aK'] = [round(x, 3) for x in D.aK]
        cons[tag]['cells_Rtot'] = [round(x, 3) for x in D.Rtot]
    summ['consequence'] = cons
    json.dump(summ, open(out / 'candels_summary.json', 'w'), indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float))


if __name__ == '__main__':
    main()
