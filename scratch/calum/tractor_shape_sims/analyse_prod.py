"""Production-fit kernels (run_prod.py): their quality, agreement with the converged-refit kernel where
both exist, what a large bulgy galaxy's catalogue shape responds to, and the chi^2 with recovered cells.

    DESW=runs/desweight_v2.json python analyse_prod.py runs/prod.jsonl --out <dir>

A cell's production kernel at amplitude eps is usable when no shell pair flips the chosen type. Its
sum must match the whole-shape row (the same fit, one perturbation) and the two amplitudes must agree:
both are reported, and a kernel is kept when its sum is within 0.1 of the whole-shape response.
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

RUNS = '/scratch/cmurray/tractor_sims/runs'
TOL_SUM = 0.1


def load_prod(f):
    recs, errs = [], []
    for line in open(f):
        d = json.loads(line)
        if 'error' in d:
            errs.append(d)
            continue
        j, b = d['job'], d['base']
        nodes = np.array(d['nodes'])
        r = dict(kind=j['kind'], set=j.get('set', 'param'), struct=j.get('struct', 'real'), ident=j.get('ident', -1),
                 brick=j['brick'], res=j['res'], snr=j['snr'], role=j['role'], fwhm_r=d['fwhm_r'], t=d['t'],
                 type0=b['type'], n0=b.get('sersic', np.nan), cls0=A.struct_class(b['type'], b.get('sersic', np.nan)),
                 re0=b.get('re', np.nan), nodes=nodes)
        for eps, run in d.get('runs', {}).items():
            K = np.array(run['K'], float)
            k = 0.5 * (K[:, 0, 0] + K[:, 1, 1])  # last entry: whole shape
            tag = 'e%d' % round(float(eps) * 100)
            nflip = sum(f['p']['type'] != f['m']['type'] or f['p']['type'] != b['type'] for f in run['fits'] if f['k'] is not None)
            r[tag + '_k'] = k[:-1] if np.isfinite(k[:-1]).all() else None
            r[tag + '_whole'] = k[-1]
            r[tag + '_nflip'] = nflip
            r[tag + '_sum'] = float(k[:-1].sum()) if r[tag + '_k'] is not None else np.nan
            # cross terms vanish by symmetry for the parametric truths: their rms gauges the
            # optimiser's halting jitter per shell
            r[tag + '_jit'] = float(np.sqrt(np.nanmean(np.r_[K[:-1, 0, 1], K[:-1, 1, 0]] ** 2)))
        recs.append(r)
    df = pd.DataFrame(recs)
    # the kernel kept: 5 % amplitude if it passes the sum check, else 2 %
    keep, which = [], []
    for r in df.itertuples():
        kk, w = None, ''
        for tag in ('e5', 'e2'):
            k = getattr(r, tag + '_k', None)
            if k is not None and abs(np.sum(k) - getattr(r, tag + '_whole')) <= TOL_SUM:
                kk, w = k, tag
                break
        keep.append(kk)
        which.append(w)
    df['k'] = keep
    df['k_eps'] = which
    df['Rtot'] = [np.sum(k) if k is not None else np.nan for k in df.k]
    df['aK'] = [float(np.exp(np.sum(k * np.log(r.nodes)) / np.sum(k))) if k is not None and np.sum(k) > 0 else np.nan
                for k, r in zip(df.k, df.itertuples())]
    return df, errs


def main():
    p = argparse.ArgumentParser()
    p.add_argument('prod')
    p.add_argument('--out', required=True)
    p.add_argument('--cat', default='/scratch/cmurray/tractor_sims/cat/lsx_subsample.parquet')
    p.add_argument('--szd', default='/scratch/cmurray/ia_l11/des/unmatched/size_z_decline/szd_fits.json')
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    A.style()
    df, errs = load_prod(a.prod)
    print(len(df), 'cells,', len(errs), 'errors')
    for e in errs[:3]:
        print(e['job'], e['error'][-600:])
    cols = ['kind', 'set', 'struct', 'ident', 'brick', 'res', 'snr', 'role', 'type0', 'n0', 't', 'k_eps', 'Rtot', 'aK',
            'e2_sum', 'e2_whole', 'e2_nflip', 'e2_jit', 'e5_sum', 'e5_whole', 'e5_nflip', 'e5_jit']
    summ = dict(n_cells=len(df), n_errors=len(errs), n_kept=int(df.k.notna().sum()),
                kept_by=df.groupby(['set', 'struct', 'role']).k.apply(lambda s: f'{s.notna().sum()}/{len(s)}').to_dict())
    summ['kept_by'] = {'/'.join(map(str, k)): v for k, v in summ['kept_by'].items()}

    # ---- controls: production against converged-refit kernel where the refit was kept
    v2, _ = A.load([f'{RUNS}/grid_v2_decals.jsonl', f'{RUNS}/grid_v2_des.jsonl'])
    v2i = v2.set_index(['brick', 'struct', 'res', 'snr'])
    reals = {s: load_real(f'{RUNS}/real_{s}.jsonl')[0].set_index(['ident', 'res', 'snr']) for s in ('discs', 'bulgy')}

    def refit_k(r):
        if r.kind == 'param':
            key = (r.brick, r.struct, r.res, r.snr)
            return v2i.k.get(key) if key in v2i.index else None
        key = (r.ident, r.res, r.snr)
        R = reals[r.set]
        return R.k.get(key) if key in R.index else None
    df['k_refit'] = [refit_k(r) for r in df.itertuples()]
    # dropped parametric cells: the production kernel's total against v2's paired-noise response
    # (DR10's whole pipeline on noisy images: independent of the halting point of one noiseless fit)
    def noisy(r):
        key = (r.brick, r.struct, r.res, r.snr)
        if r.kind != 'param' or key not in v2i.index:
            return np.nan, np.nan
        x = v2i.resp_noisy.get(key)
        return (float(np.mean(x)), float(np.std(x) / np.sqrt(len(x)))) if len(x) > 1 else (np.nan, np.nan)
    df['resp_noisy'], df['resp_noisy_err'] = zip(*[noisy(r) for r in df.itertuples()])
    dp = df[(df.kind == 'param') & df.k.notna() & np.isfinite(df.resp_noisy)]
    if len(dp):
        pull = (dp.Rtot - dp.resp_noisy) / dp.resp_noisy_err
        summ['vs_noisy'] = {s: dict(n=int(len(g)), dR_med=float(np.median(g.Rtot - g.resp_noisy)),
                                    pull_med=float(np.median(pull[g.index])), frac_within_3sig=float(np.mean(np.abs(pull[g.index]) < 3)))
                            for s, g in dp.groupby('struct')}
    ctl = df[(df.role == 'control') & df.k.notna() & df.k_refit.notna()]
    if len(ctl):
        dR = np.array([np.sum(a) - np.sum(b) for a, b in zip(ctl.k, ctl.k_refit)])
        aR = np.array([np.exp(np.sum(b * np.log(r.nodes)) / np.sum(b)) for b, r in zip(ctl.k_refit, ctl.itertuples())])
        dlnA = np.log(ctl.aK.to_numpy() / aR)
        summ['control'] = dict(n=len(ctl), dRtot_med=float(np.median(dR)), dRtot_p16_84=np.percentile(dR, [16, 84]).tolist(),
                               dln_aK_med=float(np.nanmedian(dlnA)), dln_aK_p16_84=np.nanpercentile(dlnA, [16, 84]).tolist())

    # ---- consequence: production kernels fill the dropped parametric cells
    cat = pd.read_parquet(a.cat)
    pk = df[(df.kind == 'param') & (df.role == 'dropped') & df.k.notna()].set_index(['brick', 'struct', 'res', 'snr']).k
    summ['chi2'] = {}
    for s in ('bd10', 'bd30', 'twist30', 'egrad', 'exp_q30'):
        (out / 'refit').mkdir(exist_ok=True)
        before = A.consequence(v2, cat, a.szd, out / 'refit', s)[1]
        v3 = v2.copy()
        n_fill = 0
        for i, r in v3.iterrows():
            key = (r.brick, r.struct, r.res, r.snr)
            if r.struct == s and r.k is None and key in pk.index:
                v3.at[i, 'k'] = pk[key]
                n_fill += 1
        after = before
        if n_fill:  # same file names, in a subfolder
            (out / 'prod').mkdir(exist_ok=True)
            D, after = A.consequence(v3, cat, a.szd, out / 'prod', s)
            A.fig_consequence(D, after, out / 'prod', s)
        summ['chi2'][s] = dict(filled=n_fill, before={m: round(f['chi2'], 2) for m, f in before.items()},
                               after={m: round(f['chi2'], 2) for m, f in after.items()})
    # ---- real galaxies: production kernels fill the dropped cells
    fw = {b: float(v2[v2.brick == b].fwhm_r.iloc[0]) for b in A.DECALS}
    nodes = df.nodes.iloc[0]
    cls_rows = []
    for sname, R in reals.items():
        R = R.copy()
        R['k_src'] = np.where(R.k.notna(), 'refit', '')
        pr = df[(df.kind == 'real') & (df.set == sname) & (df.role == 'dropped') & df.k.notna()].set_index(['ident', 'res', 'snr']).k
        for key, k in pr.items():
            if key in R.index:
                R.at[key, 'k'] = k
                R.at[key, 'k_src'] = 'prod'
        R = R.reset_index()
        R['Rtot'] = [np.sum(k) if k is not None else np.nan for k in R.k]
        R['aK'] = [float(np.exp(np.sum(k * np.log(nodes)) / np.sum(k))) if k is not None and np.sum(k) > 0 else np.nan for k in R.k]
        for (cls, res), g in R[R.cls0.isin(['disc', 'intermediate', 'spheroid'])].groupby(['cls0', 'res']):
            for src, gg in (('refit', g[g.k_src == 'refit']), ('all', g[g.k_src != ''])):
                cls_rows.append(dict(set=sname, cls=cls, res=res, src=src, n=len(g), n_k=len(gg),
                                     aK_med=float(np.nanmedian(gg.aK)) if len(gg) else np.nan,
                                     Rtot_med=float(np.nanmedian(gg.Rtot)) if len(gg) else np.nan))
        if sname == 'discs':  # the consequence with the real mean disc-class kernel, as analyse_real
            for tag, sel in (('real_refit', R.k_src == 'refit'), ('real_prod', R.k_src != '')):
                rr = []
                for (res, snr), g in R.groupby(['res', 'snr']):
                    gd = g[(g.cls0 == 'disc') & sel[g.index]]
                    km = np.mean(np.vstack(gd.k.to_numpy()), 0) if len(gd) else None
                    for b in A.DECALS:
                        rr.append(dict(brick=b, struct=tag, res=res, snr=snr, fwhm_r=fw[b], k=km, nodes=nodes))
                (out / tag).mkdir(exist_ok=True)
                fits = A.consequence(pd.DataFrame(rr), cat, a.szd, out / tag, tag)[1]
                summ['chi2'][tag] = {m: round(f['chi2'], 2) for m, f in fits.items()}
    C = pd.DataFrame(cls_rows)
    C.to_csv(out / 'real_classes.csv', index=False)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    colc = dict(disc='#1b64be', intermediate='#6aabf1', spheroid='#b4501b')
    for cls, col in colc.items():
        for src, ls in (('all', '-'), ('refit', ':')):
            q = C[(C.set == 'bulgy') & (C.cls == cls) & (C.src == src)].sort_values('res')
            lab = f'{cls}' + (' (refit kernels kept)' if src == 'refit' else '')
            axs[0].plot(q.res, q.aK_med, color=col, ls=ls, lw=2 if src == 'all' else 1.2, label=lab)
            axs[1].plot(q.res, q.Rtot_med, color=col, ls=ls, lw=2 if src == 'all' else 1.2)
    bd = df[(df.struct == 'bd30') & df.k.notna() & (df.brick == '0267p062')].groupby('res')[['aK', 'Rtot']].median()
    axs[0].plot(bd.index, bd.aK, color='k', lw=1.5, ls='--', label='bd30 (B/T 0.3), production')
    axs[1].plot(bd.index, bd.Rtot, color='k', lw=1.5, ls='--')
    axs[0].set_ylabel('measured radius a_K / r_half (median)')
    axs[1].set_ylabel('total response R_tot (median)')
    for ax in axs:
        A.logx(ax, [0.5, 1, 2, 4, 8])
        ax.set_xlabel('res = r_half / PSFSIZE_R')
    axs[0].legend(fontsize=7.5, title='COSMOS bulgy, by DR10 class', title_fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / 'fig_prod_bulgy.png', dpi=150)

    cols += ['resp_noisy', 'resp_noisy_err']
    df[[c for c in cols if c in df]].to_csv(out / 'prod_cells.csv', index=False)
    json.dump(summ, open(out / 'prod_summary.json', 'w'), indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float))


if __name__ == '__main__':
    main()
