"""Class confusion and disc-class purity from purity.py, weighted to the LSx blue size-mass population.

Classes, as the LSx labels: REX; disc = EXP or SER n < 1.5; intermediate = SER 1.5 <= n < 2.5; spheroid = DEV or
SER n >= 2.5. The ellipticity thread's 'bulge' pieces are intermediate + spheroid. HST truth classes from van der
Wel F160W GALFIT n: D (n < 1.5), I (1.5-2.5), B (n >= 2.5); 'bulgy' = n >= 2 is also reported.

Weights: per z bin, each truth gets n_census / n_truth in its (logM, ln R) cell (0.3 x 0.3), R the truth's GALFIT
r_e in kpc and, for the census, the catalogue R; the census is every blue LSx object with a shape or REX (1000
bricks). Cells with census galaxies but no truths are reported as lost weight.

Purity is read in the ellipticity thread's frame: fitted |e| in its 8 fine bins (orient_fit_fine.json, disc_S/L
edges), and the S and L ranges as the paper's major-axis sextiles 0-1 and 4-5 (validation_size prep.json size6, as
outer_wgp.py), with the fitted size R_fit = R_obs * re_fit / r_half (r_half: the sim's, which stands for SHAPE_R_obs).
Also writes contamination_pieces.json for the ellipticity thread: per disc_<S|L>_z<z> piece j, the HST n >= 2, n >= 2.5
and n 1.5-2.5 shares with truth-bootstrap errors.

    python purity_analyse.py sims.jsonl[,sims_L0.jsonl,...] census_rex.parquet orient_fit_fine.json OUTDIR
"""
import json, sys, os
import numpy as np
import pandas as pd

D_EDGE = (1.5, 2.5)
SIZE6 = '/scratch/cmurray/ia_l11/validation_size/unions/prep.json'


def fclass(f):
    t = f.get('type')
    n = f.get('n', np.nan)
    if t == 'REX':
        return 'rex'
    if t == 'EXP' or (t == 'SER' and n < 1.5):
        return 'disc'
    if t == 'SER' and n < 2.5:
        return 'intermediate'
    if t in ('DEV', 'SER'):
        return 'spheroid'
    return 'other'  # PSF, none, error


def hclass(n):
    return np.where(n < D_EDGE[0], 'D', np.where(n < D_EDGE[1], 'I', 'B'))


def load(path):
    rows = []
    for line in open(path):
        d = json.loads(line)
        if 'error' in d:
            continue
        r = {k: v for k, v in d.items() if not isinstance(v, (dict, list))}
        for tag in ('0', 'noiseless'):
            f = d[tag]
            r[f'cls_{tag}'] = fclass(f)
            r[f'type_{tag}'] = f.get('type')
            r[f'n_{tag}'] = f.get('n', np.nan)
            r[f'e_{tag}'] = float(np.hypot(f.get('e1g', np.nan), f.get('e2g', np.nan)))
            r[f'e1g_{tag}'] = f.get('e1g', np.nan)
            r[f're_{tag}'] = f.get('re', np.nan)
        rows.append(r)
    return pd.DataFrame(rows)


def weights(J, C):
    J = J.copy()
    J['lnR'] = np.log(J.gf_re_kpc)
    C = C.assign(lnR=np.log(C.R))
    out, lost = {}, {}
    T = J.drop_duplicates('tid')
    for z in (0, 1, 2):
        c, t = C[C.z_bin == z], T[T.z == z]
        bm = np.arange(8.4, 12.01, 0.3)
        br = np.arange(np.log(0.3), np.log(15) + 0.31, 0.3)
        hc, _, _ = np.histogram2d(c.logmass, c.lnR, [bm, br])
        ht, _, _ = np.histogram2d(t.logM, t.lnR, [bm, br])
        lost[z] = float(hc[ht == 0].sum() / hc.sum())
        im = np.clip(np.digitize(t.logM, bm) - 1, 0, len(bm) - 2)
        ir = np.clip(np.digitize(t.lnR, br) - 1, 0, len(br) - 2)
        w = hc[im, ir] / np.maximum(ht[im, ir], 1)
        out.update(dict(zip(t.tid, w / w.mean())))
    J['w'] = J.tid.map(out)
    return J, lost


def wfrac(m, w):
    s = w.sum()
    if s == 0:
        return np.nan, np.nan
    p = (w * m).sum() / s
    neff = s ** 2 / (w ** 2).sum()
    return float(p), float(np.sqrt(max(p * (1 - p), 1e-6) / neff))


def main(sims, census, fine, outdir):
    os.makedirs(outdir, exist_ok=True)
    J = pd.concat([load(f).assign(set=i) for i, f in enumerate(sims.split(','))], ignore_index=True)
    J['tid'] = J.set.astype(str) + ':' + J.ident.astype(str)
    C = pd.read_parquet(census)
    C = C[C.join_ok].copy()
    import pyarrow.parquet as pq
    S = pq.read_table('/scratch/cmurray/ia_l11/samples/labels.parquet', columns=['targetid', 'logM']).to_pandas().rename(columns={'logM': 'logmass'})
    C = C.merge(S, on='targetid', how='left')
    C = C[np.isfinite(C.logmass)]
    J, lost = weights(J, C)
    J['wj'] = J.w / J.groupby('tid').jid.transform('size')  # truths count once, however many jobs
    J['hcls'] = hclass(J.gf_n.to_numpy())
    J['bulgy2'] = J.gf_n >= 2.0
    # the sim galaxy has r_half (arcsec) where the census galaxy has its SHAPE_R, so kpc per sim arcsec is R_obs / r_half
    J['R_fit'] = J.R_obs * J.re_0 / J.r_half
    six = np.array(json.load(open(SIZE6))['edges']['size6'])  # the paper's major-axis sextiles, as the thread's pieces
    J['s6'] = np.digitize(J.R_fit, six)
    J['rng'] = np.where(~np.isfinite(J.R_fit), 'none', np.where(J.s6 <= 1, 'S', np.where(J.s6 >= 4, 'L', 'M')))
    F = json.load(open(fine))['sel']
    res = dict(n_jobs=len(J), n_truths=int(J.tid.nunique()), lost_weight=lost, sextiles=six.tolist(),
               truth_mix={}, confusion={}, purity={}, bulge_class={})
    T = J.drop_duplicates('tid')
    for z in (0, 1, 2):
        t = T[T.z == z]
        res['truth_mix'][z] = {h: wfrac((t.hcls == h).to_numpy(), t.w.to_numpy())[0] for h in 'DIB'}
        res['truth_mix'][z]['n>=2'] = wfrac(t.bulgy2.to_numpy(), t.w.to_numpy())[0]

    # confusion: P(fitted class | HST class, true q, res), noisy and noiseless, unweighted per truth class
    J['qbin'] = pd.cut(J.gf_q, [0, 0.45, 0.7, 1.01], labels=['q<0.45', '0.45-0.7', 'q>0.7'])
    J['resbin'] = pd.cut(J.res, [0, 0.6, 1.0, 1.6, 9], labels=['res<0.6', '0.6-1', '1-1.6', '>1.6'])
    J['snrbin'] = pd.cut(J.snr, [0, 80, 160, 400, 1e5], labels=['S/N<80', '80-160', '160-400', '>400'])
    rows = []
    for tag in ('0', 'noiseless'):
        for keys in (['hcls', 'qbin'], ['hcls', 'qbin', 'resbin'], ['hcls', 'qbin', 'snrbin']):
            for k, g in J.groupby(keys, observed=True):
                r = dict(zip(keys, k), fit=tag, n=len(g))
                for c in ('rex', 'disc', 'intermediate', 'spheroid', 'other'):
                    r[c] = float((g[f'cls_{tag}'] == c).mean())
                rows.append(r)
    pd.DataFrame(rows).to_csv(f'{outdir}/confusion.csv', index=False)

    # purity of the disc class per fitted |e| bin, S and L ranges, per z, weighted
    P = []
    for rg in ('S', 'L'):
        edges = F[f'disc_{rg}_z0']['edges']
        for z in (0, 1, 2):
            d = J[(J.cls_0 == 'disc') & (J.z == z) & (J.rng == rg)]
            b = np.digitize(d.e_0, edges)
            for j in range(len(edges) + 1):
                g = d[b == j]
                pB, sB = wfrac((g.hcls == 'B').to_numpy(), g.wj.to_numpy())
                p2, s2 = wfrac(g.bulgy2.to_numpy(), g.wj.to_numpy())
                pI, _ = wfrac((g.hcls == 'I').to_numpy(), g.wj.to_numpy())
                P.append(dict(rng=rg, z=z, j=j, n=len(g), mean_e=float(g.e_0.mean()) if len(g) else np.nan,
                              f_B=pB, f_B_err=sB, f_n2=p2, f_n2_err=s2, f_I=pI,
                              med_q_true=float(g.gf_q.median()) if len(g) else np.nan))
            # the bulge pieces (intermediate + spheroid): how many are HST discs
            bb = J[J.cls_0.isin(['intermediate', 'spheroid']) & (J.z == z) & (J.rng == rg)]
            res['bulge_class'][f'{rg}_z{z}'] = dict(n=len(bb), f_D=wfrac((bb.hcls == 'D').to_numpy(), bb.wj.to_numpy()),
                                                    f_n_lt2=wfrac((~bb.bulgy2).to_numpy(), bb.wj.to_numpy()))
            # class shares of all fits in this range (where do HST-bulgy galaxies go?)
            a = J[(J.z == z) & (J.rng == rg)]
            res['confusion'][f'{rg}_z{z}'] = {h: {c: wfrac((a[a.hcls == h].cls_0 == c).to_numpy(), a[a.hcls == h].wj.to_numpy())[0]
                                                  for c in ('rex', 'disc', 'intermediate', 'spheroid')} for h in 'DIB'}
    P = pd.DataFrame(P)
    # errors: Poisson bootstrap over truths (a truth's jobs share its morphology, so they are not independent)
    D = J[J.cls_0 == 'disc'].copy()
    D['jbin'] = -1
    for rg in ('S', 'L'):
        m = D.rng == rg
        D.loc[m, 'jbin'] = np.digitize(D.e_0[m], F[f'disc_{rg}_z0']['edges'])
    D = D[D.rng != 'M']
    tids = J.tid.unique()
    tix = pd.Series(np.arange(len(tids)), index=tids)[D.tid].to_numpy()
    key = D.groupby(['rng', 'z', 'jbin']).ngroup().to_numpy()
    keys = D.groupby(['rng', 'z', 'jbin']).size().index
    rng_ = np.random.default_rng(5)
    bt = {c: [] for c in ('B', 'n2')}
    for _ in range(300):
        wb = D.wj.to_numpy() * rng_.poisson(1.0, len(tids))[tix]
        den = np.bincount(key, wb, len(keys))
        bt['B'].append(np.bincount(key, wb * (D.hcls == 'B'), len(keys)) / den)
        bt['n2'].append(np.bincount(key, wb * D.bulgy2, len(keys)) / den)
    for c, col in (('B', 'f_B_err'), ('n2', 'f_n2_err')):
        sd = pd.Series(np.nanstd(np.array(bt[c]), axis=0), index=keys)
        P[col] = [max(sd.get((r.rng, r.z, r.j), np.nan), 0.01) for r in P.itertuples()]  # floor: a bin with no bulgy truth
    P.to_csv(f'{outdir}/purity.csv', index=False)
    cp = {}
    for r in P.itertuples():
        cp.setdefault(f'disc_{r.rng}_z{r.z}', []).append(dict(j=int(r.j), n_fits=int(r.n), mean_e_fit=r.mean_e,
            f_n2=r.f_n2, f_n2_err=r.f_n2_err, f_n25=r.f_B, f_n25_err=r.f_B_err, f_n15_25=r.f_I))
    json.dump(dict(method='HST-bulgy share of the DR10 disc class (EXP or SER n<1.5) per fine-|e| piece; CANDELS SF truths '
                   'weighted to the LSx size-mass density; fitted |e| in the thread\'s edges; errors from a bootstrap over truths. '
                   'f_n2: GALFIT F160W n >= 2; f_n25: n >= 2.5; f_n15_25: 1.5 <= n < 2.5. REX objects carry no |e| and are in no piece.',
                   sel=cp), open(f'{outdir}/contamination_pieces.json', 'w'), indent=1, default=float)
    res['purity'] = P.to_dict('records')
    json.dump(res, open(f'{outdir}/purity_summary.json', 'w'), indent=1, default=float)
    J.drop(columns=['qbin', 'resbin', 'snrbin']).to_csv(f'{outdir}/jobs.csv', index=False)
    pd.set_option('display.width', 200)
    print('jobs', len(J), 'truths', J.tid.nunique(), 'lost weight', lost)
    print('truth mix (weighted)', json.dumps(res['truth_mix'], indent=0, default=float))
    print(P.pivot_table(index=['rng', 'z'], columns='j', values='f_B').round(3))
    print(P.pivot_table(index=['rng', 'z'], columns='j', values='f_n2').round(3))
    print(P.pivot_table(index=['rng', 'z'], columns='j', values='n'))
    print(json.dumps(res['bulge_class'], default=float))


if __name__ == '__main__':
    main(*sys.argv[1:5])
