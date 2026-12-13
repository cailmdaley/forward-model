"""What the red LSx 'spheroid' and 'intermediate' classes are made of, from purity.py run on CANDELS truths that are red.

Two truth pools, both placed at the red census: Q, UVJ-quiescent truths (prep_candels.py --quiescent), and SF, UVJ
star-forming truths (the blue purity sets) that are red. 'Red' is the LSx cut rebuilt on the HST population
(candels_valley.py: the foot of its red sequence per bin, since z ~ 1 quiescent galaxies are too blue for LSx's
absolute cut); a truth's colour is its own image g-r. Only red truths are kept, in both pools.

Classes as the LSx labels (purity_analyse.fclass). HST truth labels from van der Wel et al. (2012) F160W GALFIT n and q:
D (n < 1.5), I (1.5-2.5), B (n >= 2.5); 'S0-like' is a definition made here, not a visual class: n >= 1.5 and true
q < 0.55, too flat in projection for most ellipticals, so a bulge with a disc. 'disc or S0-like' = D or S0-like.

Weights: per z bin, truths reweighted to the red census density (boundary_census.py COLOUR=red KEEP_REX=1 SMIN=0 SMAX=6:
every red LSx object with a shape, and REX) in (logM, ln R) cells of 0.3 x 0.3, each truth counted once. The census in a
cell is split between the pools by the HST share of SF among red galaxies there (candels_colours.parquet, GALFIT r_e;
the bin's share where the cell has none), so the red mix is the HST one at fixed M* and size. POOLS=Q gives Q alone.
Census weight in cells where a pool has no truth is lost and reported.

Read in the ellipticity thread's red frame (orient/grid_u_wgp.py on circ/grid_wgp.py): circularised size
R_circ = R_maj sqrt((1-|e|)/(1+|e|)) in the red_sph pooled sextiles, and fitted |e| in the red_sph pooled terciles,
edges from sm_red_sph_z0_gridu.json. R_maj of a fit is the census galaxy's R scaled by re_fit / r_half (as for blue).

Consequence: each red_sph unit-shape piece (orient_fit_grid.json) is a mixture A_obs = (1 - f) A_sph + f A_disc, with f
the HST-disc (or disc or S0-like) share of that piece and A_disc the blue unit-shape A_u at the same z, |e| tercile and
R_circ (interpolated in ln R_circ; red discs follow the blue size relation). Unmixed A_sph = (A_obs - f A_disc) / (1 - f).
Also the share f_req that would make the elongated third equal the mean of the rounder two, against the share measured.

Taper: every truth carries the 0.25" Gaussian of prep_candels.py, which in the sim is res / (r_half_truth / taper) PSF
FWHMs wide (r_half = res x FWHM_r). Quiescent galaxies at z_C ~ 1 are 2-4 HST pixels in r_half, so for well-resolved
LSx placements the taper smooths the core. P(class | HST n, res) against blur is written to blur.csv; at fixed res it
separates the taper from res. BLUR=0.5 (<= 12 % on the PSF FWHM in quadrature) keeps only jobs below it, a
sensitivity run: it also removes high-res placements preferentially, so it is not the main result (default: all).

    python purity_red_analyse.py SIMS census_red.parquet sm_red_sph_z0_gridu.json orient_fit_grid.json OUTDIR METAS \
        POOLS valley_dir
SIMS, METAS (meta_galfit.json per set) and POOLS (Q or SF per set) are comma lists in the same order.
"""
import json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from purity_analyse import load, wfrac, hclass

QFLAT = 0.55
GROUPS = dict(S=(0, 1), M=(2, 3), L=(4, 5))


def shares(g, w):
    out = dict(n=int(len(g)), n_truth=int(g.tid.nunique()))
    for key, m in (('f_D', g.hcls == 'D'), ('f_I', g.hcls == 'I'), ('f_B', g.hcls == 'B'), ('f_S0', g.s0like),
                   ('f_DS0', (g.hcls == 'D') | g.s0like), ('f_n2', g.gf_n >= 2.0), ('f_SF', g.pool == 'SF')):
        out[key] = wfrac(m.to_numpy(), w)[0]
    out['med_q_true'] = float(np.median(g.gf_q)) if len(g) else np.nan
    out['mean_e'] = float(g.e_0.mean()) if len(g) else np.nan
    return out


BM = np.arange(8.4, 12.31, 0.3)
BR = np.arange(np.log(0.3), np.log(40) + 0.31, 0.3)


def pool_weights(J, C, H):
    """Truth weights: census count in the (logM, ln R) cell x the pool's HST share there / the pool's truths there."""
    T = J.drop_duplicates('tid').assign(lnR=lambda t: np.log(t.gf_re_kpc))
    C = C.assign(lnR=np.log(C.R))
    H = H[np.isfinite(H.gf_re_kpc) & H.red].assign(lnR=lambda t: np.log(t.gf_re_kpc))
    out, lost, mix = {}, {}, {}
    pools = sorted(T.pool.unique())
    for z in (0, 1, 2):
        hc, _, _ = np.histogram2d(C[C.z_bin == z].logmass, C[C.z_bin == z].lnR, [BM, BR])
        h = H[H.zbin == z]
        hall, _, _ = np.histogram2d(h.logM, h.lnR, [BM, BR])
        glob = {p: float((h.quiescent == (p == 'Q')).mean()) for p in pools}
        lz, tot = 0.0, 0.0
        for p in pools:
            hp, _, _ = np.histogram2d(h[h.quiescent == (p == 'Q')].logM, h[h.quiescent == (p == 'Q')].lnR, [BM, BR])
            share = np.where(hall > 0, hp / np.maximum(hall, 1), glob[p]) if len(pools) > 1 else np.ones_like(hall)
            t = T[(T.z == z) & (T.pool == p)]
            ht, _, _ = np.histogram2d(t.logM, t.lnR, [BM, BR])
            lz += float((hc * share)[ht == 0].sum())
            tot += float((hc * share).sum())
            mix[f'{p}_z{z}'] = float((hc * share).sum() / hc.sum())
            im = np.clip(np.digitize(t.logM, BM) - 1, 0, len(BM) - 2)
            ir = np.clip(np.digitize(t.lnR, BR) - 1, 0, len(BR) - 2)
            out.update(dict(zip(t.tid, (hc * share)[im, ir] / np.maximum(ht[im, ir], 1))))
        lost[z] = lz / tot
    J = J.copy()
    J['w'] = J.tid.map(out)
    J['w'] = J.w / J.w.mean()
    return J, lost, mix


def main(sims, census, edges_json, grid_json, outdir, metas, pools, valley):
    os.makedirs(outdir, exist_ok=True)
    pools = pools.split(',')
    J = pd.concat([load(f).assign(set=i, pool=pools[i]) for i, f in enumerate(sims.split(','))], ignore_index=True)
    J['tid'] = J.set.astype(str) + ':' + J.ident.astype(str)
    keep_pools = os.environ.get('POOLS', 'Q,SF').split(',')
    J = J[J.pool.isin(keep_pools)].copy()
    MT = {f'{i}:{m["ident"]}': m for i, mp in enumerate(metas.split(',')) for m in json.load(open(mp))}
    V = {int(k): v for k, v in json.load(open(f'{valley}/valley.json')).items()}
    J['g_r'] = J.tid.map(lambda t: -2.5 * np.log10(MT[t]['col']['g']))
    J['red'] = J.g_r > J.z.map(lambda z: V[z]['cut'])
    # the blue large-galaxy sets were cleaned of truth_all's galaxies only at job sampling (EXCLUDE), so their meta.json
    # still holds them: one galaxy in one bin counts once, from the first set that has it
    J['gkey'] = J.tid.map(lambda t: (MT[t]['field'], MT[t]['hst_id'], MT[t]['zbin']))
    first = J.drop_duplicates('tid').sort_values('set').drop_duplicates('gkey').tid
    print('duplicate galaxy-bin truths dropped:', J.tid.nunique() - len(first), flush=True)
    J = J[J.tid.isin(first)].copy()
    print('red share of truths per pool and z:', J.drop_duplicates('tid').groupby(['pool', 'z']).red.mean().round(3).to_dict(), flush=True)
    J = J[J.red].copy()
    J['blur'] = J.res / J.tid.map(lambda t: MT[t]['rhalf_over_taper'])
    B_ = pd.cut(J.blur, [0, 0.25, 0.5, 1, 2, 1e3])
    bl = []
    for tag in ('0', 'noiseless'):
        RB = pd.cut(J.res, [0, 0.7, 1.4, 2.8, 9])
        for (h, r, b), g in J.assign(h=hclass(J.gf_n.to_numpy()), b=B_, r=RB).groupby(['h', 'r', 'b'], observed=True):
            bl.append(dict(fit=tag, hcls=h, res=str(r), blur=str(b), n=len(g), n_truth=g.tid.nunique(),
                           **{c: float((g[f'cls_{tag}'] == c).mean()) for c in ('rex', 'disc', 'intermediate', 'spheroid')}))
    pd.DataFrame(bl).to_csv(f'{outdir}/blur.csv', index=False)
    bmax = float(os.environ.get('BLUR', 'inf'))
    print(f'jobs with blur < {bmax}: {(J.blur < bmax).mean():.3f}', flush=True)
    J = J[J.blur < bmax].copy()
    C = pd.read_parquet(census)
    C = C[C.join_ok].copy()
    import pyarrow.parquet as pq
    S = pq.read_table('/scratch/cmurray/ia_l11/samples/labels.parquet', columns=['targetid', 'logM']).to_pandas().rename(columns={'logM': 'logmass'})
    C = C.merge(S, on='targetid', how='left')
    C = C[np.isfinite(C.logmass)]
    J, lost, mix = pool_weights(J, C, pd.read_parquet(f'{valley}/candels_colours.parquet'))
    J['wj'] = J.w / J.groupby('tid').jid.transform('size')
    J['hcls'] = hclass(J.gf_n.to_numpy())
    J['s0like'] = (J.gf_n >= 1.5) & (J.gf_q < QFLAT)
    J['R_fit'] = J.R_obs * J.re_0 / J.r_half
    J['Rc_fit'] = J.R_fit * np.sqrt((1 - J.e_0) / (1 + J.e_0))
    E = json.load(open(edges_json))['edges']
    six, e3 = np.array(E['size6']), np.array(E['e3'])
    J['k'] = np.where(np.isfinite(J.Rc_fit), np.digitize(J.Rc_fit, six), -1)
    J['t'] = np.where(np.isfinite(J.e_0), np.digitize(J.e_0, e3), -1)
    J['grp'] = J.k.map({k: g for g, ks in GROUPS.items() for k in ks}).fillna('none')
    res = dict(blur_max=bmax, pools=keep_pools, census_pool_share=mix, valley=V, n_jobs=len(J), n_truths=int(J.tid.nunique()), lost_weight=lost, edges=dict(size6=six.tolist(), e3=e3.tolist()),
               qflat=QFLAT, truth_mix={}, class_share={}, makeup={}, makeup_fine={})
    T = J.drop_duplicates('tid')
    for z in (0, 1, 2):
        t = T[T.z == z]
        res['truth_mix'][z] = shares(t.assign(e_0=np.nan), t.w.to_numpy())
        a = J[J.z == z]
        res['class_share'][z] = {c: wfrac((a.cls_0 == c).to_numpy(), a.wj.to_numpy())[0] for c in ('rex', 'disc', 'intermediate', 'spheroid', 'other')}

    # confusion of quiescent truths, unweighted per truth class, as for blue
    J['qbin'] = pd.cut(J.gf_q, [0, 0.45, 0.7, 1.01], labels=['q<0.45', '0.45-0.7', 'q>0.7'])
    rows = []
    for tag in ('0', 'noiseless'):
        for k, g in J.groupby(['hcls', 'qbin'], observed=True):
            r = dict(hcls=k[0], qbin=k[1], fit=tag, n=len(g), n_truth=g.tid.nunique())
            for c in ('rex', 'disc', 'intermediate', 'spheroid', 'other'):
                r[c] = float((g[f'cls_{tag}'] == c).mean())
            rows.append(r)
    pd.DataFrame(rows).to_csv(f'{outdir}/confusion.csv', index=False)

    # make-up of the red spheroid and intermediate classes per |e| tercile and size group (and the fine 6x3 grid)
    M = []
    for cls in ('spheroid', 'intermediate', 'disc'):
        for z in (0, 1, 2):
            d = J[(J.cls_0 == cls) & (J.z == z)]
            for grp in ('S', 'M', 'L', 'all'):
                dg = d if grp == 'all' else d[d.grp == grp]
                for t in (0, 1, 2, 'all'):
                    g = dg if t == 'all' else dg[dg.t == t]
                    M.append(dict(cls=cls, z=z, grp=grp, t=t, **shares(g, g.wj.to_numpy())))
            for k in range(6):
                for t in range(3):
                    g = d[(d.k == k) & (d.t == t)]
                    res['makeup_fine'][f'{cls}_z{z}_r{k}e{t}'] = shares(g, g.wj.to_numpy())
    M = pd.DataFrame(M)

    # Poisson bootstrap over truths for every make-up cell
    tids = J.tid.unique()
    tix = pd.Series(np.arange(len(tids)), index=tids)
    rng = np.random.default_rng(7)
    B = rng.poisson(1.0, (300, len(tids)))
    for col, mcol in (('f_D', 'D'), ('f_DS0', 'DS0'), ('f_B', 'B')):
        errs = []
        for r in M.itertuples():
            g = J[(J.cls_0 == r.cls) & (J.z == r.z)]
            if r.grp != 'all':
                g = g[g.grp == r.grp]
            if r.t != 'all':
                g = g[g.t == r.t]
            if len(g) == 0:
                errs.append(np.nan); continue
            m = {'D': g.hcls == 'D', 'DS0': (g.hcls == 'D') | g.s0like, 'B': g.hcls == 'B'}[mcol].to_numpy()
            wb = g.wj.to_numpy()[None, :] * B[:, tix[g.tid].to_numpy()]
            den = wb.sum(1)
            p = np.where(den > 0, (wb * m).sum(1) / np.where(den > 0, den, 1), np.nan)  # a draw with no truth here says nothing
            errs.append(max(float(np.nanstd(p)), 0.01))
        M[col + '_err'] = errs
    M.to_csv(f'{outdir}/makeup.csv', index=False)
    res['makeup'] = M.to_dict('records')

    # consequence on the red_sph unit-shape pieces
    G = json.load(open(grid_json))['sets']
    cons = []
    for z in (0, 1, 2):
        red = {(p['k'], p['t']): p for p in G['red_sph'][f'z{z}']['pieces']}
        blue = G['blue'][f'z{z}']['pieces']
        for (k, t), p in sorted(red.items()):
            # blue A_u at this R_circ in each blue tercile, then in |e| across the terciles (blue terciles sit higher in |e|)
            lr = np.log(p['med_R_circ'])
            at, ae, ee = [], [], []
            for tb in range(3):
                bl = sorted([b for b in blue if b['t'] == tb], key=lambda b: b['med_R_circ'])
                x = np.log([b['med_R_circ'] for b in bl])
                at.append(np.interp(lr, x, [b['A_u'] for b in bl]))
                ae.append(np.interp(lr, x, [b['A_u_err'] for b in bl]))
                ee.append(np.interp(lr, x, [b['mean_abs_e'] for b in bl]))
            Ad = float(np.interp(p['mean_abs_e'], ee, at))
            Ade = float(np.interp(p['mean_abs_e'], ee, ae))
            f = res['makeup_fine'][f'spheroid_z{z}_r{k}e{t}']
            row = dict(z=z, k=k, t=t, A_obs=p['A_u'], A_obs_err=p['A_u_err'], R_circ=p['med_R_circ'], mean_e=p['mean_abs_e'],
                       A_disc=Ad, A_disc_err=Ade, n_fit=f['n'], n_truth=f['n_truth'], f_D=f['f_D'], f_DS0=f['f_DS0'])
            for key in ('f_D', 'f_DS0'):
                ff = f[key] if np.isfinite(f[key]) else 0.0
                row[f'A_sph_{key}'] = (p['A_u'] - ff * Ad) / (1 - ff) if ff < 0.95 else np.nan
            cons.append(row)
    K = pd.DataFrame(cons)
    # the elongated third against the mean of the rounder two, per size sextile: observed, unmixed, and the share needed
    E2 = []
    for (z, k), g in K.groupby(['z', 'k']):
        if set(g.t) != {0, 1, 2}:
            continue
        g = g.set_index('t')
        rnd = 0.5 * (g.A_obs[0] + g.A_obs[1])
        rnd_e = 0.5 * np.hypot(g.A_obs_err[0], g.A_obs_err[1])
        out = dict(z=z, k=k, R_circ=g.R_circ[2], A_round=rnd, A_round_err=rnd_e, A_elong=g.A_obs[2], A_elong_err=g.A_obs_err[2],
                   A_disc=g.A_disc[2], f_D=g.f_D[2], f_DS0=g.f_DS0[2], n_truth=g.n_truth[2])
        out['f_req'] = (rnd - g.A_obs[2]) / (rnd - g.A_disc[2]) if rnd != g.A_disc[2] else np.nan
        mc = np.random.default_rng(11 + 10 * z + k)
        r_, a_, d_ = (mc.normal(rnd, rnd_e, 4000), mc.normal(g.A_obs[2], g.A_obs_err[2], 4000), mc.normal(g.A_disc[2], g.A_disc_err[2], 4000))
        out['f_req_err'] = float(np.std(np.clip((r_ - a_) / (r_ - d_), -2, 3)))
        out['deficit_obs'] = rnd - g.A_obs[2]
        for key in ('f_D', 'f_DS0'):
            r = 0.5 * (g[f'A_sph_{key}'][0] + g[f'A_sph_{key}'][1])
            out[f'deficit_{key}'] = r - g[f'A_sph_{key}'][2]
        E2.append(out)
    E2 = pd.DataFrame(E2)
    K.to_csv(f'{outdir}/consequence_pieces.csv', index=False)
    E2.to_csv(f'{outdir}/elongated_deficit.csv', index=False)
    res['consequence'] = dict(pieces=K.to_dict('records'), elongated=E2.to_dict('records'))
    json.dump(res, open(f'{outdir}/purity_red_summary.json', 'w'), indent=1, default=float)
    J.drop(columns=['qbin']).to_csv(f'{outdir}/jobs.csv', index=False)
    pd.set_option('display.width', 220)
    print('jobs', len(J), 'truths', J.tid.nunique(), 'lost weight', lost)
    print('truth mix', json.dumps(res['truth_mix'], default=float))
    print('class share', json.dumps(res['class_share'], default=float))
    print(M[M.grp != 'all'].pivot_table(index=['cls', 'z', 'grp'], columns='t', values='f_D').round(2))
    print(M[M.grp != 'all'].pivot_table(index=['cls', 'z', 'grp'], columns='t', values='f_DS0').round(2))
    print(E2.round(2).to_string())


if __name__ == '__main__':
    main(*sys.argv[1:9])
