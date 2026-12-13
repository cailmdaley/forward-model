"""Where each model sits against the stars it is meant to describe, by magnitude: the lead's star-stage delivery.

  python size_by_mag.py 'IN_GLOB' OUT.json [NBOOT]     (IN: stars/exp-*.npz or stack/exp-*.npz)

For every model column (the bases and, on stack output, the stacked variants) and the held-out reserve stars (R,
run 1's reserve, never in any fit; the stacked variants are cross-fitted so R is held out of them too):
  Sx = T_star - T_model              arcsec^2 (T = 2 sigma^2, HSM in sky coordinates: the trace Mxx + Myy)
  pct = 100 (T_star / T_model - 1)   % of T
  D1 = 2 (T_s g1_s - T_m g1_m) ~ (Mxx - Myy)_star - (Mxx - Myy)_model, sky frame (x is RA: the CCD rows)
  Ax = (Sx + D1) / 2, Ay = (Sx - D1) / 2: the excess along rows and along columns (psf_lead/mult/bf_table_aniso.py's convention)
tabulated in magnitude bins centred on r 18, 19, 20, 21 (MAG_AUTO, width 1), for: all; each seeing third (the
exposure's median T_star); each colour half (g-i about the median of R stars with a colour; stars without one left
out of the colour split); each colour quartile (col_q0 bluest .. col_q3); and every colour split again on Gaia-clean
stars only (gc_: Gaia match with significant proper motion or parallax, not a binary), which tells a real colour
term from galaxies and QSOs in the faint blue bins. gaia_clean_frac gives the Gaia-clean share of each cell. Errors: exposure bootstrap, the same resamples for every model and cell.
Also, per model, the slope of Sx against magnitude within exposures (exposure means removed), per seeing third and
colour half, and the same for Ax and Ay: the faint-star excess the model does not carry.
"""
import sys, glob, json
import numpy as np

fs = sorted(glob.glob(sys.argv[1])); OUT = sys.argv[2]; NB = int(sys.argv[3]) if len(sys.argv) > 3 else 200
D = [dict(np.load(f)) for f in fs]
models = [k for k in D[0] if D[0][k].ndim == 2 and D[0][k].shape[1] == 9 and k != 'star' and not k.startswith('t_')]
A = {k: np.concatenate([d[k] for d in D]) for k in ['exp', 'MAG_AUTO', 'gi', 'r1_reserve', 'g_clean', 'star', 'peak'] + models}
exps, ei = np.unique(A['exp'], return_inverse=True); ne = len(exps)
st = A['star']; Ts, g1s = st[:, 2], st[:, 0]
R = A['r1_reserve'].astype(bool) & np.isfinite(Ts) & (Ts > 0) & (A['peak'] < 2e4)   # as score_stack: no near-saturated stars
mag = A['MAG_AUTO']; gi = A['gi']
see = np.array([np.nanmedian(Ts[(ei == e) & R]) for e in range(ne)])
st3 = np.searchsorted(np.nanquantile(see, [1 / 3, 2 / 3]), see)[ei]
hasc = np.isfinite(gi); gmed = float(np.median(gi[R & hasc])); col = np.where(hasc, (gi > gmed).astype(int), -1)
qe = np.quantile(gi[R & hasc], [.25, .5, .75]); colq = np.where(hasc, np.searchsorted(qe, gi), -1)
GC = A['g_clean'].astype(bool)
MB = np.array([18., 19., 20., 21.]); mb = np.round(mag).astype(int) - 18; mb[(mb < 0) | (mb > 3)] = -1
print(ne, 'exposures', R.sum(), 'R stars; seeing third edges (arcsec^2)', np.nanquantile(see, [1 / 3, 2 / 3]), 'colour split g-i', gmed, flush=True)
print('R stars per magnitude bin', [int((R & (mb == j)).sum()) for j in range(4)], flush=True)

rng = np.random.default_rng(1)
BOOT = [np.bincount(rng.integers(0, ne, ne), minlength=ne) for _ in range(NB)]
CS = dict(col_blue=col == 0, col_red=col == 1, **{f'col_q{q}': colq == q for q in range(4)})
SPLITS = dict(all=np.ones(len(mag), bool), **{f'see{s}': st3 == s for s in range(3)}, **CS,
              gc_all=GC, **{'gc_' + k: v & GC for k, v in CS.items()})


def cellmean(y, m):
    """mean of y over stars in m, with exposure-bootstrap sd (exposure weights from the resample)."""
    w = np.bincount(ei[m], minlength=ne).astype(float); s = np.bincount(ei[m], y[m], minlength=ne)
    if w.sum() < 30: return None
    b = [(s * c).sum() / (w * c).sum() for c in BOOT if (w * c).sum() > 0]
    return [float(s.sum() / w.sum()), float(np.std(b)), int(w.sum())]


def slope(y, m):
    """within-exposure slope of y on magnitude (both demeaned per exposure), bootstrap sd."""
    def fit(c):
        ww = c[ei[m]].astype(float); e = ei[m]
        my = np.bincount(e, ww * y[m], ne) / np.maximum(np.bincount(e, ww, ne), 1e-30)
        mx = np.bincount(e, ww * mag[m], ne) / np.maximum(np.bincount(e, ww, ne), 1e-30)
        dy = y[m] - my[e]; dx = mag[m] - mx[e]
        return (ww * dx * dy).sum() / (ww * dx * dx).sum()
    if m.sum() < 100: return None
    return [float(fit(np.ones(ne))), float(np.std([fit(c) for c in BOOT]))]


out = dict(n_exp=int(ne), n_R=int(R.sum()), mag_bins=MB.tolist(), seeing_edges=np.nanquantile(see, [1 / 3, 2 / 3]).tolist(),
           seeing_third_mean_T=[float(np.nanmean(see[np.searchsorted(np.nanquantile(see, [1 / 3, 2 / 3]), see) == s])) for s in range(3)],
           colour_split=gmed, colour_quartile_edges=qe.tolist(),
           gaia_clean_frac={k: [float(GC[R & v & (mb == j)].mean()) if (R & v & (mb == j)).sum() else None for j in range(4)]
                            for k, v in dict(all=np.ones(len(mag), bool), **CS).items()},
           n_R_cells={k: [int((R & v & (mb == j)).sum()) for j in range(4)] for k, v in SPLITS.items()}, models={})
print('colour quartile edges', qe, flush=True)
for k, v in out['gaia_clean_frac'].items(): print('Gaia-clean share', k, ['%.2f' % x if x is not None else 'nan' for x in v], flush=True)
for mo in models:
    M = A[mo]; Tm, g1m = M[:, 2], M[:, 0]
    ok = R & np.isfinite(Tm) & (Tm > 0) & np.isfinite(g1s) & np.isfinite(g1m)
    Sx = Ts - Tm; pct = 100 * (Ts / Tm - 1); D1 = 2 * (Ts * g1s - Tm * g1m); Ax = (Sx + D1) / 2; Ay = (Sx - D1) / 2
    ok &= np.abs(Ts / Tm - 1) < 0.2          # blends and mismatches, as in the fits
    o = {}
    for sn, sm in SPLITS.items():
        c = {}
        for q, y in dict(pct=pct, Sx=Sx, Ax=Ax, Ay=Ay).items():
            c[q] = [cellmean(y, ok & sm & (mb == j)) for j in range(4)]
            c['slope_' + q] = slope(y, ok & sm & (mb >= 0))
        o[sn] = c
    out['models'][mo] = o
    a = o['all']
    print('%-14s pct by r18..21: %s | Sx 1e-4 as2: %s | slope Sx/mag 1e-4: %s  Ax %s  Ay %s' % (
        mo, ' '.join('%+.2f' % x[0] if x else '  nan' for x in a['pct']), ' '.join('%+.1f' % (1e4 * x[0]) if x else 'nan' for x in a['Sx']),
        '%+.2f+-%.2f' % tuple(1e4 * np.array(a['slope_Sx'])), '%+.2f' % (1e4 * a['slope_Ax'][0]), '%+.2f' % (1e4 * a['slope_Ay'][0])), flush=True)
json.dump(out, open(OUT, 'w'), indent=1)
print('wrote', OUT)
