"""Copied from psf_lead/deschain/score.py (the DES-chain thread's scorer; read there, not edited), with two changes:
no piffsnr column, frame.json read by absolute path, every pair statistic (V, offset, rho) on same-fold pairs
only (stack.py's folds), and paired differences against r1, r1_cen and p07Ap. Scores the stack.py variants with the same statistics."""
"""Score every model of the DES-chain run on the common held-out stars.

  python score.py 'FIT_GLOB' OUT.json [NBOOT]

Per star and model: q = e_star - e_model (HSM g1, g2, sky frame), dT = (T_star - T_model)/T_star, and DES's
fourth-order analogues q4 = e4_star - e4_model, dT4 = (T4_star - T4_model)/T4_star with
e4 = (M31 + i M13)/M11^2 - 3 (M20 + i M02)/M11 and T4 = M22/M11 - 2 M11 (S25 eq. 4.12-4.13; Piff calculate_moments).
Models are drawn at the star's sub-pixel position (r1_cen: centred, as ShapePipe gives galaxies) and, for colour
models, at the star's own g-i.

Star sets (all held out of every fit): R = run 1's reserve stars; G = Gaia single stars (proper motion or parallax
> 5 sigma, no binary flags); D = objects inside the DES SizeMag window. 'hi': S/N_WIN > 120 (the faint-star effect).

Statistics, each with an exposure bootstrap (the same resamples for every model, so differences are paired):
- V: same-CCD residual variance (sum over components and CCD-exposures of pairs i != j of q_i q_j, over the
  number of pairs; q's global mean removed), the Piff pilot's statistic.
- rho: xi+ of rho1 <q q>, rho2 <e q>, rho3 <eT eT>, rho4 <q eT>, rho5 <e eT> (eT = e_model dT) and the
  fourth-order <q4 q4>, <q q4>, from same-exposure pairs only (exposures barely overlap here), in angular bins.
- mean dT on 'hi'; dT and q against magnitude, S/N, colour, peak flux.
- colour: within-CCD slope of dT against g-i, and of e along the zenith against g-i regressed on tan^2 z across
  exposures (refraction by colour), as fractions of run 1's.
- coherent per-exposure offset: variance of the exposure-mean q across exposures less its noise.
"""
import sys, glob, json, numpy as np
from scipy.spatial import cKDTree

fs = sorted(glob.glob(sys.argv[1])); OUT = sys.argv[2]; NB = int(sys.argv[3]) if len(sys.argv) > 3 else 200
D = [dict(np.load(f)) for f in fs]
models = [k for k in D[0] if D[0][k].ndim == 2 and D[0][k].shape[1] == 9 and k != 'star' and not k.startswith('t_')]
for d in D:
    for m in models:
        if m not in d: d[m] = np.full_like(d['star'], np.nan)
keys = ['exp', 'ccd', 'MAG_AUTO', 'SNR_WIN', 'r1_reserve', 'g_clean', 'des_like', 'gi', 'peak', 'XWIN_WORLD', 'YWIN_WORLD', 'xfp', 'yfp', 'star'] + models
A = {k: np.concatenate([d[k] for d in D]) for k in keys}
print(len(fs), 'exposures', len(A['exp']), 'scored stars; models', models, flush=True)
exps = np.unique(A['exp']); ne = len(exps); ei = np.searchsorted(exps, A['exp'])
# stack.py's star folds: pair statistics use same-fold pairs only (river change). Across folds, one star's cross-fitted
# correction holds the other's noise, which biases <q_i q_j> negative and would read as a gain that is not there.
_iix = np.concatenate([np.arange(len(d['exp'])) for d in D])
FOLD = ((A['exp'] * 1000003 + _iix * 7919) % 2147483647) % 4

# ---- zenith geometry per exposure (psf_atmosphere/prep.py: phi_zen in the (east, north) plane)
M = np.load('/project/6001537/cmurray/psf_lead/zenith/out/zen_exp.npz', allow_pickle=True)
nm = np.array([int(str(n).rstrip('p')) for n in M['names']]); pos = {n: i for i, n in enumerate(nm)}
ix = np.array([pos.get(int(e), -1) for e in exps])
phiz = np.where(ix >= 0, M['phi_zen'][ix], np.nan); tz2 = np.where(ix >= 0, 1 / np.cos(np.radians(90 - M['alt'][ix])) ** 2 - 1, np.nan)
FR = '/project/6001537/cmurray/psf_lead/deschain/frame.json'
FLIP = float(json.loads(open(FR).read())['u_east_sign'])
print('exposures with zenith geometry', np.isfinite(phiz).sum(), 'of', ne, '; u-axis sign to east', FLIP, flush=True)


def derived(x):
    g1, g2, T, M11, M20, M02, M22, M31, M13 = x.T.astype(float)
    e41 = M31 / M11 ** 2 - 3 * M20 / M11; e42 = M13 / M11 ** 2 - 3 * M02 / M11
    return g1, g2, T, e41, e42, M22 / M11 - 2 * M11


S = derived(A['star'])
good_star = np.isfinite(np.vstack(S)).all(0) & (S[2] > 0)
R = A['r1_reserve'].astype(bool); G = A['g_clean'].astype(bool); Dl = A['des_like'].astype(bool)
hi = A['SNR_WIN'] > 120
gi = A['gi'].astype(float)
# Scored stars are those a PSF model is for: peak below 20,000 ADU (above it stars read 6-57% larger than every model,
# saturation or non-linearity that SExtractor's flags do not catch; trend_peak/trend_mag keep them, to show it), and
# g-i inside the training range (0, 3.5) or unknown (colour models are not evaluated outside what they were fit on).
lin = A['peak'] < 2e4
colok = ~np.isfinite(gi) | ((gi > 0) & (gi < 3.5))
use = lin & colok
SETS = {'R': R & use, 'G': G & use, 'D': Dl & use, 'R_hi': R & hi & use, 'G_hi': G & hi & use}
print('scored fraction kept by peak < 2e4 and colour range: R %.3f G %.3f D %.3f' % tuple((s_ & use).sum() / max(s_.sum(), 1) for s_ in (R, G, Dl)), flush=True)

# rotation to (east, north) and the zenith frame per star
ph = phiz[ei]
def to_en(q1, q2):            # galsim sky frame -> (east, north): if u points west, mirror u
    return q1, FLIP * q2
def zen(q1, q2):
    a, b = to_en(q1, q2)
    return a * np.cos(2 * ph) + b * np.sin(2 * ph), -a * np.sin(2 * ph) + b * np.cos(2 * ph)

# ---- same-exposure pairs in angular bins (arcmin)
BINS = np.array([0.5, 1, 2, 3.5, 5, 10, 20, 40, 70])
def pairs_by_exp(mask):
    """For each exposure, index pairs (i, j), i < j, and their bin, among stars in mask."""
    out = {}
    X = np.c_[np.cos(np.radians(A['YWIN_WORLD'])) * np.cos(np.radians(A['XWIN_WORLD'])),
              np.cos(np.radians(A['YWIN_WORLD'])) * np.sin(np.radians(A['XWIN_WORLD'])), np.sin(np.radians(A['YWIN_WORLD']))]
    for e in range(ne):
        k = np.flatnonzero(mask & (ei == e))
        if len(k) < 2: continue
        t = cKDTree(X[k]); P = t.query_pairs(2 * np.sin(np.radians(BINS[-1] / 60) / 2), output_type='ndarray')
        if len(P) == 0: continue
        d = np.degrees(2 * np.arcsin(np.linalg.norm(X[k[P[:, 0]]] - X[k[P[:, 1]]], axis=1) / 2)) * 60
        b = np.searchsorted(BINS, d) - 1; ok = (b >= 0) & (b < len(BINS) - 1)
        ok &= FOLD[k[P[:, 0]]] == FOLD[k[P[:, 1]]]
        out[e] = (k[P[ok, 0]], k[P[ok, 1]], b[ok])
    return out

rng = np.random.default_rng(1)
# resample whole NIGHTS (exposure multiplicities follow): S is fitted on other exposures, N on same-night siblings,
# so exposures are not independent and an exposure bootstrap would understate the errors of a correction's gain
import pickle
_E = pickle.load(open('/project/6001537/cmurray/psf_report/out/maps.pkl', 'rb'))['exp']
_nm = {int(str(x).rstrip('p')): i for i, x in enumerate(_E['names'])}
_night = np.array([_E['night'][_nm[int(e)]] if int(e) in _nm else -1 - k for k, e in enumerate(exps)])
_un, _ni = np.unique(_night, return_inverse=True); _nn = len(_un)
BOOT = [np.bincount(rng.integers(0, _nn, _nn), minlength=_nn)[_ni] for _ in range(NB)]     # exposure multiplicities


def boot(num_e, den_e):
    """Ratio of exposure-summed numerators and denominators (arrays (ne, ...)), with bootstrap SD."""
    v = num_e.sum(0) / den_e.sum(0)
    b = np.array([(w[:, None] * num_e.reshape(ne, -1)).sum(0) / (w[:, None] * den_e.reshape(ne, -1)).sum(0) for w in BOOT])
    return v, b.reshape((NB,) + np.shape(v))


res = {'n_exp': int(ne), 'models': models, 'bins_arcmin': BINS.tolist(), 'sets': {}}
RHO = {}
for sname, smask in SETS.items():
    base = smask & good_star
    P = pairs_by_exp(base) if sname in ('R', 'G', 'D', 'R_hi', 'G_hi') else {}
    out = {'n': int(base.sum())}
    boots = {}
    for m in models:
        Mo = derived(A[m]); ok = base & np.isfinite(np.vstack(Mo)).all(0) & (Mo[2] > 0)
        q1, q2 = S[0] - Mo[0], S[1] - Mo[1]; dT = (S[2] - Mo[2]) / S[2]
        q41, q42 = S[3] - Mo[3], S[4] - Mo[4]
        p1, p2 = Mo[0], Mo[1]
        # V, same CCD
        qq = [q1 - np.nanmean(q1[ok]), q2 - np.nanmean(q2[ok])]
        key = (ei * 64 + A['ccd'].astype(int)) * 4 + FOLD
        num = np.zeros(ne); den = np.zeros(ne)
        for qc in qq:
            s1 = np.bincount(key[ok], qc[ok], ne * 256); s2 = np.bincount(key[ok], qc[ok] ** 2, ne * 256)
            num += (s1 ** 2 - s2).reshape(ne, 256).sum(1)
        cnt = np.bincount(key[ok], minlength=ne * 256).astype(float)
        den = (cnt * (cnt - 1)).reshape(ne, 256).sum(1)
        V, Vb = boot(num, np.maximum(den, 0) + 1e-300 * (den == 0))
        # mean dT, offsets
        cnte = np.bincount(ei[ok], minlength=ne).astype(float)
        mT, mTb = boot(np.bincount(ei[ok], dT[ok], ne), cnte)
        # coherent per-exposure offset: <qbar^2> - <var/n>, weighted by n
        o_num = np.zeros(ne);
        for qc in (q1, q2):
            kf = ei[ok] * 4 + FOLD[ok]; cf = np.bincount(kf, minlength=ne * 4).astype(float)
            s1 = np.bincount(kf, qc[ok], ne * 4); s2 = np.bincount(kf, qc[ok] ** 2, ne * 4)
            o_num += ((s1 ** 2 - s2) / np.maximum(cf - 1, 1)).reshape(ne, 4).sum(1)   # same-fold pairs, per exposure
        off, offb = boot(o_num, cnte)
        # rho statistics, same exposure
        F = {'rho1': (q1, q2, q1, q2), 'rho2': (p1, p2, q1, q2), 'rho3': (p1 * dT, p2 * dT, p1 * dT, p2 * dT),
             'rho4': (q1, q2, p1 * dT, p2 * dT), 'rho5': (p1, p2, p1 * dT, p2 * dT), 'rho4q4': (q41, q42, q41, q42), 'rhoqq4': (q1, q2, q41, q42)}
        nb = len(BINS) - 1
        rnum = {k: np.zeros((ne, nb)) for k in F}; rden = np.zeros((ne, nb))
        for e, (i, j, b) in P.items():
            w = ok[i] & ok[j]
            i, j, b = i[w], j[w], b[w]
            rden[e] += np.bincount(b, minlength=nb)
            for k, (a1, a2, c1, c2) in F.items():
                v = 0.5 * (a1[i] * c1[j] + a2[i] * c2[j] + a1[j] * c1[i] + a2[j] * c2[i])
                rnum[k][e] += np.bincount(b, v, nb)
        rho = {}
        for k in F:
            v, b = boot(rnum[k], rden + 1e-300)
            rho[k] = (v, b)
        # colour: within-CCD slope of dT and of e_zenith residual on g-i, per exposure; regress e_z slopes on tan^2 z
        okc = ok & np.isfinite(gi) & (gi > 0) & (gi < 3.5) & hi
        qz, qx = zen(q1, q2)
        cs_T = np.full(ne, np.nan); cs_z = np.full(ne, np.nan); cs_x = np.full(ne, np.nan); wz = np.zeros(ne)
        num_T = np.zeros(ne); den_T = np.zeros(ne)
        for e in range(ne):
            k = np.flatnonzero(okc & (ei == e))
            if len(k) < 30: continue
            c = A['ccd'][k].astype(int)
            dm = lambda y: y - (np.bincount(c, y, 64) / np.maximum(np.bincount(c, minlength=64), 1))[c]
            xc = dm(gi[k]); sxx = (xc * xc).sum()
            num_T[e] = (xc * dm(dT[k])).sum(); den_T[e] = sxx
            cs_z[e] = (xc * dm(qz[k])).sum() / sxx; cs_x[e] = (xc * dm(qx[k])).sum() / sxx; wz[e] = sxx
        sT, sTb = boot(num_T, den_T + 1e-300)
        okz = np.isfinite(cs_z) & np.isfinite(tz2) & (wz > 0)
        def kappa(cs, w):
            # slope through the origin of the per-exposure colour slope against tan^2 z, weighted by sum xc^2
            ww = w * okz; x = np.where(okz, tz2, 0); y = np.where(okz, cs, 0)
            return boot(ww * x * y, ww * x * x + 1e-300)
        kz, kzb = kappa(cs_z, wz); kx, kxb = kappa(cs_x, wz)
        o = dict(V=V, V_sd=Vb.std(), V_e=(num / np.where(den > 0, den, np.nan)).tolist(), den_e=den.tolist(), meandT=mT, meandT_sd=mTb.std(), offset=off, offset_sd=offb.std(),
                 colslope_T=sT, colslope_T_sd=sTb.std(), kappa_z=kz, kappa_z_sd=kzb.std(), kappa_x=kx, kappa_x_sd=kxb.std(),
                 rho={k: dict(v=v.tolist(), sd=b.std(0).tolist()) for k, (v, b) in rho.items()}, n=int(ok.sum()))
        out[m] = o
        boots[m] = dict(V=Vb, meandT=mTb, offset=offb, kz=kzb, sT=sTb, rho1=rho['rho1'][1], rho4q4=rho['rho4q4'][1])
        print(sname, m, 'n', ok.sum(), 'V %.3g +- %.2g' % (V, Vb.std()), 'dT %.4f' % mT, 'kz %.3g kx %.3g' % (kz, kx), flush=True)
    # paired ratios and differences against each reference (same bootstrap resamples, so errors are paired)
    for rn in ('r1', 'r1_cen', 'p07Ap'):
        ref = boots.get(rn)
        if ref is None: continue
        for m in models:
            b = boots[m]; v = out[m].setdefault('vs', {})
            v[rn] = dict(V_ratio=float(out[m]['V'] / out[rn]['V']), V_ratio_sd=float((b['V'] / ref['V']).std()),
                         ddT=float(out[m]['meandT'] - out[rn]['meandT']), ddT_sd=float((b['meandT'] - ref['meandT']).std()),
                         doffset=float(out[m]['offset'] - out[rn]['offset']), doffset_sd=float((b['offset'] - ref['offset']).std()),
                         drho1=(np.array(out[m]['rho']['rho1']['v']) - np.array(out[rn]['rho']['rho1']['v'])).tolist(),
                         drho1_sd=(b['rho1'] - ref['rho1']).std(0).tolist(),
                         drho4q4=(np.array(out[m]['rho']['rho4q4']['v']) - np.array(out[rn]['rho']['rho4q4']['v'])).tolist(),
                         drho4q4_sd=(b['rho4q4'] - ref['rho4q4']).std(0).tolist())
    res['sets'][sname] = out

# ---- residual trends on G (Gaia stars, held out) for every model: magnitude, S/N, colour, peak
def trend(xv, edges, mask):
    o = {}
    for m in models:
        Mo = derived(A[m]); ok = mask & good_star & np.isfinite(np.vstack(Mo)).all(0)
        dT = (S[2] - Mo[2]) / S[2]; q1 = S[0] - Mo[0]; q2 = S[1] - Mo[1]
        b = np.digitize(xv, edges) - 1; rows = []
        for j in range(len(edges) - 1):
            k = ok & (b == j)
            if k.sum() < 20: rows.append(None); continue
            ee = ei[k]; n_e = np.bincount(ee, minlength=ne).astype(float)
            vals = []
            for y in (dT[k], q1[k], q2[k]):
                v, bb = boot(np.bincount(ee, y, ne), n_e + 1e-300); vals += [float(v), float(bb.std())]
            rows.append([int(k.sum())] + vals)
        o[m] = rows
    return dict(edges=list(map(float, edges)), rows=o)
res['trend_mag'] = trend(A['MAG_AUTO'], np.array([15, 16, 17, 17.5, 18, 18.5, 19, 19.5, 20, 20.5, 21, 21.5, 22, 22.5]), G | R)
res['trend_snr'] = trend(np.log10(A['SNR_WIN']), np.log10([10, 20, 40, 80, 120, 200, 400, 1000, 3000, 1e5]), G | R)
res['trend_gi'] = trend(gi, np.array([0, 0.4, 0.7, 1.0, 1.3, 1.6, 2.0, 2.4, 2.8, 3.5]), (G | R) & hi & lin)
res['trend_peak_lin'] = trend(np.log10(np.maximum(A['peak'], 1)), np.log10([100, 200, 500, 1000, 2000, 5000, 10000, 15000, 20000]), (G | R) & colok)
res['trend_mag_lin'] = trend(A['MAG_AUTO'], np.array([16, 17, 17.5, 18, 18.5, 19, 19.5, 20, 20.5, 21, 21.5, 22]), (G | R) & use)
res['trend_peak'] = trend(np.log10(np.maximum(A['peak'], 1)), np.log10([100, 300, 1000, 3000, 10000, 20000, 40000, 70000]), G | R)
json.dump(res, open(OUT, 'w'), default=float)
print('wrote', OUT)
