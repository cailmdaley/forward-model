"""Stars PSFEx fits per chip, and rho1 split by the origin of the star pair (same chip, other chip of the same exposure,
other exposure), per branch and paired across branches on the reserve stars both hold.

The PSF lead's reading of v2.0.0 (finding psf-model-error-by-star-pair-origin): same-chip rho1 = a + b/N, the noise of
the per-chip fit. If so, a branch that fits more stars per chip lowers same-chip rho1 by the change in <1/N>, and leaves
the cross-chip part alone. This tests that on g2c25.

usage: [REGION=patch12] python perchip.py OUT.json BRANCH...   (BRANCH names from stages.py; first is the reference for pairing)
"""
import glob, io, json, os, sys, tarfile
import numpy as np
import h5py
from astropy.io import fits
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stages as S

OUT, BR = sys.argv[1], sys.argv[2:]
EDGES = np.array([0.4, 0.8, 1.5, 2.8, 5.0, 10.0, 20.0])          # arcmin
WIDE = (1.0, 3.0)                                                 # the 1-3 arcmin band the paired rho1 drop was measured in


def prod(b):
    """the branch's products directories (every finished chunk of a chunked region) and its cache key"""
    R = os.environ.get('REGION', 'g2c25')
    return S.chunk_products(R, b), S.key(R, b, 'campaign')[0]


def fitted(ps):
    """(exp, ccd) -> ACCEPTED, LOADED, CHI2 from the PSFEx model headers"""
    o = {}
    for t in [t for p in ps for t in glob.glob(p + '/exp/*/*/psf/*.tar')]:
        with tarfile.open(t) as tf:
            for m in tf.getmembers():
                if not m.name.endswith('.psf'): continue
                e, c = m.name[:-4].split('-')[-2:]
                h = fits.open(io.BytesIO(tf.extractfile(m).read()))[1].header
                o[(int(e), int(c))] = (int(h['ACCEPTED']), int(h['LOADED']), float(h.get('CHI2', np.nan)))
    return o


def stars(ps):
    es = {}                                     # chunks share exposures: each exposure once
    for p in ps:
        f = h5py.File(glob.glob(p + '/full_starcat_*.hdf5')[0], 'r')['exposures']
        for e in f.keys(): es.setdefault(e, f[e])
    d = np.concatenate([es[e][:] for e in sorted(es)])
    T, Tp = d['HSM_T_STAR'].astype(float), d['HSM_T_PSF'].astype(float)
    with np.errstate(all='ignore'): dT = (T - Tp) / T
    k = (d['HSM_FLAG_PSF'] == 0) & (d['HSM_FLAG_STAR'] == 0) & d['ACCEPTED'].astype(bool) & np.isfinite(dT) & (np.abs(dT) < 0.5)
    d = d[k]
    return dict(ra=d['RA'].astype(float), dec=d['DEC'].astype(float), exp=d['EXP_ID'].astype(np.int64), ccd=d['CCD_NB'].astype(np.int64),
                q1=(d['HSM_G1_STAR'] - d['HSM_G1_PSF']).astype(float), q2=(d['HSM_G2_STAR'] - d['HSM_G2_PSF']).astype(float))


def pairsums(s, Nfit):
    """per exposure and per origin (0 same chip, 1 other chip same exposure, 2 other exposure): sum of q.q* and pair
    count in each separation bin, plus per-chip-N-weighted sums for the same-chip pairs. Pairs of different exposures
    are credited half to each exposure in xi/np (so the sums over exposures are the totals) and fully to each in
    xf/nf, so that total - xf[e] is the sum with every pair touching exposure e removed (the jackknife's deletion)."""
    ue, ie = np.unique(s['exp'], return_inverse=True); ne = len(ue); nb = len(EDGES) - 1
    xi = np.zeros((ne, 3, nb + 1)); np_ = np.zeros((ne, 3, nb + 1)); xf = np.zeros_like(xi); nf = np.zeros_like(xi); invN = np.zeros((ne, nb + 1))
    d0 = np.radians(np.median(s['dec']))
    x = s['ra'] * np.cos(d0) * 60; y = s['dec'] * 60
    # sky cells of 20 arcmin so only nearby pairs are formed
    cx = np.floor(x / 20).astype(int); cy = np.floor(y / 20).astype(int)
    cells = {}
    for i, c in enumerate(zip(cx, cy)): cells.setdefault(c, []).append(i)
    cells = {c: np.array(v) for c, v in cells.items()}
    N = np.array([Nfit.get((int(e), int(c)), (0,))[0] for e, c in zip(s['exp'], s['ccd'])], float)
    for (a, b_), I in cells.items():
        for da in (0, 1):
            for db in (-1, 0, 1):
                if (da, db) < (0, 0) or (da == 0 and db < 0): continue
                J = cells.get((a + da, b_ + db))
                if J is None: continue
                same = da == 0 and db == 0
                ii, jj = np.meshgrid(I, J, indexing='ij'); ii, jj = ii.ravel(), jj.ravel()
                if same: m = ii < jj; ii, jj = ii[m], jj[m]
                r = np.hypot(x[ii] - x[jj], y[ii] - y[jj])
                bi = np.searchsorted(EDGES, r) - 1; ok = (bi >= 0) & (bi < nb)
                wide = (r >= WIDE[0]) & (r < WIDE[1])
                for sel, col in ((ok, None), (wide, nb)):
                    i2, j2 = ii[sel], jj[sel]; b2 = bi[sel] if col is None else np.full(sel.sum(), nb)
                    v = s['q1'][i2] * s['q1'][j2] + s['q2'][i2] * s['q2'][j2]
                    se = s['exp'][i2] == s['exp'][j2]; sc = se & (s['ccd'][i2] == s['ccd'][j2])
                    org = np.where(sc, 0, np.where(se, 1, 2))
                    for side in (i2, j2):
                        np.add.at(xi, (ie[side], org, b2), 0.5 * v); np.add.at(np_, (ie[side], org, b2), 0.5)
                    x2 = org == 2      # cross-exposure pairs: full credit to both ends; same-exposure pairs once
                    for side, sel2 in ((i2, np.ones(len(v), bool)), (j2, x2)):
                        np.add.at(xf, (ie[side[sel2]], org[sel2], b2[sel2]), v[sel2]); np.add.at(nf, (ie[side[sel2]], org[sel2], b2[sel2]), 1.)
                    with np.errstate(divide='ignore'):
                        np.add.at(invN, (ie[i2[sc]], b2[sc]), 1 / N[i2[sc]])
    return ue, (xi, xf), (np_, nf), invN


def jk(vals):
    v = np.asarray(vals); n = len(v); return float(np.sqrt((n - 1) / n * ((v - v.mean(0)) ** 2).sum(0)))


def ratio(xs, ns, drop=None):
    """xs, ns = (half-credit, full-credit) per exposure; drop removes every pair touching that exposure"""
    if drop is None: return xs[0].sum(0) / ns[0].sum(0)
    return (xs[0].sum(0) - xs[1][drop]) / (ns[0].sum(0) - ns[1][drop])


out = dict(edges_arcmin=EDGES.tolist(), wide_arcmin=WIDE, origins=['same chip', 'other chip, same exposure', 'other exposure'], branches={})
ST, NF = {}, {}
for b in BR:
    p, k = prod(b)
    NF[b] = fitted(p); st = stars(p); ST[b] = st
    acc = np.array([v[0] for v in NF[b].values()]); lo = np.array([v[1] for v in NF[b].values()])
    ue, xs, ns, iN = pairsums(st, NF[b])
    full = ratio(xs, ns); err = np.array([[[jk([ratio(xs, ns, i)[o, j] for i in range(len(ue))]) for j in range(xs[0].shape[2])] for o in range(3)]])[0]
    # chips by fitted count, same-chip rho1 in the 1-3 arcmin band and at the smallest separations (0.4-1.5)
    Nst = np.array([NF[b].get((int(e), int(c)), (0,))[0] for e, c in zip(st['exp'], st['ccd'])])
    print(b, 'reserve stars on a chip with no fitted count:', int((Nst == 0).sum()), 'of', len(Nst), flush=True)
    out['branches'][b] = dict(n_reserve_no_fit=int((Nst == 0).sum()), key=k, n_chips=len(acc), fitted_per_chip=dict(mean=float(acc.mean()), median=float(np.median(acc)),
                              p10=float(np.percentile(acc, 10)), p90=float(np.percentile(acc, 90)), zero=int((acc == 0).sum())),
                              loaded_per_chip_mean=float(lo.mean()), reserve_per_chip_mean=float(len(st['q1']) / max(len(np.unique(st['exp'] * 100 + st['ccd'])), 1)),
                              n_reserve=int(len(st['q1'])), rho1=full.tolist(), rho1_err=err.tolist(),
                              pair_counts=ns[0].sum(0).tolist(), mean_invN_same_chip=(iN.sum(0) / np.maximum(ns[0][:, 0].sum(0), 1)).tolist())
    print(b, 'fitted/chip mean %.1f median %.0f' % (acc.mean(), np.median(acc)), 'same-chip rho1 1-3 %.2e +- %.2e' % (full[0, -1], err[0, -1]),
          'other-chip %.2e +- %.2e' % (full[1, -1], err[1, -1]), 'other-exp %.2e +- %.2e' % (full[2, -1], err[2, -1]), flush=True)

# by fitted-count class, per branch: same-chip rho1 at 0.4-1.5 arcmin and in 1-3
CL = [(0, 40), (40, 70), (70, 100), (100, 10000)]
for b in BR:
    st = ST[b]; Nst = np.array([NF[b].get((int(e), int(c)), (0,))[0] for e, c in zip(st['exp'], st['ccd'])])
    rows = []
    for lo_, hi_ in CL:
        m = (Nst >= lo_) & (Nst < hi_)
        if m.sum() < 50: continue
        sub = {f: v[m] for f, v in st.items()}
        ue, xs, ns, _ = pairsums(sub, NF[b])
        r = ratio(xs, ns); e = [jk([ratio(xs, ns, i)[0, j] for i in range(len(ue))]) for j in (0, 1, xs[0].shape[2] - 1)]
        rows.append(dict(N_fit=[lo_, hi_], n_stars=int(m.sum()), mean_N=float(Nst[m].mean()), same_chip_0p4_0p8=[float(r[0, 0]), e[0]],
                         same_chip_0p8_1p5=[float(r[0, 1]), e[1]], same_chip_1_3=[float(r[0, -1]), e[2]], pairs_same_1_3=float(ns[0][:, 0, -1].sum())))
    out['branches'][b]['same_chip_by_fitted_N'] = rows

# paired, on the reserve stars both branches hold, jackknifed together over exposures
ref = BR[0]
def key(d):
    return (d['exp'] * 10 ** 6 + np.round(d['ra'] * 7200).astype(np.int64) % 10 ** 6) * 10 ** 6 + np.round(d['dec'] * 7200).astype(np.int64) % 10 ** 6
out['paired'] = {}
for b in BR[1:]:
    _, ia, ib = np.intersect1d(key(ST[b]), key(ST[ref]), return_indices=True)
    A = {f: v[ia] for f, v in ST[b].items()}; Rr = {f: v[ib] for f, v in ST[ref].items()}
    ue, xa, na, iNa = pairsums(A, NF[b]); _, xr, nr, iNr = pairsums(Rr, NF[ref])
    d = lambda i=None: ratio(xa, na, i) - ratio(xr, nr, i)
    D = d(); E = np.array([[jk([d(i)[o, j] for i in range(len(ue))]) for j in range(xa[0].shape[2])] for o in range(3)])
    R0 = ratio(xr, nr)
    # what a + b/N predicts for the same-chip change, with b from the lead's v2.0.0 fit (150e-6, with N there the held-back
    # count) rescaled: only the ratio <1/N>_b / <1/N>_ref is used, applied to the reference's own same-chip rho1
    invA = iNa.sum(0) / np.maximum(na[0][:, 0].sum(0), 1); invR = iNr.sum(0) / np.maximum(nr[0][:, 0].sum(0), 1)
    out['paired'][b] = dict(ref=ref, n_common=int(len(ia)), diff=D.tolist(), err=E.tolist(), ref_rho1=R0.tolist(),
                            mean_invN_same_chip=[invA.tolist(), invR.tolist()],
                            pred_same_chip_diff_if_all_1_over_N=(R0[0] * (invA / np.where(invR > 0, invR, np.nan) - 1)).tolist(),
                            pred_same_chip_diff_if_excess_over_other_chip_1_over_N=((R0[0] - R0[1]) * (invA / np.where(invR > 0, invR, np.nan) - 1)).tolist())
    print('paired', b, '-', ref, 'n', len(ia), '1-3 arcmin: same-chip %.2e +- %.2e (pred if all 1/N %.2e), other-chip %.2e +- %.2e, other-exp %.2e +- %.2e' % (
        D[0, -1], E[0, -1], out['paired'][b]['pred_same_chip_diff_if_all_1_over_N'][-1], D[1, -1], E[1, -1], D[2, -1], E[2, -1]), flush=True)
json.dump(out, open(OUT, 'w'), indent=1)
