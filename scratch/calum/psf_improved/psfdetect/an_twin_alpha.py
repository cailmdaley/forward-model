"""One-point PSF leakage on the twin's no-shear sim (SIMULATED), two ShapePipe arms on the same images, paired by tile.

  python an_twin_alpha.py REF_CAT TEST_CAT OUT.json [REF_LABEL TEST_LABEL]

Also s = sum(e p)/sum(p p) without mean subtraction (the patch-mean PSF, g2 ~ +0.012, adds lever arm; in a no-shear
sim the mean e has no other source than leakage and noise). alpha = pooled Cov(e, p)/Var(p) about the means (both components), e = metacal noshear g, p = NGMIX PSF_ORIG g;
calibrated alpha = alpha_raw / R with R = <R_gamma> + R_S (mean of the 11 and 22 diagonals). R_gamma from the 1p/1m
(2p/2m) branches of the selected objects; R_S = (<e>_{cut on 1p} - <e>_{cut on 1m}) / 0.02, the cut re-made on each
branch's own T, flux and flags. Selection (twin, no masks): FLAGS <= 2 (blend/neighbour bits allowed, as
psf_lead/faint_detection/twin_truth.py), NGMIX_IMAFLAGS_ISO == 0, NGMIX_MCAL_FLAGS == 0, branch flags 0, |g| < 1,
MAG_AUTO > 17.5 (no faint cap, so the faint bins exist), S/N = FLUX/FLUX_ERR > snr, T/T_PSF_ORIG > size.
Samples: overall and by MAG_AUTO and S/N bins. Intrinsic: detections matched to a truth galaxy within 0.6" (not to a
star) carry G1_INT/G2_INT; alpha_int (selection on intrinsic shape) and alpha_raw - R alpha_int (the rest: noise
selection, PSF errors) on that matched subset. Errors: delete-one-tile jackknife; differences TEST - REF jackknifed
jointly (same tiles left out), so the pairing removes the common sky.
"""
import sys, json
import numpy as np, h5py
from astropy.io import fits
from scipy.spatial import cKDTree

REF, TEST, OUT = sys.argv[1:4]
LAB = sys.argv[4:6] if len(sys.argv) > 5 else ['ref', 'test']
SIMS = '/scratch/cmurray/psf_improved/twin/g2c25/sims/skills_river1_shared'
SH = ['NOSHEAR', '1P', '1M', '2P', '2M']
COLS = ['XWIN_WORLD', 'YWIN_WORLD', 'FLAGS', 'MAG_AUTO', 'NGMIX_IMAFLAGS_ISO', 'NGMIX_MCAL_FLAGS',
        'NGMIX_G1_PSF_ORIG_NOSHEAR', 'NGMIX_G2_PSF_ORIG_NOSHEAR', 'NGMIX_T_PSF_ORIG_NOSHEAR'] + \
       [f'NGMIX_{q}_{s}' for s in SH for q in ('G1', 'G2', 'T', 'FLUX', 'FLUX_ERR', 'FLAGS')]


def load(path):
    f = h5py.File(path, 'r'); g = f['patches'][list(f['patches'].keys())[0]]
    tiles = sorted(g.keys())
    d = {c: np.concatenate([g[t][c] for t in tiles]).astype(float) for c in COLS}
    d['tile'] = np.concatenate([np.full(len(g[t]), i) for i, t in enumerate(tiles)])
    return d, tiles


def truth_match(d):
    with fits.open(f'{SIMS}/truth.fits', memmap=True) as h:
        T = h[1].data
        lo, hi = d['XWIN_WORLD'].min() - .02, d['XWIN_WORLD'].max() + .02
        m = (T['RA'] > lo) & (T['RA'] < hi) & (T['DEC'] > d['YWIN_WORLD'].min() - .02) & (T['DEC'] < d['YWIN_WORLD'].max() + .02)
        t = {k: np.asarray(T[k][m]) for k in ('RA', 'DEC', 'G1_INT', 'G2_INT', 'MAG_R')}
    with fits.open(f'{SIMS}/stars.fits', memmap=True) as h:
        S = np.c_[np.asarray(h[1].data['RA']), np.asarray(h[1].data['DEC'])]
    cd = np.cos(np.deg2rad(np.median(d['YWIN_WORLD'])))
    P = np.c_[d['XWIN_WORLD'] * cd, d['YWIN_WORLD']]
    dist, i = cKDTree(np.c_[t['RA'] * cd, t['DEC']]).query(P)
    sd, _ = cKDTree(np.c_[S[:, 0] * cd, S[:, 1]]).query(P)
    ok = (dist < 0.6 / 3600) & ~(sd < dist)
    d['gi1'] = np.where(ok, t['G1_INT'][i], np.nan); d['gi2'] = np.where(ok, t['G2_INT'][i], np.nan)
    d['rtrue'] = np.where(ok, t['MAG_R'][i], np.nan)


def cut(d, s, size, snr):
    with np.errstate(all='ignore'):
        m = (d['FLAGS'] <= 2) & (d['NGMIX_IMAFLAGS_ISO'] == 0) & (d['NGMIX_MCAL_FLAGS'] == 0) & (d['MAG_AUTO'] > 17.5)
        m &= (d[f'NGMIX_FLAGS_{s}'] == 0) & (np.abs(d[f'NGMIX_G1_{s}']) < 1) & (np.abs(d[f'NGMIX_G2_{s}']) < 1)
        m &= d[f'NGMIX_FLUX_{s}'] / d[f'NGMIX_FLUX_ERR_{s}'] > snr
        m &= d[f'NGMIX_T_{s}'] / d['NGMIX_T_PSF_ORIG_NOSHEAR'] > size
        m &= np.isfinite(d['NGMIX_G1_PSF_ORIG_NOSHEAR']) & (d['NGMIX_G1_PSF_ORIG_NOSHEAR'] > -9) & (d['NGMIX_T_PSF_ORIG_NOSHEAR'] > 0)
    return m


def stats(d, sel, keep):
    """keep: per-object mask applied on top of every branch's cut (bins, tile left out). Returns the numbers."""
    m0 = sel['NOSHEAR'] & keep
    if m0.sum() < 20: return None
    e1, e2 = d['NGMIX_G1_NOSHEAR'][m0], d['NGMIX_G2_NOSHEAR'][m0]
    p1, p2 = d['NGMIX_G1_PSF_ORIG_NOSHEAR'][m0], d['NGMIX_G2_PSF_ORIG_NOSHEAR'][m0]
    vp = np.sum((p1 - p1.mean())**2) + np.sum((p2 - p2.mean())**2)
    a_raw = (np.sum((e1 - e1.mean()) * (p1 - p1.mean())) + np.sum((e2 - e2.mean()) * (p2 - p2.mean()))) / vp
    Rg = 0.5 * (np.mean(d['NGMIX_G1_1P'][m0] - d['NGMIX_G1_1M'][m0]) + np.mean(d['NGMIX_G2_2P'][m0] - d['NGMIX_G2_2M'][m0])) / 0.02
    Rs = 0.5 * ((np.mean(d['NGMIX_G1_NOSHEAR'][sel['1P'] & keep]) - np.mean(d['NGMIX_G1_NOSHEAR'][sel['1M'] & keep])) +
                (np.mean(d['NGMIX_G2_NOSHEAR'][sel['2P'] & keep]) - np.mean(d['NGMIX_G2_NOSHEAR'][sel['2M'] & keep]))) / 0.02
    R = Rg + Rs
    s_raw = (np.sum(e1 * p1) + np.sum(e2 * p2)) / (np.sum(p1**2) + np.sum(p2**2))   # no mean subtraction: the patch-mean PSF adds lever arm
    o = dict(n=int(m0.sum()), a_raw=a_raw, R_gamma=Rg, R_S=Rs, R=R, a_cal=a_raw / R, s_raw=s_raw, s_cal=s_raw / R,
             mean_e1=float(e1.mean()), mean_e2=float(e2.mean()))
    mt = np.isfinite(d['gi1'][m0])
    if mt.sum() > 20:
        g1, g2, q1, q2 = d['gi1'][m0][mt], d['gi2'][m0][mt], p1[mt], p2[mt]
        vq = np.sum((q1 - q1.mean())**2) + np.sum((q2 - q2.mean())**2)
        a_int = (np.sum((g1 - g1.mean()) * (q1 - q1.mean())) + np.sum((g2 - g2.mean()) * (q2 - q2.mean()))) / vq
        f1, f2 = e1[mt], e2[mt]
        a_m = (np.sum((f1 - f1.mean()) * (q1 - q1.mean())) + np.sum((f2 - f2.mean()) * (q2 - q2.mean()))) / vq
        o.update(n_truth=int(mt.sum()), a_int=a_int, a_rest_cal=(a_m - R * a_int) / R, frac_truth=float(mt.mean()))
    return o


def jk(D, size, snr, keepf):
    """Full-sample numbers and delete-one-tile replicates for each arm, same tiles."""
    out = {}
    for lab, d in D.items():
        sel = {s: cut(d, s, size, snr) for s in SH}
        k = keepf(d)
        full = stats(d, sel, k)
        reps = [stats(d, sel, k & (d['tile'] != t)) for t in range(25)]
        out[lab] = (full, reps)
    return out


def summarise(res):
    s = {}
    for lab, (full, reps) in res.items():
        if full is None: s[lab] = None; continue
        s[lab] = {}
        for q, v in full.items():
            r = np.array([x[q] for x in reps if x is not None and q in x])
            s[lab][q] = [float(v), float(np.sqrt(24 / 25 * np.sum((r - r.mean())**2)))] if q not in ('n', 'n_truth') else int(v)
    a, b = res[LAB[0]], res[LAB[1]]
    if a[0] and b[0]:
        s['diff'] = {}
        for q in ('a_raw', 'a_cal', 's_raw', 's_cal', 'R', 'a_int', 'a_rest_cal', 'mean_e2'):
            if q in a[0] and q in b[0]:
                r = np.array([y[q] - x[q] for x, y in zip(a[1], b[1]) if x and y and q in x and q in y])
                s['diff'][q] = [float(b[0][q] - a[0][q]), float(np.sqrt(24 / 25 * np.sum((r - r.mean())**2)))]
        s['diff']['n_ratio'] = b[0]['n'] / a[0]['n']
    return s


D = {}
for lab, p in zip(LAB, (REF, TEST)):
    d, tiles = load(p); truth_match(d); D[lab] = d
    print(lab, len(d['tile']), 'rows', flush=True)
MAGB = [('all', -99, 99), ('<23', -99, 23), ('23-24', 23, 24), ('24-24.5', 24, 24.5), ('>24.5', 24.5, 99), ('24.5-24.7', 24.5, 24.7)]
SNB = [('snr<10', 0, 10), ('10-15', 10, 15), ('15-30', 15, 30), ('>30', 30, 1e9)]
R = {}
for size in (0.707, 0.4, 0.3):
    for snr in (10, 7):
        key = f'T/Tpsf>{size} S/N>{snr}'; R[key] = {}
        for name, lo, hi in MAGB:
            R[key][f'mag {name}'] = summarise(jk(D, size, snr, lambda d: (d['MAG_AUTO'] >= lo) & (d['MAG_AUTO'] < hi)))
        for name, lo, hi in [('24-24.5', 24, 24.5), ('>24.5', 24.5, 99)]:
            # by true magnitude (truth-matched objects only): MAG_AUTO itself moves with the detection filter (the
            # isophotes that set the Kron aperture are on the filtered image; -0.02 mag coadd_psf, -0.04 map)
            R[key][f'rtrue {name}'] = summarise(jk(D, size, snr, lambda d: (d['rtrue'] >= lo) & (d['rtrue'] < hi)))
        for name, lo, hi in SNB:
            if hi <= snr: continue
            f = lambda d: (d['NGMIX_FLUX_NOSHEAR'] / d['NGMIX_FLUX_ERR_NOSHEAR'] >= lo) & (d['NGMIX_FLUX_NOSHEAR'] / d['NGMIX_FLUX_ERR_NOSHEAR'] < hi)
            R[key][f'snr {name}'] = summarise(jk(D, size, snr, f))
        x = R[key]['mag all']; y = R[key]['mag >24.5']
        print(key, 'all', x.get('diff'), '| >24.5', y.get('diff'), flush=True)
json.dump(dict(ref=REF, test=TEST, labels=LAB, results=R), open(OUT, 'w'), indent=1)
print('wrote', OUT)
