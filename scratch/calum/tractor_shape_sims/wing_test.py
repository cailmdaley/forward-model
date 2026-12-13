"""Does the missing outer envelope of HST quiescent truths turn DR10 spheroids into REX?

HST truths are zeroed outside the galaxy's own dilated F160W segment (prep_candels.py), which for z ~ 1 quiescent
galaxies at H < 23 drops part of the de Vaucouleurs envelope (GALFIT totals are ~0.1 mag brighter than the truths'
catalogue totals for n >= 2.5, ~0.02 for discs). Synthetic Sersic truths built the way the HST truths are
(native 0.06" pixels, deconvolved by a delta PSF times the 0.25" taper, prep_cosmos.deconvolve) are made whole and
truncated at the elliptical radius where the real quiescent truths reach zero (median over truth_q*, in r_half), at
r_half 3.5 px (as z ~ 1 quiescent truths) and 12 px (taper negligible). They are placed at the res, S/N and brick of
red-census spheroids (the Q jobs' census draws), through purity.py unchanged.

    python wing_test.py OUT_DIR jobs_q0.json,jobs_q1.json,jobs_q2.json truth_q0,truth_q1,truth_q2 [NPER]
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_cosmos import deconvolve, half_light
from scipy.special import gammaincinv

PIX, TAPER = 0.06, 0.25


def trunc_radius(truth_dirs, nmax=150):
    """Elliptical radius (in r_half) beyond which a quiescent truth's r image is zero: 99th percentile of the
    elliptical radius of its nonzero pixels, median over truths."""
    out = []
    for d in truth_dirs:
        for m in json.load(open(f'{d}/meta_galfit.json'))[:nmax]:
            T = np.load(f"{d}/{m['ident']}.npz")['T_r']
            y, x = np.mgrid[:T.shape[0], :T.shape[1]]
            c, s = np.cos(m['pa']), np.sin(m['pa'])
            dx, dy = x - m['cx'], y - m['cy']
            a = np.hypot(c * dx + s * dy, (-s * dx + c * dy) / m['q'])
            nz = np.abs(T) > 1e-6 * np.abs(T).max()
            out.append(np.percentile(a[nz], 99) / m['r_half_px'])
    return float(np.median(out)), float(np.percentile(out, 16)), float(np.percentile(out, 84))


def sersic(n, rh_px, q, pa, size, trunc=None):
    y, x = np.mgrid[:size, :size] - size // 2
    c, s = np.cos(pa), np.sin(pa)
    a = np.hypot(c * x + s * y, (-s * x + c * y) / q)
    b = gammaincinv(2 * n, 0.5)
    img = np.exp(-b * ((a + 0.5) / rh_px) ** (1 / n))  # +0.5: no infinite cusp pixel
    if trunc is not None:
        img[a > trunc * rh_px] = 0.0
    return img


def main(out, jobs, truths, nper=200):
    os.makedirs(out, exist_ok=True)
    tr, lo, hi = trunc_radius(truths.split(','))
    print(f'quiescent truths reach zero at {tr:.2f} r_half (16-84 %: {lo:.2f}-{hi:.2f})', flush=True)
    psf = np.zeros((31, 31)); psf[15, 15] = 1.0
    meta = []
    ident = 1
    for n in (4.0, 1.0):
        for rh in (3.5, 12.0):
            for cut in (None, tr):
                size = int(max(401, 2 * 60 * rh + 1)) | 1
                img = sersic(n, rh, 0.7, 0.3, size, cut)
                T, Tx, Ty, _ = deconvolve(img, psf, TAPER / PIX)
                hl = half_light(T)
                np.savez_compressed(f'{out}/{ident}.npz', T=T.astype(np.float32), Tx=Tx.astype(np.float32), Ty=Ty.astype(np.float32))
                meta.append(dict(ident=ident, n_in=n, rh_in_px=rh, trunc=cut, pix_arcsec=PIX, gf_n=n, gf_q=0.7, gf_re_kpc=np.nan,
                                 logM=np.nan, z_C=np.nan, rhalf_over_taper=hl['r_half_px'] * PIX / TAPER, **hl))
                print(ident, f'n {n} r_half {rh} px trunc {cut} -> r_half {hl["r_half_px"]:.2f} q {hl["q"]:.2f}', flush=True)
                ident += 1
    json.dump(meta, open(f'{out}/meta_galfit.json', 'w'), indent=1)
    J = [j for f in jobs.split(',') for j in json.load(open(f)) if j['cls_obs'] == 'spheroid']
    rng = np.random.default_rng(3)
    pick = [J[i] for i in rng.choice(len(J), nper, replace=False)]
    W = []
    for m in meta:
        for j in pick:  # the same placements for every truth: paired across variants
            W.append(dict(j, jid=len(W), ident=m['ident']))
    json.dump(W, open(f'{out}/jobs.json', 'w'))
    print(len(W), 'jobs', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], *(int(x) for x in sys.argv[4:5]))
