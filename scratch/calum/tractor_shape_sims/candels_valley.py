"""The LSx red/blue cut rebuilt on the HST stand-ins, per LSx z bin.

HST galaxies at z_C ~ 0.4-1.3 are younger than LSx's: at z1-z2 the DECam g band samples rest 3400-3800 A, where z ~ 1
quiescent galaxies are far bluer than the z ~ 0.4 red sequence, so LSx's absolute g-r cut (meas/prep.json slices)
calls most of them blue. The cut is instead made as LSx makes it (shape_catalogue.valley_cut in plateau slices):
the foot of the red sequence, mu_red - 2 sigma_red, here from the HST population's own catalogue g-r at the bin's
z_L, with the DECam band weights of prep_candels.py at each galaxy's stretch. The r-magnitude tilt is ignored.

Every isolated galaxy passing prep_candels.py's cuts, both UVJ classes, in each bin's stretch window, is written with
its g-r, UVJ class, M*, size and van der Wel GALFIT n and q, so the share of UVJ-star-forming galaxies among
'red' ones (dusty or green discs that LSx calls red) can be taken at fixed (M*, R).

    python candels_valley.py OUT_DIR [--logm 9.0 12] [--rkpc 1 15] [--hmax 23]
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.cosmology import Planck18
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prep_candels import D, PIX, ZL, SMIN, SMAX, CATB, DEC, weights, uvj_quiescent
from purity_sample import galfit

BINS = np.arange(-0.5, 3.0, 0.02)


def red_foot(gr):
    """mu - 2 sigma of the red peak, as valley_cut in a plateau slice: mode of the 5-bin smoothed histogram,
    sigma from the half width at half maximum of the smoothed histogram on the red side. (LSx's valley_cut uses the
    unsmoothed one, on millions of galaxies per slice; with a few hundred HST galaxies per bin that moved the cut by
    0.1 mag between bins, so the smoothed width is used.)"""
    mid = 0.5 * (BINS[1:] + BINS[:-1])
    h0 = np.histogram(gr, BINS)[0].astype(float)
    h = np.convolve(h0, np.ones(5) / 5, mode='same')
    pr = int(np.argmax(h))
    j = pr
    while j + 1 < len(h) and h[j] > h[pr] / 2:
        j += 1
    sig = (mid[j] - mid[pr]) / 1.1774
    return float(mid[pr] - 2 * sig), float(mid[pr]), float(sig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('out')
    p.add_argument('--logm', nargs=2, type=float, default=(9.0, 12.0))
    p.add_argument('--rkpc', nargs=2, type=float, default=(1.0, 15.0))
    p.add_argument('--hmax', type=float, default=23.0)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for fi, fld in enumerate(('cosmos', 'uds', 'aegis')):
        pre = f'{D}/{fld}/{fld}_3dhst'
        cat = fits.getdata(f'{pre}.v4.1.cat.FITS')
        zout = fits.getdata(f'{pre}.v4.1.zout.FITS')
        rf = fits.getdata(f'{pre}.v4.1.master.RF.FITS')
        fout = fits.getdata(f'{pre}.v4.1.fout.FITS')
        G = galfit(fld)
        z = np.where(zout['z_spec'] > 0, zout['z_spec'], zout['z_peak'])
        uv = -2.5 * np.log10(rf['l153'] / rf['l155'])
        vj = -2.5 * np.log10(rf['l155'] / rf['l161'])
        H = 25 - 2.5 * np.log10(np.clip(cat['f_f160w'], 1e-30, None))
        kpc = np.where(z > 0, Planck18.angular_diameter_distance(np.clip(z, 1e-3, None)).value * 1e3 / 206265, np.nan)
        rk = cat['flux_radius'] * PIX * kpc
        good = ((cat['use_phot'] == 1) & (cat['star_flag'] != 1) & (cat['near_star'] == 0) & (H < a.hmax)
                & (fout['lmass'] >= a.logm[0]) & (fout['lmass'] <= a.logm[1]) & (rk >= a.rkpc[0]) & (rk <= a.rkpc[1])
                & np.isfinite(uv) & np.isfinite(vj))
        for b in CATB.values():
            good &= cat[b] > 0
        xy = np.vstack([cat['x'], cat['y']]).T
        f = cat['f_f160w']
        for i in np.flatnonzero(good):
            d = np.hypot(*(xy - xy[i]).T)
            if ((d > 0) & (d < 4 * cat['flux_radius'][i] + 1.0 / PIX) & (f > 0.1 * f[i])).any():
                continue
            for k, zl in ZL.items():
                s = (1 + z[i]) / (1 + zl)
                if not SMIN <= s <= SMAX:
                    continue
                W = weights(s)
                F = {bb: sum(wt * cat[CATB[hb]][i] for hb, wt in W[bb].items()) for bb in DEC}
                if not (F['g'] > 0 and F['r'] > 0):
                    continue
                gf = G.loc[int(cat['id'][i])] if int(cat['id'][i]) in G.index else None
                ok = gf is not None and gf.flag <= 1 and gf.re > 0
                rows.append(dict(field=fld.upper(), hst_id=int(cat['id'][i]), zbin=k, z_C=float(z[i]), stretch=float(s),
                                 g_r=float(-2.5 * np.log10(F['g'] / F['r'])), quiescent=bool(uvj_quiescent(uv[i], vj[i])),
                                 logM=float(fout['lmass'][i]), r_kpc_f160w=float(rk[i]), H=float(H[i]),
                                 gf_n=float(gf.n) if ok else np.nan, gf_q=float(gf.q) if ok else np.nan,
                                 gf_re_kpc=float(gf.re * kpc[i]) if ok else np.nan))
        print(fld, 'done', len(rows), flush=True)
    T = pd.DataFrame(rows)
    cuts = {}
    for k in ZL:
        t = T[T.zbin == k]
        c, mu, sig = red_foot(t.g_r[t.quiescent].to_numpy())
        c_all, mu_all, sig_all = red_foot(t.g_r[t.g_r > np.median(t.g_r)].to_numpy())
        red = t.g_r > c
        cuts[k] = dict(cut=c, mu_red=mu, sigma_red=sig, cut_from_red_half=c_all, n=int(len(t)), n_q=int(t.quiescent.sum()),
                       f_red=float(red.mean()), f_sf_among_red=float((~t.quiescent[red]).mean()),
                       f_q_blue=float((t.quiescent & ~red).sum() / max(t.quiescent.sum(), 1)),
                       f_sf_among_red_logm105=float((~t.quiescent[red & (t.logM > 10.5)]).mean()))
        print(k, json.dumps(cuts[k]), flush=True)
    T['red'] = [g > cuts[k]['cut'] for g, k in zip(T.g_r, T.zbin)]
    T.to_parquet(f'{a.out}/candels_colours.parquet', index=False)
    json.dump(cuts, open(f'{a.out}/valley.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
