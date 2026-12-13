"""Four-band truth images from CANDELS/3D-HST COSMOS (Skelton et al. 2014 v4.0 mosaics, v4.1 catalogues),
matched to rest-frame DECam g, r, i, z at the LSx redshift bins. Runs in the intrinsic_alignments venv on nibi.

Per galaxy:
- cut-outs of F606W, F814W, F125W and F160W (0.06"/px), converted to f_nu (AB zero point 25) from the headers'
  PHOTFLAM / PHOTPLAM, local background removed, and everything outside the galaxy's own F160W segment
  (dilated by OWN_DIL px, other segments excluded) set to zero;
- each band deconvolved by its own 3D-HST PSF and multiplied by one Gaussian of FWHM TAPER (arcsec), so all
  four share one resolution (PSF-matched) and a colour gradient is never made by resolution;
- the DECam band b of LSx bin z_L is rest wavelength lam_b / (1 + z_L), which the galaxy at z_C shows at
  lam_b (1 + z_C) / (1 + z_L); its image is the linear interpolation in ln(lam) between the two HST bands
  that bracket it. Band ratios at fixed rest wavelength do not depend on redshift, so the truth's colours are
  the galaxy's own rest-frame colours, observed at z_L.
UVJ star-forming by default; --quiescent takes the Whitaker et al. 2012 quiescent box instead.
Galaxies are assigned to a bin whose stretch s = (1 + z_C) / (1 + z_L) keeps every DECam band inside
F606W..F160W (1.25 <= s <= 1.62), bins filled in order, each galaxy once; --swin and --zcwin narrow the window
(a matched-stretch set: --swin 1.25 1.32). With --same, the same galaxies fill every bin (z_C inside every bin's
window), so differences between bins are z_L alone. --fields draws from several 3D-HST fields.

The r-band truth carries the geometry (half-light ellipse, r_half) as for the one-band COSMOS truths.
Saved per galaxy: T_<b>, Tx_<b>, Ty_<b> for b in griz, and meta (colours F_b / F_r of the truth, the HST
weights per band, z_C, z_L, M*, UVJ, the truth's own S/N in r within its half-light region).

    python prep_candels.py --out /scratch/cmurray/tractor_sims/candels/truth_sf --n 16
    python prep_candels.py --out .../truth_s125 --fields cosmos uds aegis --swin 1.25 1.32 --n 40
    python prep_candels.py --out .../truth_zc08 --fields cosmos uds aegis --same --zcwin 0.77 0.834 --n 40
    python prep_candels.py --out .../purity_red/truth_q --fields cosmos uds aegis --quiescent --n 400 --rkpc 1 15 --logm 9.8 12
"""
import argparse
import glob
import json
import os
import numpy as np
from astropy.io import fits
from scipy.ndimage import binary_dilation
from prep_cosmos import deconvolve, half_light

D = '/scratch/cmurray/tractor_sims/candels'  # <D>/<field>/<field>_3dhst.*
PIX = 0.06
TAPER = 0.25  # arcsec FWHM: above F160W's 0.19", so the deconvolution gain stays bounded
HST = dict(F606W=5921., F814W=8057., F125W=12486., F160W=15369.)  # pivot wavelengths (A)
CATB = dict(F606W='f_f606w', F814W='f_f814w', F125W='f_f125w', F160W='f_f160w')
DEC = ('g', 'r', 'i', 'z')
LAM = dict(g=4800., r=6420., i=7810., z=9180.)  # as tsims.experiment.LAM
ZL = {0: 0.132, 1: 0.263, 2: 0.417}  # LSx bin medians, as tsims.experiment.ZBIN
SMIN, SMAX = 1.25, 1.62
OWN_DIL = 6  # px (0.36")


def weights(s):
    """HST band weights for each DECam band at stretch s: linear in ln(lam) between the bracketing pair."""
    names = list(HST)
    ll = np.log([HST[n] for n in names])
    out = {}
    for b in DEC:
        x = np.log(LAM[b] * s)
        j = int(np.clip(np.searchsorted(ll, x) - 1, 0, len(ll) - 2))
        t = (x - ll[j]) / (ll[j + 1] - ll[j])
        assert -1e-9 <= t <= 1 + 1e-9, (b, s)
        out[b] = {names[j]: 1 - t, names[j + 1]: t}
    return out


# ACS/WFC PHOTFLAM, PHOTPLAM as the COSMOS v4.0 headers give them; UDS's ACS mosaics carry 0 for both
ACS = dict(F606W=(7.8624958e-20, 5921.1147), F814W=(7.0331885e-20, 8056.9424))


def ab_to_zp25(h, band):
    """Multiply counts/s by this to get f_nu in AB zero-point-25 units."""
    fl, pl = h['PHOTFLAM'], h['PHOTPLAM']
    if not fl > 0:
        fl, pl = ACS[band]
    zp = -2.5 * np.log10(fl) - 21.10 - 5 * np.log10(pl) + 18.692
    return 10 ** (-0.4 * (zp - 25.0))


def uvj_quiescent(uv, vj):
    """Whitaker et al. 2012 UVJ quiescent box (0.5 < z < 1.5)."""
    return (uv > 1.3) & (vj < 1.6) & (uv > 0.88 * vj + 0.59)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--n', type=int, default=16, help='galaxies per LSx z bin')
    p.add_argument('--hmax', type=float, default=22.5, help='F160W total AB')
    p.add_argument('--rkpc', nargs=2, type=float, default=(3.0, 10.0), help='F160W circularised half-light, kpc')
    p.add_argument('--logm', nargs=2, type=float, default=(9.5, 11.2))
    p.add_argument('--seed', type=int, default=3)
    p.add_argument('--swin', nargs=2, type=float, default=(SMIN, SMAX), help='stretch window, every bin (inside SMIN..SMAX)')
    p.add_argument('--zcwin', nargs=2, type=float, default=(0.0, 9.0), help='z_C window, every bin')
    p.add_argument('--bins', nargs='+', type=int, default=list(ZL), help='LSx bins to fill')
    p.add_argument('--fields', nargs='+', default=['cosmos'], help='3D-HST fields with all four bands (cosmos, uds, aegis)')
    p.add_argument('--same', action='store_true', help='the same galaxies in every bin of --bins (isolates z_L from z_C)')
    p.add_argument('--quiescent', action='store_true', help='UVJ-quiescent galaxies instead of star-forming')
    p.add_argument('--dry', action='store_true', help='selection only')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from astropy.cosmology import Planck18
    rng = np.random.default_rng(a.seed)
    C = {}  # per field: catalogue rows, redshift, colours, mass, size, isolated candidates
    for fi, fld in enumerate(a.fields):
        pre = f'{D}/{fld}/{fld}_3dhst'
        cat = fits.getdata(f'{pre}.v4.1.cat.FITS')
        zout = fits.getdata(f'{pre}.v4.1.zout.FITS')
        rf = fits.getdata(f'{pre}.v4.1.master.RF.FITS')
        fout = fits.getdata(f'{pre}.v4.1.fout.FITS')
        assert (cat['id'] == zout['id']).all() and (cat['id'] == rf['id']).all() and (cat['id'] == fout['id']).all()
        z = np.where(zout['z_spec'] > 0, zout['z_spec'], zout['z_peak'])
        uv = -2.5 * np.log10(rf['l153'] / rf['l155'])
        vj = -2.5 * np.log10(rf['l155'] / rf['l161'])
        H = 25 - 2.5 * np.log10(np.clip(cat['f_f160w'], 1e-30, None))
        kpc = np.where(z > 0, Planck18.angular_diameter_distance(np.clip(z, 1e-3, None)).value * 1e3 / 206265, np.nan)
        rk = cat['flux_radius'] * PIX * kpc
        good = ((cat['use_phot'] == 1) & (cat['star_flag'] != 1) & (cat['near_star'] == 0) & (H < a.hmax)
                & (uvj_quiescent(uv, vj) == a.quiescent) & (fout['lmass'] >= a.logm[0]) & (fout['lmass'] <= a.logm[1])
                & (rk >= a.rkpc[0]) & (rk <= a.rkpc[1]) & np.isfinite(uv) & np.isfinite(vj))
        for b in CATB.values():
            good &= cat[b] > 0
        # isolation: no catalogue neighbour brighter than 10 % of the galaxy (F160W) within 4 flux radii + 1"
        xy = np.vstack([cat['x'], cat['y']]).T
        f = cat['f_f160w']
        cand = np.flatnonzero(good)
        iso = []
        for i in cand:
            d = np.hypot(*(xy - xy[i]).T)
            near = (d > 0) & (d < 4 * cat['flux_radius'][i] + 1.0 / PIX) & (f > 0.1 * f[i])
            if not near.any():
                iso.append(i)
        print(fld, 'candidates', len(cand), 'isolated', len(iso), flush=True)
        C[fld] = dict(fi=fi, name=fld.upper(), pre=pre, cat=cat, zout=zout, z=z, uv=uv, vj=vj, H=H, rk=rk, lmass=fout['lmass'], iso=np.array(iso, int))
    allz = np.concatenate([C[f]['z'][C[f]['iso']] for f in a.fields])
    allg = [(f, int(i)) for f in a.fields for i in C[f]['iso']]
    slo, shi = max(SMIN, a.swin[0]), min(SMAX, a.swin[1])
    taken, assign = set(), {}  # assign: (field, row) -> list of bins
    if a.same:
        # the same galaxies in every bin: z_C must fit every bin's stretch window
        ok = [g for g, zc in zip(allg, allz) if a.zcwin[0] <= zc <= a.zcwin[1]
              and all(slo <= (1 + zc) / (1 + ZL[k]) <= shi for k in a.bins)]
        pick = [ok[j] for j in rng.choice(len(ok), size=min(a.n, len(ok)), replace=False)] if ok else []
        print('same galaxies in bins', a.bins, 'pool', len(ok), 'picked', len(pick), flush=True)
        for g in pick:
            assign[g] = list(a.bins)
    else:
        for k in a.bins:
            s_ = (1 + allz) / (1 + ZL[k])
            pool = [g for g, ss, zc in zip(allg, s_, allz) if slo <= ss <= shi and a.zcwin[0] <= zc <= a.zcwin[1] and g not in taken]
            pick = [pool[j] for j in rng.choice(len(pool), size=min(a.n, len(pool)), replace=False)] if pool else []
            zc = [C[f]['z'][i] for f, i in pick]
            print('bin', k, 'pool', len(pool), 'picked', len(pick), 'z_C %.2f-%.2f' % (min(zc), max(zc)) if pick else '',
                  {f: sum(1 for g in pick if g[0] == f) for f in a.fields}, flush=True)
            for g in pick:
                taken.add(g)
                assign[g] = [k]

    if a.dry:
        return
    meta = []
    for fld in a.fields:
        mine = sorted(i for (f, i) in assign if f == fld)
        if not mine:
            continue
        F = C[fld]
        cat, zout, z, pre = F['cat'], F['zout'], F['z'], F['pre']
        seg = fits.getdata(f'{pre}.v4.0.F160W_seg.fits', memmap=True)
        imgs, whts, conv, psfs = {}, {}, {}, {}
        for b in HST:
            imgs[b] = fits.getdata(f'{pre}.v4.0.{b}_orig_sci.fits', memmap=True)
            whts[b] = fits.getdata(f'{pre}.v4.0.{b}_orig_wht.fits', memmap=True)
            conv[b] = ab_to_zp25(fits.getheader(f'{pre}.v4.0.{b}_orig_sci.fits'), b)
            psfs[b] = fits.getdata(glob.glob(f'{pre}.v4.0.{b}_psf.fits*')[0]).astype(float)
        print(fld, 'zp25 factors', conv, flush=True)
        for i in mine:
            for m in prep_one(cat[i], F, seg, imgs, whts, conv, psfs, assign[(fld, i)], a):
                meta.append(m)
    json.dump(meta, open(f'{a.out}/meta.json', 'w'), indent=1)


def prep_one(r, F, seg, imgs, whts, conv, psfs, bins, a):
    """Truths of one galaxy, one per LSx bin in bins. A galaxy that fills several bins (--same) gets ident
    id + 10^6 k in bin k; galaxies from field number fi get id + 10^5 fi (COSMOS keeps its own ids)."""
    i = int(np.flatnonzero(F['cat']['id'] == r['id'])[0])
    z = F['z']
    x0, y0 = int(round(r['x'] - 1)), int(round(r['y'] - 1))  # catalogue x, y are 1-based
    h = int(max(64, np.ceil(10 * r['flux_radius'])))
    sl = (slice(y0 - h, y0 + h + 1), slice(x0 - h, x0 + h + 1))
    sg = np.asarray(seg[sl])
    if sg.shape != (2 * h + 1, 2 * h + 1):
        print('skip edge', r['id']); return []
    own = sg == r['id']
    other = binary_dilation((sg > 0) & ~own, iterations=4)
    bg_pix = (sg == 0) & ~binary_dilation(own, iterations=8)
    # Only the galaxy's own segment, dilated by OWN_DIL px, is kept: elsewhere the HST sky noise would be
    # ranked into the half-light region of faint galaxies (r_half 4-8x too large) and drawn as static structure.
    keep = binary_dilation(own, iterations=OWN_DIL) & ~other
    cut, nvar = {}, {}
    for b in HST:
        im = np.asarray(imgs[b][sl], float) * conv[b]
        w = np.asarray(whts[b][sl], float)
        if (w[own] <= 0).any():
            print('skip coverage', r['id']); return []
        im = im - np.median(im[bg_pix])
        im[~keep] = 0.0
        cut[b] = im
        nvar[b] = float(np.median(1 / w[bg_pix & (w > 0)])) * conv[b] ** 2
    dec = {b: deconvolve(cut[b], psfs[b], TAPER / PIX) for b in HST}
    metas = []
    for k in bins:
        s = (1 + z[i]) / (1 + ZL[k])
        W = weights(s)
        out, flux = {}, {}
        for bb in DEC:
            for j, key in enumerate(('T', 'Tx', 'Ty')):
                out[f'{key}_{bb}'] = sum(wt * dec[hb][j] for hb, wt in W[bb].items()).astype(np.float32)
            flux[bb] = float(out[f'T_{bb}'].sum())
        if not flux['r'] > 0:
            print('skip empty r', r['id']); return metas
        hl = half_light(out['T_r'].astype(float))
        # catalogue check: the truth's F_b/F_r against the catalogue's PSF-matched total colours, same weights
        catf = {bb: sum(wt * r[CATB[hb]] for hb, wt in W[bb].items()) for bb in DEC}
        # truth S/N in r inside the half-light region (HST noise, before the taper's smoothing)
        nv_r = sum(wt ** 2 * nvar[hb] for hb, wt in W['r'].items())
        ident = int(r['id']) + 100000 * F['fi'] + (1000000 * k if a.same else 0)
        m = dict(ident=ident, hst_id=int(r['id']), field=F['name'], zbin=k, z_L=ZL[k], z_C=float(z[i]),
                 z_spec=float(F['zout']['z_spec'][i]), stretch=float(s), hst_weights=W, logM=float(F['lmass'][i]),
                 UV=float(F['uv'][i]), VJ=float(F['vj'][i]), H=float(F['H'][i]), r_kpc_f160w=float(F['rk'][i]),
                 flux_radius_px=float(r['flux_radius']),
                 col={bb: flux[bb] / flux['r'] for bb in DEC}, col_cat={bb: float(catf[bb] / catf['r']) for bb in DEC},
                 snr_half_r=float(0.5 * flux['r'] / np.sqrt(hl['npix_half'] * nv_r)),
                 shape=list(out['T_r'].shape), taper_arcsec=TAPER, deconv_gain_max={b: dec[b][3] for b in HST},
                 sersic_n=np.nan, zphot=float(z[i]), mag=float(F['H'][i]), sersic_q=np.nan, **hl)
        m['rhalf_over_taper'] = hl['r_half_px'] * PIX / TAPER
        m['pix_arcsec'] = PIX
        np.savez_compressed(f"{a.out}/{ident}.npz", **out)
        metas.append(m)
        print(ident, '%s bin %d z_C %.2f s %.2f logM %.1f r_half %.1f px q %.2f col g %.2f (cat %.2f) z %.2f (cat %.2f) S/N_half %.0f' %
              (F['name'], k, m['z_C'], s, m['logM'], hl['r_half_px'], hl['q'], m['col']['g'], m['col_cat']['g'], m['col']['z'],
               m['col_cat']['z'], m['snr_half_r']), flush=True)
    return metas


if __name__ == '__main__':
    main()
