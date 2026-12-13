"""Focal-plane coordinates for every v2.0.0 reserve star, from a fixed MegaCam layout learned from the stars' WCS.

MegaPrime sits at prime focus on an equatorial mount with no rotator, so the focal plane keeps a fixed orientation
on the sky. On exposures where every CCD has stars, each star's gnomonic offset (xi, eta) [arcmin] from the exposure's
centre is regressed, per CCD, on (x, y) pixels: an affine map, so flipped readouts take care of themselves. The
exposure centre is iterated: start at the median star, then shift so the per-CCD affine maps agree across exposures.
Outputs out/fp.npz: per star u, v [arcmin] (focal plane, +v north), cell index (CCD x 2 x 4 sub-cells), and the
per-CCD affine coefficients. Also per-exposure pointing (ra0, dec0).
  python layout.py"""
import numpy as np
z = np.load('/project/6001537/cmurray/psf_leakage_nongauss/out/stars_flat.npz')
exp, ccd = z['exp'], z['ccd'].astype(int); x, y = z['x'].astype(float), z['y'].astype(float)
ra, dec = np.radians(z['ra']), np.radians(z['dec'])
ne = exp.max() + 1; nc = ccd.max() + 1
print('stars', len(exp), 'exposures', ne, 'ccds', np.unique(ccd), 'x', x.min(), x.max(), 'y', y.min(), y.max(), flush=True)

def tangent(ra0, dec0):
    r0, d0 = ra0[exp], dec0[exp]
    c = np.sin(dec)*np.sin(d0) + np.cos(dec)*np.cos(d0)*np.cos(ra - r0)
    xi = np.cos(dec)*np.sin(ra - r0)/c; eta = (np.sin(dec)*np.cos(d0) - np.cos(dec)*np.sin(d0)*np.cos(ra - r0))/c
    return np.degrees(xi)*60, np.degrees(eta)*60

# start: per-exposure median position (unit vectors to handle RA wrap)
def vmed(w):
    X = np.bincount(exp, np.cos(dec)*np.cos(ra), ne); Y = np.bincount(exp, np.cos(dec)*np.sin(ra), ne); Z = np.bincount(exp, np.sin(dec), ne)
    return np.arctan2(Y, X) % (2*np.pi), np.arctan2(Z, np.hypot(X, Y))
ra0, dec0 = vmed(None)
nccd_per_exp = np.array([len(np.unique(ccd[exp == e])) if False else 0 for e in range(0)])
cnt = np.zeros((ne, nc), int); np.add.at(cnt, (exp, ccd), 1)
full = (cnt > 0).sum(1) == (cnt.sum(0) > 0).sum()
print('exposures with all CCDs', full.sum(), flush=True)
A = np.stack([np.ones_like(x), x/1000, y/1000], 1)
for it in range(4):
    xi, eta = tangent(ra0, dec0)
    coef = np.zeros((nc, 2, 3))
    sel = full[exp]
    for c in range(nc):
        m = sel & (ccd == c)
        if m.sum() < 10: continue
        coef[c, 0] = np.linalg.lstsq(A[m], xi[m], rcond=None)[0]; coef[c, 1] = np.linalg.lstsq(A[m], eta[m], rcond=None)[0]
    u = (A*coef[ccd, 0]).sum(1); v = (A*coef[ccd, 1]).sum(1)
    # shift each exposure's centre so its stars sit on the layout: mean offset (xi-u, eta-v), small-angle
    dxi = np.bincount(exp, xi - u, ne)/np.maximum(cnt.sum(1), 1); deta = np.bincount(exp, eta - v, ne)/np.maximum(cnt.sum(1), 1)
    dec0 = dec0 + np.radians(deta/60); ra0 = ra0 + np.radians(dxi/60)/np.cos(dec0)
    rms = np.sqrt(np.mean((xi - u - dxi[exp])**2 + (eta - v - deta[exp])**2))*60
    print('iter', it, 'rms layout residual [arcsec]', rms, 'mean |shift| [arcmin]', np.mean(np.hypot(dxi, deta)), flush=True)
xi, eta = tangent(ra0, dec0)
u = (A*coef[ccd, 0]).sum(1); v = (A*coef[ccd, 1]).sum(1)
res = np.hypot(xi - u, eta - v)*60
print('final residual percentiles [arcsec]', np.percentile(res, [50, 90, 99, 99.9]))
# sub-cells: 2 along x (2048 px), 4 along y (4612 px)
cx = np.clip((x/1024).astype(int), 0, 1); cy = np.clip((y/1153).astype(int), 0, 3)
cell = (ccd*8 + cx*4 + cy).astype(np.int16)
for c in range(nc): print('ccd', c, 'centre u,v [arcmin] %.1f %.1f' % tuple((np.array([1, 1.024, 2.306]) @ coef[c].T)), 'scale [arcsec/px] %.4f' % (np.hypot(coef[c,0,1], coef[c,1,1])*60/1000*1000/1000*1000/1000*1), flush=True)
np.savez('out/fp.npz', u=u.astype(np.float32), v=v.astype(np.float32), cell=cell, coef=coef, ra0=np.degrees(ra0), dec0=np.degrees(dec0), layout_res=res.astype(np.float32))
