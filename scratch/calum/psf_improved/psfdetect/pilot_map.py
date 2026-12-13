"""Pilot of detect_kernel coadd_psf_map (runs in the container, PYTHONPATH = psfdetect/shapepipe-map/src).

  python pilot_map.py real|twin TILE OUTDIR

Writes OUTDIR/det-<mode>-<tile>.fits, the detection image built from the pilot's 16x16 coadd-PSF grid
(kernels/<mode>/<tile>/grid.npz, the same grid the workflow builds), and for twin tiles share-<tile>.npz: the coadd PSF's
g on a 32x32 grid (reference) against the bilinear interpolation of the 16x16 grid's g there (what the map follows),
and the tile mean (what coadd_psf follows).
"""
import sys, numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.interpolate import RegularGridInterpolator
from shapepipe.modules.psfex_interp_package import detect_kernel as dk
mode, t, out = sys.argv[1:4]
K = f'/scratch/cmurray/psf_improved/psfdetect/kernels/{mode}/{t}'
g = dict(np.load(f'{K}/grid.npz'))
if mode == 'real':
    img = '/project/def-mjhudson/cdaley/unions/data/image-sims/fields/g2-253-246/tiles/CFIS.253.246.r.fits'
    w = fits.getdata('/project/def-mjhudson/cdaley/unions/data/image-sims/fields/g2-253-246/tiles/CFIS.253.246.r.weight.fits.fz', 1)
else:
    td = t.replace('.', '-'); S = '/scratch/cmurray/psf_improved/twin/g2c25/sims/1z2z_skills_river1/images/SP_tiles'
    img = f'{S}/CFIS_simu_image-{td}.fits'; w = fits.getdata(f'{S}/CFIS_simu_weight-{td}.fits')
hdr = fits.getheader(img)
det = dk.detection_image(fits.getdata(img).astype(np.float64), w, g, 15)
fits.PrimaryHDU(det, header=hdr).writeto(f'{out}/det-{mode}-{t}.fits', overwrite=True)
if mode == 'twin':
    import importlib.util, sqlite3
    spec = importlib.util.spec_from_file_location('pk', '/project/6001537/cmurray/psf_improved/psfdetect/pilot_kernel_lib.py')
    pk = importlib.util.module_from_spec(spec); spec.loader.exec_module(pk)
    ccds = pk.ccds_for_tile('twin', t, sys.argv[4])
    g32 = dk.coadd_psf_grid(WCS(hdr), (hdr['NAXIS2'], hdr['NAXIS1']), ccds, n_grid=32, size=25)
    m32 = np.array([dk.moments(p) if n > 0 else (np.nan,) * 3 for p, n in zip(g32['psf'], g32['n_exp'])])
    m16 = np.array([dk.moments(p) if n > 0 else (np.nan,) * 3 for p, n in zip(g['psf'], g['n_exp'])])
    xs, ys = np.unique(g['x']), np.unique(g['y'])
    interp = []
    for c in (0, 1):
        A = m16[:, c].reshape(len(ys), len(xs))      # meshgrid(gx, gy) ravel: rows = y
        A = np.where(np.isfinite(A), A, np.nanmean(A))
        f = RegularGridInterpolator((ys, xs), A, bounds_error=False, fill_value=None)
        interp.append(f(np.c_[g32['y'], g32['x']]))
    np.savez(f'{out}/share-{t}.npz', g32=m32[:, :2], gmap=np.array(interp).T, gtile=np.nanmean(m16[:, :2], 0))
print(mode, t, 'done', flush=True)
