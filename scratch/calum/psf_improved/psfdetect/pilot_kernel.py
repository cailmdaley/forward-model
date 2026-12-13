"""Pilot: detection kernels for g2c25 tiles from the exposures' PSFEx models (runs in the ShapePipe container, with
PYTHONPATH at the river-psfdetect worktree's src).

  python pilot_kernel.py real|twin PSFDIR OUTDIR TILE [TILE ...]

The workflow (workflow/scripts/detect_kernel.py) reads CCD WCSs from the tile's merged-header sqlite; the campaigns'
work dirs are gone, so here they are read from the exposure images' own headers (what split_exp stores). PSF models:
real = the g2c25 stamp campaign's PSFEx 0.7 models (5f99f071450b), twin = the twin stamp arm's (1z2z), both extracted
to PSFDIR. Writes OUTDIR/<tile>/{coadd_psf,gauss3_psf_e}.{conv,json} and grid.npz (the coadd PSF on the grid).
"""
import sys, os, sqlite3, json
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from shapepipe.modules.psfex_interp_package import detect_kernel as dk

mode, PSFDIR, OUT = sys.argv[1:4]
tiles = sys.argv[4:]
if mode == 'real':
    INDEX = '/scratch/cmurray/psf_improved/cache/campaign/5f99f071450b/products/index/run_index.sqlite'
    EXP = '/project/def-mjhudson/cdaley/unions/data/image-sims/fields/g2-253-246/exposures/{e}p.fits.fz'
    TILE = '/project/def-mjhudson/cdaley/unions/data/image-sims/fields/g2-253-246/tiles/CFIS.{t}.r.fits'
else:
    INDEX = '/scratch/cmurray/psf_improved/twin/g2c25/stamp/1z2z_skills_river1/sp_products/index/run_index.sqlite'
    EXP = '/scratch/cmurray/psf_improved/twin/g2c25/sims/1z2z_skills_river1/images/SP_exp/simu_image-{e}.fits'
    TILE = '/scratch/cmurray/psf_improved/twin/g2c25/sims/1z2z_skills_river1/images/SP_tiles/CFIS_simu_image-{td}.fits'

con = sqlite3.connect(INDEX)
cache = {}


def ccds_of(e):
    if e in cache: return cache[e]
    out = []
    with fits.open(EXP.format(e=e)) as h:
        for ccd in range(len(h) - 1):
            hd = h[ccd + 1].header
            p = f'{PSFDIR}/star_split_ratio_80-{e}-{ccd}.psf'
            if not os.path.exists(p): continue
            m = dk.read_psfex(p)
            if m is None: continue
            ny, nx = (hd['ZNAXIS2'], hd['ZNAXIS1']) if 'ZNAXIS1' in hd else (hd['NAXIS2'], hd['NAXIS1'])
            out.append(dict(exp=e, ccd=ccd, wcs=WCS(hd), model=m, shape=(ny, nx)))
    cache[e] = out
    return out


for t in tiles:
    exps = [r[0] for r in con.execute('select exp_id from tile_exposures where tile_id=?', (t,))]
    ccds = [c for e in exps for c in ccds_of(e)]
    hdr = fits.getheader(TILE.format(t=t, td=t.replace('.', '-')), 0)
    grid = dk.coadd_psf_grid(WCS(hdr), (hdr['NAXIS2'], hdr['NAXIS1']), ccds, n_grid=16, size=25)
    d = f'{OUT}/{t}'; os.makedirs(d, exist_ok=True)
    np.savez_compressed(f'{d}/grid.npz', **grid)
    for kind in dk.KINDS:
        ker, summ = dk.make_kernel(grid, kind, 15)
        summ.update(tile=t, exposures=exps, n_ccd_models=len(ccds))
        dk.write_conv(f'{d}/{kind}.conv', ker, f'{kind} pilot kernel, tile {t}')
        dk.write_summary(f'{d}/{kind}.json', summ)
    s = summ['spread']
    print(t, len(exps), 'exp', len(ccds), 'ccds; mean PSF g', round(s['g1_mean'], 4), round(s['g2_mean'], 4), 'std',
          round(s['g1_std'], 4), round(s['g2_std'], 4), 'sigma', round(summ['mean_psf']['sigma'], 3), flush=True)
