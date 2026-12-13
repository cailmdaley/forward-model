"""CCD list of a g2c25 tile from the exposure image headers and extracted PSFEx models (from pilot_kernel.py)."""
import os, sqlite3
from astropy.io import fits
from astropy.wcs import WCS
from shapepipe.modules.psfex_interp_package import detect_kernel as dk
CFG = dict(real=('/scratch/cmurray/psf_improved/cache/campaign/5f99f071450b/products/index/run_index.sqlite',
                 '/project/def-mjhudson/cdaley/unions/data/image-sims/fields/g2-253-246/exposures/{e}p.fits.fz'),
           twin=('/scratch/cmurray/psf_improved/twin/g2c25/stamp/1z2z_skills_river1/sp_products/index/run_index.sqlite',
                 '/scratch/cmurray/psf_improved/twin/g2c25/sims/1z2z_skills_river1/images/SP_exp/simu_image-{e}.fits'))


def ccds_for_tile(mode, t, psfdir):
    index, EXP = CFG[mode]
    exps = [r[0] for r in sqlite3.connect(index).execute('select exp_id from tile_exposures where tile_id=?', (t,))]
    out = []
    for e in exps:
        with fits.open(EXP.format(e=e)) as h:
            for ccd in range(len(h) - 1):
                hd = h[ccd + 1].header
                p = f'{psfdir}/star_split_ratio_80-{e}-{ccd}.psf'
                if not os.path.exists(p): continue
                m = dk.read_psfex(p)
                if m is None: continue
                ny, nx = (hd['ZNAXIS2'], hd['ZNAXIS1']) if 'ZNAXIS1' in hd else (hd['NAXIS2'], hd['NAXIS1'])
                out.append(dict(exp=e, ccd=ccd, wcs=WCS(hd), model=m, shape=(ny, nx)))
    return out
