"""Package what the star-selection test needs from one exposure's run-1 exposure chain (the caller tars it):

  cat.fits        every SExtractor detection on every CCD, all scalar columns (no VIGNET), plus CCD and the
                  run-1 membership flags R1_TRAIN / R1_RESERVE
  cand/cand-E-c.fits   LDAC with VIGNET for the candidate superset: FLAGS == 0, IMAFLAGS_ISO == 0 and
                       15 < MAG_AUTO < 21.5 with FWHM_IMAGE in [0.4, 2.5] x run 1's locus mode, or
                       21.5 <= MAG_AUTO < 23.2 with FWHM_IMAGE in [0.6, 1.6] x the mode
  psf/  run 1's .psf models;  stat/  setools star_stat (mode, locus width, box)

  python package2.py <run dir (holding output/run_sp_exp_SxSePsf)> <exp> <out dir>
"""
import sys, os, re, glob, shutil
import numpy as np
from astropy.io import fits
from astropy.table import Table, vstack

run, E, out = sys.argv[1], sys.argv[2], sys.argv[3]
S = f'{run}/output/run_sp_exp_SxSePsf'
for d in ['cand', 'psf', 'stat']:
    os.makedirs(f'{out}/{d}', exist_ok=True)
for f in glob.glob(f'{S}/psfex_runner/output/*.psf'):
    shutil.copy(f, f'{out}/psf/')
for f in glob.glob(f'{S}/setools_runner/output/stat/*'):
    shutil.copy(f, f'{out}/stat/')

tabs, ncand = [], 0
for c in range(40):
    stat = f'{S}/setools_runner/output/stat/star_stat-{E}-{c}.txt'
    cat = f'{S}/mask_query_runner/output/sexcat_ext-{E}-{c}.fits'
    if not os.path.exists(cat):
        continue
    h = fits.open(cat)
    d = h[2].data
    mode = np.nan
    if os.path.exists(stat):
        m = re.search(r'Mode fwhm used \(pix\) = (\S+)', open(stat).read())
        mode = float(m.group(1)) if m else np.nan
    if not np.isfinite(mode):       # setools made no selection on this CCD: fall back to the bright compact peak
        b = (d['FLAGS'] == 0) & (d['MAG_AUTO'] < 21) & (d['FWHM_IMAGE'] > 1.5) & (d['FWHM_IMAGE'] < 8)
        mode = float(np.median(d['FWHM_IMAGE'][b])) if b.sum() > 5 else 3.5
    num = lambda p: (fits.getdata(p, 2)['NUMBER'] if os.path.exists(p) else np.array([], int))
    tr = num(f'{S}/setools_runner/output/rand_split/star_split_ratio_80-{E}-{c}.fits')
    rs = num(f'{S}/setools_runner/output/rand_split/star_split_ratio_20-{E}-{c}.fits')
    t = Table({n: d[n] for n in d.names if n != 'VIGNET'})
    t['CCD'] = np.int16(c)
    t['R1_TRAIN'] = np.isin(d['NUMBER'], tr)
    t['R1_RESERVE'] = np.isin(d['NUMBER'], rs)
    t['R1_MODE'] = np.float32(mode)
    tabs.append(t)
    r = d['FWHM_IMAGE'] / mode
    ok = (d['FLAGS'] == 0) & (d['IMAFLAGS_ISO'] == 0)
    m = ok & (((d['MAG_AUTO'] > 15) & (d['MAG_AUTO'] < 21.5) & (r > 0.4) & (r < 2.5))
              | ((d['MAG_AUTO'] >= 21.5) & (d['MAG_AUTO'] < 23.2) & (r > 0.6) & (r < 1.6)))
    m |= t['R1_TRAIN'] | t['R1_RESERVE']
    fits.HDUList([h[0], h[1], fits.BinTableHDU(d[m], header=h[2].header)]).writeto(f'{out}/cand/cand-{E}-{c}.fits', overwrite=True)
    ncand += int(m.sum())
vstack(tabs, metadata_conflicts='silent').write(f'{out}/cat.fits', overwrite=True)
print(E, 'packaged;', sum(len(t) for t in tabs), 'detections,', ncand, 'candidates with stamps')
