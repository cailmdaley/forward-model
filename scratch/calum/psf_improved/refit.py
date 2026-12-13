"""PSFEx refits of one exposure, per CCD, for the base models of the improved PSF (run in the ShapePipe container).
Arms (training set, sampling); held-out stars H are excluded from every training set by des_chain.py select:
  r07   run 1's own training stars, 0.7 px        (the stamp step alone, with r1 at position)
  p10A  sample A (Gaia-seeded, DES-style), 1.0 px (the star-sample step alone)
  p07A  sample A, 0.7 px                          (stamp + sample)
  p07Ap sample A with peak < 20,000 ADU, 0.7 px   (stamp + sample + the clip cut; stamps clip at 32,600 ADU unflagged)
Copied from psf_lead/deschain/psfex07.py with the two new arms.
  python refit.py PKG SEL.npz PSFDIR [NCPU]"""
import sys, os, glob
import numpy as np
from astropy.io import fits
sys.path.insert(0, '/project/6001537/cmurray/unions_shear_systematics/starsel')
import fit_sel as FS
from psfmodel import fix_ldac_imhead
d, selp, out = sys.argv[1], sys.argv[2], sys.argv[3]
ncpu = int(sys.argv[4]) if len(sys.argv) > 4 else 1
E = os.path.basename(d.rstrip('/'))
S = dict(np.load(selp))
MAXPEAK = 2e4
SETS = {'r07': S['r1t'], 'p10A': S['A'], 'p07A': S['A'], 'p07Ap': S['A'] & (S['peak'] < MAXPEAK)}
OVER = {'r07': FS.S07, 'p10A': {}, 'p07A': FS.S07, 'p07Ap': FS.S07}
tasks = [(a, int(c)) for a in SETS for c in np.unique(S['ccd'])]
def one(t):
    a, c = t
    k = np.flatnonzero(SETS[a] & (S['ccd'] == c))
    if len(k) < 5: return a, c, 0
    wd = f'{out}/{a}/{c}'; os.makedirs(wd, exist_ok=True)
    h = fits.open(glob.glob(f'{d}/cand/cand-{E}-{c}.fits')[0])
    cat = f'{wd}/in.fits'
    fits.HDUList([fits.PrimaryHDU(), h[1], fits.BinTableHDU(h[2].data[S['row'][k].astype(int)], header=h[2].header)]).writeto(cat, overwrite=True)
    fix_ldac_imhead(cat)
    FS.psfex(cat, wd, OVER[a])
    os.remove(cat)
    for f in glob.glob(f'{wd}/*'):
        if not f.endswith('.psf'): os.remove(f)
    return a, c, len(k)
import multiprocessing as mp
with mp.get_context('fork').Pool(ncpu) as pool:
    for _ in pool.imap_unordered(one, tasks): pass
print(E, 'refit done:', {a: len(glob.glob(f'{out}/{a}/*/*.psf')) for a in SETS}, flush=True)
