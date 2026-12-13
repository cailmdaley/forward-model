"""Star (e1, e2, t) against magnitude, beyond the PSF: the mean PSFEx residual of held-out stars in 0.25-mag bins, each
exposure's mean removed. Measured stars are ~0.5% larger at r=18 than at 21 and ~0.7% smaller at 21.5-22 (brighter-fatter
at the bright end; selection or noise bias at the faint end). An S/N-weighted model leans on bright stars and so inherits
their size. Built from one half of the exposures (by name parity) for use on the other, so no exposure's correction
uses its own stars.
  python make_magcurve.py -> out/magcurve.npz: mag (bin centres), c_for_even, c_for_odd (nbin x 3)
"""
import glob, numpy as np
exec(open('export_preds.py').read().split('G = {}')[0])   # load()
EDGES = np.arange(18, 22.01, 0.25); MC = 0.5*(EDGES[1:] + EDGES[:-1])
D, MG, PAR = [], [], []
for f in sorted(glob.glob('out/gp_[0-9]*.npy')):
    for r in np.load(f, allow_pickle=True):
        p = '/scratch/cmurray/starsel/fit5/fit-%s.npz' % r['name']
        _, row, _, _ = load(p); mag = np.load(p)['c_MAG_AUTO'][row]
        keep = abs(r['F'][:, 2]) < 0.3; d = (r['F'] - r['PX'])[keep]
        D.append(d - d.mean(0)); MG.append(mag[keep]); PAR.append(np.full(keep.sum(), int(r['name']) % 2))
D, MG, PAR = map(np.concatenate, (D, MG, PAR))
def curve(s):
    b = np.clip(np.digitize(MG[s], EDGES) - 1, 0, len(MC) - 1)
    return np.stack([np.bincount(b, D[s, j], len(MC))/np.maximum(np.bincount(b, minlength=len(MC)), 1) for j in range(3)], 1)
c_odd_src, c_even_src = curve(PAR == 1), curve(PAR == 0)
np.savez('out/magcurve.npz', mag=MC, c_for_even=c_odd_src, c_for_odd=c_even_src)
for m, a, b in zip(MC, c_odd_src, c_even_src): print('%6.3f  t %6.2f %6.2f  e1 %5.2f %5.2f  e2 %5.2f %5.2f  (x1e-3; from odd, from even)' % (m, 1e3*a[2], 1e3*b[2], 1e3*a[0], 1e3*b[0], 1e3*a[1], 1e3*b[1]))
