"""Read gal_mcal.py output: m and c by PSF model and galaxy size, the PSFEx-minus-truth difference against the
prediction m = dT_P/T_gal, c = -(T_P/T_gal) dg_P from the PSFs' HSM moments, and the difference by galaxy redshift.

  python gal_mcal_read.py OUT.npz          (TRUE_FROM=other.npz fills the 'true' model from a run with the same points)
"""
import sys, os, numpy as np
sys.path.insert(0, '.')
Z = np.load(sys.argv[1]); G = float(Z['G']); HLR = Z['hlr']
exps = sorted({k.split('_')[0] for k in Z.files if k.endswith('_res')})
try:
    import spectra as SP
    GZ = lambda sp: SP.GAL_Z[sp - SP.NSTAR]
except Exception:
    GZ = None


def mc(r):
    """r: [..., orient, sign, 6] -> per point m1, c1, c2, R11, T, Tpsf (averaged over the ring)."""
    gp, gm = r[..., 0, :], r[..., 1, :]
    R = 0.5 * (gp[..., 2] + gm[..., 2]).mean(-1)
    m = ((gp[..., 0] - gm[..., 0]) / 2).mean(-1) / R / G - 1
    c1 = ((gp[..., 0] + gm[..., 0]) / 2).mean(-1) / R
    c2 = ((gp[..., 1] + gm[..., 1]) / 2).mean(-1) / (0.5 * (gp[..., 3] + gm[..., 3]).mean(-1))
    return m, c1, c2, R, r[..., 4].mean((-1, -2)), r[..., 5].mean((-1, -2))


acc = []; nbad = []
for e in exps:
    r = Z[e + '_res'].copy()                           # [point, model, size, orient, sign, 6]
    if os.environ.get('TRUE_FROM'):
        Z2 = np.load(os.environ['TRUE_FROM'])
        assert (Z2[e + '_idx'] == Z[e + '_idx']).all()
        r[:, 0] = Z2[e + '_res'][:, 0]
    zd = Z[e + '_zdir']; a = 2 * np.arctan2(zd[1], zd[0])
    m, c1, c2, R, T, Tp = mc(r)                        # each [point, model, size]
    bad = (np.abs(m) > 0.2) | (R < 0.5) | (R > 1.5)    # a failed fitgauss fit (2 in 13680 point-sizes): drop it
    nbad.append(bad.sum((0, 2))); m[bad] = np.nan; cz_mask = bad
    cz = c1 * np.cos(a) + c2 * np.sin(a); cz[cz_mask] = np.nan
    ht, hp = Z[e + '_hsm_true'][:, :3].astype(float), Z[e + '_hsm_psfex']
    dTp = hp[:, 2] - ht[:, 2]; dgz = (hp[:, 0] - ht[:, 0]) * np.cos(a) + (hp[:, 1] - ht[:, 1]) * np.sin(a)
    z = GZ(Z[e + '_sp']) if GZ else np.full(len(m), np.nan)
    acc.append((m, cz, T, Tp, dTp, dgz, z))
cat = lambda j: np.concatenate([x[j] for x in acc])
m, cz, T, Tp, dTp, dgz, z = (cat(j) for j in range(7))
n = len(m)
print('%d points over %d exposures; failed fits dropped (true, psfex): %s' % (n, len(exps), np.sum(nbad, 0)))
for mi, mk in enumerate(('true', 'psfex')):
    if not np.isfinite(m[:, mi]).any():
        continue
    for k, h in enumerate(HLR):
        x = m[:, mi, k]; y = cz[:, mi, k]; ok = np.isfinite(x)
        print('%-5s hlr %.2f  T_gal/T_P %.2f  m %+.2e ± %.1e  c_zenith %+.2e ± %.1e' % (
            mk, h, np.nanmedian(T[:, mi, k] / Tp[:, mi, k]), x[ok].mean(), x[ok].std() / ok.sum() ** .5,
            y[ok].mean(), y[ok].std() / ok.sum() ** .5))
if np.isfinite(m[:, 1]).any():
    print('psfex - true, per point, against the prediction from HSM moments (T_P, T_gal from the catalogue):')
    for k, h in enumerate(HLR):
        dm = m[:, 1, k] - m[:, 0, k]; dc = cz[:, 1, k] - cz[:, 0, k]
        pm = dTp / T[:, 0, k]; pc = -(Tp[:, 0, k] / T[:, 0, k]) * dgz
        ok = np.isfinite(dm) & np.isfinite(pm) & np.isfinite(dc) & np.isfinite(pc)
        sl_m = np.polyfit(pm[ok], dm[ok], 1)[0]; sl_c = np.polyfit(pc[ok], dc[ok], 1)[0]
        print('  hlr %.2f  <dm> %+.2e (pred %+.2e, slope %.2f, corr %.2f)   <dc_z> %+.2e (pred %+.2e, slope %.2f, corr %.2f)' % (
            h, dm[ok].mean(), pm[ok].mean(), sl_m, np.corrcoef(pm[ok], dm[ok])[0, 1],
            dc[ok].mean(), pc[ok].mean(), sl_c, np.corrcoef(pc[ok], dc[ok])[0, 1]))
    if np.isfinite(z).any():
        print('psfex - true by galaxy redshift, hlr %.2f: dm [1e-3], dc_zenith [1e-4]' % HLR[0])
        for lo, hi in ((0, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.2), (1.2, 1.7)):
            s = (z >= lo - 1e-6) & (z < hi - 1e-6)
            dm = (m[s, 1, 0] - m[s, 0, 0]); dc = (cz[s, 1, 0] - cz[s, 0, 0])
            print('  z %.1f-%.1f  n %4d  dm %+6.2f ± %.2f   dc %+6.2f ± %.2f' % (lo, hi, s.sum(), 1e3 * np.nanmean(dm),
                  1e3 * np.nanstd(dm) / max(s.sum(), 1) ** .5, 1e4 * np.nanmean(dc), 1e4 * np.nanstd(dc) / max(s.sum(), 1) ** .5))
