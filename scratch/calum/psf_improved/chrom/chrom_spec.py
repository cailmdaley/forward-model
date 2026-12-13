"""The chromatic PSF-size term by spectrum, per object, for the mouth (the PSF lead's quasar calibration, 12 Dec).

  python chrom_spec.py COLOURS_IN.npz COLOURS_OUT.npz        (Piff venv: galsim; light)

Model (psf_lead/mult/qso_zen2.py, gal_chrom_p.py): ln T = -p <ln lambda> + K tan^2 z Var(ln lambda) / T over the object's
r-band photons; eps = T_true/T_model - 1 = p (b - b_star) + K tan^2 z / T (v - v_star), b = -<ln lambda>, v = Var(ln lambda)
(bv() copied from gal_chrom_p.py), K = 1.22 arcsec^2, tan^2 z = 0.5 and T = 0.19 arcsec^2 (medians, as gal_chrom_p.py: the
galaxy's own exposures are not joined), the model made by the star mix at g-i = 1.544 (Pickles dwarfs, cubic in g-i).
Spectra: CWW E, Sbc, Scd, Im redshifted 0-1.6 in 0.05 (psf_ideal_sims/spectra.py TABLE), with g-r and r-i built as g_i()
is (AB through the LSST g, r, i curves: an approximation to UNIONS's HSC g, CFHT r, Pan-STARRS i).
Match: colour only (no photo-z joined). Each object takes the posterior mean over the grid with weights
prior(z) x exp(-|dc|^2 / 2 sigma^2) in (g-r, r-i), sigma = 0.1 mag per colour (photometric scatter plus template gaps);
the matched z is the same weighted mean. Written for p = 0.56, 0.65, 0.73 (the quasar calibration's range).
Stars in the file get eps too (meaningless for them); the mouth uses galaxies only."""
import sys; sys.path.insert(0, '/project/6001537/cmurray/psf_ideal_sims')
import os, numpy as np, galsim, spectra as SP
K, T0, T2, PS, SIG = 1.22, 0.19, 0.5, (0.56, 0.65, 0.73), 0.1


def bv(w, f):          # copied from psf_lead/mult/gal_chrom_p.py:9
    t = np.interp(w, SP.RW, SP.RT, left=0, right=0); wt = f * t * w; m = wt > 0; wt = wt[m] / wt[m].sum(); L = np.log(w[m] / 640.0); b = (wt * L).sum(); return -b, (wt * (L - b) ** 2).sum()


_SH = galsim.meta_data.share_dir
BAND = {b: np.loadtxt(os.path.join(_SH, 'bandpasses', f'LSST_{b}.dat')).T for b in 'gri'}
_W = SP._W
def mag(w, f, b):
    ab = np.trapz(np.interp(_W, BAND[b][0], BAND[b][1], left=0, right=0) / _W, _W)
    ph = np.trapz(np.interp(_W, w, f) * np.interp(_W, BAND[b][0], BAND[b][1], left=0, right=0) * _W, _W)
    return -2.5 * np.log10(ph / ab)

N = SP.NSTAR; gal = SP.TABLE[N:]
GR = np.array([mag(w, f, 'g') - mag(w, f, 'r') for w, f in gal]); RI = np.array([mag(w, f, 'r') - mag(w, f, 'i') for w, f in gal])
assert np.allclose(GR + RI, SP.GI[N:], atol=1e-6)
B = np.array([bv(w, f) for w, f in SP.TABLE]); sg = SP.GI[:N]; ok = (sg > 0.2) & (sg < 3.2)
PB, PV = np.polyfit(sg[ok], B[:N, 0][ok], 3), np.polyfit(sg[ok], B[:N, 1][ok], 3)
b0, v0 = np.polyval(PB, 1.544), np.polyval(PV, 1.544)
gb, gv = B[N:, 0], B[N:, 1]; prior = SP.GAL_PRIOR
EPS = {p: p * (gb - b0) + K * T2 / T0 * (gv - v0) for p in PS}

C = dict(np.load(sys.argv[1])); gr, ri = C['gr'].astype(float), C['ri'].astype(float)
n = len(gr); out = {f'eps_p{int(round(100 * p)):03d}': np.full(n, np.nan, np.float32) for p in PS}
zm = np.full(n, np.nan, np.float32); tm = np.full(n, -1, np.int8); good = np.isfinite(gr) & np.isfinite(ri)
idx = np.flatnonzero(good); TY = np.array(['E', 'Sbc', 'Scd', 'Im'])
for s in range(0, len(idx), 200000):
    ii = idx[s:s + 200000]
    d2 = (gr[ii, None] - GR[None]) ** 2 + (ri[ii, None] - RI[None]) ** 2
    w = prior[None] * np.exp(-0.5 * (d2 - d2.min(1, keepdims=True)) / SIG ** 2); w /= w.sum(1, keepdims=True)
    for p in PS: out[f'eps_p{int(round(100 * p)):03d}'][ii] = w @ EPS[p]
    zm[ii] = w @ SP.GAL_Z; tm[ii] = np.searchsorted(TY, SP.GAL_TYPE[w.argmax(1)], sorter=np.argsort(TY))
C.update(out); C['z_match'] = zm
# the star mix's (b, v) as cubics in g-i, so the mouth can move eps to a branch's own mix: eps(mix) = eps(1.544) -
# p (b0(mix) - b0(1.544)) - K tan^2 z / T (v0(mix) - v0(1.544))
C['mix_pb'], C['mix_pv'], C['mix_gi_ref'], C['mix_K_T2_T0'] = PB, PV, 1.544, K * T2 / T0; C['type_match_argmax'] = tm
np.savez(sys.argv[2], **C)
print('objects', n, 'with g-r and r-i', good.sum(), '; star mix b0 %.4f v0 %.5f' % (b0, v0))
for p in PS:
    e = out[f'eps_p{int(round(100 * p)):03d}'][good]; print('p %.2f: eps mean %+.4f%% median %+.4f%%' % (p, 100 * np.nanmean(e), 100 * np.nanmedian(e)))
print('matched z: median %.2f' % np.nanmedian(zm[good]))
