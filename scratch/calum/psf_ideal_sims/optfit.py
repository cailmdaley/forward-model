"""Calibrate the simulation's optics against the real stars of the 140 fit5 exposures.

  python optfit.py [SIMTEST.npz] -> out/optfit.npz, prints the fitted inputs.OPT and per-night states

Geometric optics: the optics add to the PSF's second-moment tensor M_ab = Cov_pupil(dW/dx_a, dW/dx_b), quadratic in
the Noll Zernike coefficients z(theta) of inputs.zernikes (circular Zernikes on R = D/2, sampled on the annular,
obscured pupil, as GalSim's OpticalScreen). HSM moments respond to an added M with factors k_T (size) and k_e (shape),
measured from the simulation's instrument-only stamps (SIMTEST) when given, else taken as 1.
Model per star, in (T, g1 T, g2 T): T = T_x + k_T tr M,  g T = c_x + k_e (M_11 - M_22, 2 M_12) / 2, with a free size
T_x and shape offset c_x per exposure (the atmosphere's mean), global field terms and per-night (piston, tilt x, tilt y).
Fitted on the training stars binned per exposure into CCD x 2 x 4 cells.
"""
import sys, os, glob, numpy as np, galsim
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inputs as I

NM2AS = 1e-9 * 206264.806
rng = np.random.default_rng(1)
pu = rng.uniform(-1, 1, (40000, 2)) * I.DIAM / 2
r = np.hypot(*pu.T); pu = pu[(r < I.DIAM / 2) & (r > I.OBSC * I.DIAM / 2)]
GX, GY = [], []
for k in range(12):
    c = np.zeros(12); c[k] = 1.0
    Z = galsim.zernike.Zernike(c, R_outer=I.DIAM / 2)
    GX.append(Z.gradX(*pu.T)); GY.append(Z.gradY(*pu.T))
GX, GY = np.array(GX) * I.LAM0 * NM2AS, np.array(GY) * I.LAM0 * NM2AS     # arcsec per wave
GX -= GX.mean(1, keepdims=True); GY -= GY.mean(1, keepdims=True)
n = GX.shape[1]
C11, C22, C12 = GX @ GX.T / n, GY @ GY.T / n, GX @ GY.T / n


def mom(z):
    """z: (N, 12) -> (T, g1 T, g2 T) of the optics, unweighted, arcsec^2."""
    a = np.einsum('nk,kl,nl->n', z, C11, z); b = np.einsum('nk,kl,nl->n', z, C22, z)
    c = np.einsum('nk,kl,nl->n', z, C12, z)
    return np.stack([a + b, (a - b) / 2, c], 1)


NAMES = ('defocus_curv', 'astig_c5', 'astig_c6', 'astig_field', 'coma_field', 'astig_field_rot')


def zern(u, v, glob_, night, ccdz=0.0):
    x, y = u / I.FIELD_R, v / I.FIELD_R
    cu, a5, a6, af, cf, ar = glob_
    p, tx, ty = night.T
    z = np.zeros((len(u), 12))
    z[:, 4] = p + tx * x + ty * y + cu * (x * x + y * y) + ccdz
    z[:, 5] = a5 + af * 2 * x * y + ar * (x * x - y * y)
    z[:, 6] = a6 + af * (x * x - y * y) - ar * 2 * x * y
    z[:, 7] = cf * y; z[:, 8] = cf * x
    return z


def response(simtest):
    """k_T, k_e from instrument-only galaxy stamps of a test simulation (atmosphere fixed at the field centre)."""
    z = np.load(simtest)
    nt = np.array(z['night'])
    g = z['g_instr'].astype(float); ok = np.isfinite(g).all(1)
    if 'optics' not in z.files or not len(z['optics']):
        sys.exit('the test simulation does not record its optics; rerun it (k must be measured against its own optics)')
    gl, cz = z['optics'][:6], z['optics'][6:]
    zz = zern(z['g_u'][ok], z['g_v'][ok], gl, np.tile(nt, (ok.sum(), 1)), cz[z['g_ccd'][ok].astype(int)])
    M = mom(zz)
    kT = np.polyfit(M[:, 0], g[ok, 2], 1)[0]
    ke = [np.polyfit(M[:, j], g[ok, j - 1 + 0] * g[ok, 2], 1)[0] for j in (1, 2)]
    print('HSM response to optics: k_T %.3f  k_e %.3f %.3f (from %d stamps)' % (kT, *ke, ok.sum()))
    return kT, float(np.mean(ke))


def load():
    rows = []
    for ie, f in enumerate(I.FIT5):
        E = I.exposure(f, ngal=10)
        S = E['star']; m = S['train'] & np.isfinite(S['real']).all(1)
        u, v, rl = S['u'][m], S['v'][m], S['real'][m]
        # 2 x 4 sub-cells inside each CCD from the stars' own extent
        for c in np.unique(S['ccd'][m]):
            q = S['ccd'][m] == c
            if q.sum() < 6: continue
            uq, vq = u[q], v[q]
            iu = np.clip(((uq - uq.min()) / (np.ptp(uq) + 1e-9) * 2).astype(int), 0, 1)
            iv = np.clip(((vq - vq.min()) / (np.ptp(vq) + 1e-9) * 4).astype(int), 0, 3)
            for k in range(8):
                w = (iu * 4 + iv) == k
                if w.sum() < 3: continue
                T = rl[q][w, 2]; g1T = rl[q][w, 0] * T; g2T = rl[q][w, 1] * T
                rows.append([ie, E['night'], uq[w].mean(), vq[w].mean(), np.median(T), np.median(g1T),
                             np.median(g2T), w.sum(), c])
        if ie % 20 == 0: print('loaded', ie, flush=True)
    return np.array(rows)


def main():
    kT, ke = response(sys.argv[1]) if len(sys.argv) > 1 else (1.0, 1.0)
    cache = 'out/optcells.npy'
    D = np.load(cache) if os.path.exists(cache) else load()
    np.save(cache, D)
    ie = D[:, 0].astype(int); nights, inight = np.unique(D[:, 1], return_inverse=True)
    D = D[np.isfinite(D[:, 4:7]).all(1)]; ie = D[:, 0].astype(int); nights, inight = np.unique(D[:, 1], return_inverse=True)
    ccd = D[:, 8].astype(int); nc = ccd.max() + 1
    ne, nn = ie.max() + 1, len(nights)
    u, v, Y, w = D[:, 2], D[:, 3], D[:, 4:7], np.sqrt(D[:, 7])
    dev = Y - np.array([np.median(Y[ie == k], 0) for k in range(ie.max() + 1)])[ie]
    sig = 1.4826 * np.median(np.abs(dev), 0) * np.sqrt(np.median(D[:, 7]))   # robust per-star scale
    print('per-star robust scale (T, g1T, g2T):', sig)
    ng = len(NAMES)

    def unpack(p):
        return (p[:ng], p[ng:ng + 3 * nn].reshape(nn, 3), p[ng + 3 * nn:ng + 3 * nn + 3 * ne].reshape(ne, 3),
                p[ng + 3 * nn + 3 * ne:ng + 3 * nn + 3 * ne + nc], p[ng + 3 * nn + 3 * ne + nc:])

    def resid(p):
        g, nt, ex, cz, ct = unpack(p)
        M = mom(zern(u, v, g, nt[inight], cz[ccd] - cz.mean()))
        pred = np.stack([ex[ie, 0] + kT * M[:, 0] + ct[ccd] - ct.mean(), ex[ie, 1] + ke * M[:, 1], ex[ie, 2] + ke * M[:, 2]], 1)
        return ((Y - pred) / sig * w[:, None]).ravel()

    nr, npar = 3 * len(D), ng + 3 * nn + 3 * ne + 2 * nc
    J = lil_matrix((nr, npar), dtype=int)
    for i in range(len(D)):
        J[3 * i:3 * i + 3, :ng] = 1; J[3 * i:3 * i + 3, ng + 3 * inight[i]:ng + 3 * inight[i] + 3] = 1
        J[3 * i:3 * i + 3, ng + 3 * nn + 3 * ie[i]:ng + 3 * nn + 3 * ie[i] + 3] = 1
        J[3 * i:3 * i + 3, ng + 3 * nn + 3 * ne:] = 1
    p0 = np.r_[[0.0364, -0.1168, 0.268, -0.0253, 0.0628, 0.1134],                # first fit (no per-CCD terms)
               np.random.default_rng(0).normal(0, 0.05, 3 * nn), np.tile([0.12, 0, 0], ne), np.zeros(nc), np.zeros(nc)]
    sol = least_squares(resid, p0, jac_sparsity=J, x_scale='jac', max_nfev=300, verbose=1, loss='soft_l1', f_scale=3.0)
    g, nt, ex, cz, ct = unpack(sol.x); cz = cz - cz.mean(); ct = ct - ct.mean()
    r = resid(sol.x).reshape(-1, 3) / w[:, None] * sig
    tot = Y - ex[ie]
    print('cells %d, exposures %d, nights %d' % (len(D), ne, nn))
    print('global:', dict(zip(NAMES, np.round(g, 4))))
    print('per-CCD defocus rms %.3f waves; per-CCD isotropic T rms %.4f arcsec^2' % (cz.std(), ct.std()))
    print('night piston rms %.3f, tilt rms %.3f %.3f waves' % (nt[:, 0].std(), nt[:, 1].std(), nt[:, 2].std()))
    for j, nm in enumerate(('T', 'g1T', 'g2T')):
        print('%s: variance about exposure means %.3e, residual %.3e, explained %.0f%%' %
              (nm, tot[:, j].var(), r[:, j].var(), 100 * (1 - r[:, j].var() / tot[:, j].var())))
    np.savez('out/optfit.npz', glob=g, names=NAMES, nights=nights, night_state=nt, exp=ex, kT=kT, ke=ke,
             cells=D, resid=r, ccd_defocus=cz, ccd_T=ct)


if __name__ == '__main__':
    main()
