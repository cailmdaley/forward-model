"""Real (COSMOS) galaxies through DR10's pipeline: where the Tractor reads the shape of a real morphology.

The truth is a prep_cosmos.py image T (galaxy x 0.15" Gaussian at native scale), rescaled so its isophotal
half-light semi-major axis is res x PSFSIZE_R, rotated by a random angle, and sampled by cubic-spline
interpolation. Real isophotes have no single shape to perturb, so the ring-response kernel uses a shear
restricted to a shell: T + g W_k(a) D_g T, where D_g T is the generator of a shear (flux-conserving) and
W_k are the hat functions in ln(a / r_half) of tsims.truth.Shells, with a the elliptical radius of the
half-light region's ellipse. The W_k sum to one, so the shells add up to a full (linearised) shear.
K_k = de_rec/dg_k is divided by the ideal response of an ellipse of the half-light region's eps0
(1 - eps0^2 along the axis, 1 + eps0^2 at 45 deg), so sum_k K_k = 1 for an ideal shape measurement.
"""
import time
import numpy as np
from scipy.ndimage import map_coordinates, spline_filter

from . import truth as T_
from . import render as R
from .experiment import (NODES, SED_DISC, gal_frame, production_mask, mask_tims, refit, snr_r, isophotal_rhalf)

BANDS = ('g', 'r', 'i', 'z')
EPS_K = 0.02
EPS_N = 0.05


class RealTruth:
    """A one-band truth (prep_cosmos: T, Tx, Ty, drawn in every band with SED_DISC colours) or a four-band one
    (prep_candels: T_<b>, Tx_<b>, Ty_<b>, with the galaxy's own colours meta['col']). mono=True draws a four-band
    truth's r image in every band with the same colours: the control with the colours and no colour structure."""

    def __init__(self, npz, meta, mono=False):
        d = np.load(npz)
        self.meta = meta
        self.pix = meta.get('pix_arcsec', 0.03)  # native arcsec per pixel
        keys = ('T', 'Tx', 'Ty')
        if 'T_r' in d:
            r = {k: spline_filter(d[f'{k}_r'].astype(float), order=3) for k in keys}
            self.c = {b: (r if (mono or b == 'r') else {k: spline_filter(d[f'{k}_{b}'].astype(float), order=3) for k in keys})
                      for b in BANDS}
            self.col = meta['col']
        else:
            one = {k: spline_filter(d[k].astype(float), order=3) for k in keys}
            self.c = {b: one for b in BANDS}
            self.col = SED_DISC
        self.mono = mono
        self.cx, self.cy = meta['cx'], meta['cy']
        self.q0, self.pa0 = meta['q'], meta['pa']
        self.eps0 = (1 - self.q0) / (1 + self.q0)
        self.rh_nat = meta['r_half_px']

    def setup(self, r_half, theta):
        """Scale to half-light semi-major axis r_half (arcsec) and rotate by theta (rad, u toward v)."""
        self.r_half, self.theta = r_half, theta
        self.f = r_half / (self.rh_nat * self.pix)  # rescaling factor
        self.pa_sky = self.pa0 + theta
        self.shells = T_.Shells(NODES)

    def _xy(self, u, v):
        ct, st = np.cos(self.theta), np.sin(self.theta)
        s = self.pix * self.f  # arcsec per native pixel
        xp, yp = (ct * u + st * v) / s, (-st * u + ct * v) / s
        return xp, yp

    def _interp(self, key, xp, yp, band='r'):
        return map_coordinates(self.c[band][key], [yp + self.cy, xp + self.cx], order=3, mode='constant', cval=0.0,
                               prefilter=False)

    def sb(self, u, v, pert=None, band='r'):
        """Flux per arcsec^2 (arbitrary units). pert = (k or None, g complex): shell k (None: all) sheared by g,
        the shells defined by the r-band half-light ellipse in every band."""
        xp, yp = self._xy(u, v)
        s2 = (self.pix * self.f) ** 2
        out = self._interp('T', xp, yp, band) / s2
        if pert is not None:
            k, g = pert
            ct, st = np.cos(self.theta), np.sin(self.theta)
            s = self.pix * self.f
            tx, ty = self._interp('Tx', xp, yp, band) / s / s2, self._interp('Ty', xp, yp, band) / s / s2
            du, dv = ct * tx - st * ty, st * tx + ct * ty  # d/du, d/dv per arcsec
            D1 = -(u * du - v * dv)
            D2 = -(v * du + u * dv)
            d = g.real * D1 + g.imag * D2
            if k is not None:
                d = d * self.shells.weight(k, self.a_rel(xp, yp))
            out = out + d
        return out

    def a_rel(self, xp, yp):
        """Elliptical radius of the half-light ellipse, over r_half, from truth-frame native-pixel offsets."""
        c, s = np.cos(self.pa0), np.sin(self.pa0)
        xa, ya = c * xp + s * yp, -s * xp + c * yp
        return np.hypot(xa, ya / self.q0) / self.rh_nat


def blocks_real(cfg, rt, pert=None):
    """Per camera grid, per band: the truth's Fourier block at unit flux (bands sharing an image share it)."""
    out = []
    for cdt, N, s in cfg.grids:
        cd = np.array(cdt).reshape(2, 2)
        pixarea = abs(np.linalg.det(cd)) * 3600 ** 2
        per, done = {}, {}
        for b in cfg.bands:
            key = id(rt.c[b])
            if key not in done:
                blk = R.lowpass_block(lambda u, v: rt.sb(u, v, pert, b) * pixarea, N, s, cd)
                done[key] = blk / float(blk[0, 0].real)
            per[b] = done[key]
        out.append(per)
    return out


def images_real(cfg, blocks, flux_r, col):
    """col: band flux relative to r (col['r'] = 1)."""
    return [R.image_from_block(blocks[gi][e.band] * (flux_r * col[e.band]), PF, dx, dy)
            for e, PF, (dx, dy), gi in zip(cfg.exps, cfg.PF, cfg.offsets, cfg.grid_of)]


def truth_profile(rt, nlev=20):
    """Isophote shape against semi-major axis of the rescaled, rotated truth, in the galaxy frame."""
    L = 6 * rt.r_half
    x = np.linspace(-L, L, 601)
    u, v = np.meshgrid(x, x)
    sb = rt.sb(u, v)
    rh_check = isophotal_rhalf(sb, x[1] - x[0], u, v)
    lv = np.quantile(sb[sb > sb.max() * 1e-3], np.linspace(0.02, 0.99, nlev + 1))[::-1]
    A, E = [], []
    for hi, lo in zip(lv[:-1], lv[1:]):
        m = (sb <= hi) & (sb > lo)
        if m.sum() < 30:
            continue
        Q = np.cov(np.vstack([u[m], v[m]]), bias=True)
        w, V = np.linalg.eigh(Q)
        a, b = np.sqrt(2 * w[1]), np.sqrt(2 * w[0])
        phi = np.arctan2(V[1, 1], V[0, 1])
        A.append(a)
        E.append((a - b) / (a + b) * np.exp(2j * (phi - rt.pa_sky)))
    return np.array(A) / rt.r_half, np.array(E), rh_check


def run_real(cfg, rt, theta, n_noise=6):
    from .fit import make_tims, detect_and_fit, source_summary
    t0 = time.time()
    rt.setup(cfg.r_half, theta)
    out = dict(brick=cfg.brick, ident=rt.meta['ident'], res=cfg.res, snr_target=cfg.snr, fwhm_r=cfg.fwhm_r,
               r_half=cfg.r_half, theta=theta, eps0=rt.eps0, N=cfg.N, nodes=NODES.tolist(),
               meta={k: rt.meta[k] for k in ('zphot', 'sersic_n', 'sersic_q', 'q', 'rhalf_over_taper', 'mag', 'zbin', 'z_C', 'logM')
                     if k in rt.meta})
    blocks = blocks_real(cfg, rt)
    imgs = images_real(cfg, blocks, 1.0, rt.col)
    flux_r = cfg.snr / snr_r(cfg, imgs)
    imgs = [im * flux_r for im in imgs]
    s2 = {b: sum(np.sum((im / ex.sig1) ** 2) for im, ex in zip(imgs, cfg.exps) if ex.band == b) for b in cfg.bands}
    out['snr2_band'] = {b: float(v / sum(s2.values())) for b, v in s2.items()}
    out['mono'] = rt.mono
    A, E, rh = truth_profile(rt)
    out.update(iso_a=A.tolist(), iso_e1=E.real.tolist(), iso_e2=E.imag.tolist(), r_half_check=rh / cfg.r_half)
    # light fraction per shell
    L = 6 * rt.r_half
    x = np.linspace(-L, L, 401)
    u, v = np.meshgrid(x, x)
    sb = rt.sb(u, v)
    ar = rt.a_rel(*rt._xy(u, v))
    out['light_frac'] = [float((sb * rt.shells.weight(k, ar)).sum() / sb.sum()) for k in range(len(NODES))]

    tims = make_tims(cfg.exps, imgs, cfg.offsets)
    src, mask, info = detect_and_fit(tims, cfg.bands, cfg.N)
    s0 = source_summary(src)
    s0['e1g'], s0['e2g'] = gal_frame(s0['e1'], s0['e2'], rt.pa_sky) if np.isfinite(s0['e1']) else (np.nan, np.nan)
    out['noiseless'] = dict(info, **s0)
    if src is not None and s0['type'] in ('EXP', 'DEV', 'SER'):
        tm = make_tims(cfg.exps, imgs, cfg.offsets)
        mask_tims(tm, mask, cfg.N)
        pmask, centre_in = production_mask(tm, cfg.bands, cfg.N, mask)
        mask_tims(tm, pmask, cfg.N)
        out['mask_npix'] = dict(blob=int(mask.sum()), source=int(pmask.sum()), centre_in=centre_in)
        base = refit(tm, src, imgs)
        b = source_summary(base)
        bg = gal_frame(b['e1'], b['e2'], rt.pa_sky)
        out['kernel_base'] = dict(re=b['re'], e1g=bg[0], e2g=bg[1], sersic=b['sersic'])
        ideal = (1 - rt.eps0 ** 2, 1 + rt.eps0 ** 2)
        K = np.zeros((len(NODES), 2, 2))
        for k in range(len(NODES)):
            for d, unit in enumerate((1.0, 1j)):
                pm = []
                for sgn in (+1, -1):
                    g = sgn * EPS_K * unit * np.exp(2j * rt.pa_sky)
                    im = images_real(cfg, blocks_real(cfg, rt, (k, g)), flux_r, rt.col)
                    s1 = source_summary(refit(tm, base, im))
                    pm.append(gal_frame(s1['e1'], s1['e2'], rt.pa_sky))
                for c in range(2):
                    K[k, c, d] = (pm[0][c] - pm[1][c]) / (2 * EPS_K) / ideal[d]
        out['K'] = K.tolist()
    out['t_noiseless'] = time.time() - t0
    noisy = []
    for j in range(n_noise):
        unit = 1.0 if j % 2 == 0 else 1j
        noise = cfg.noise()
        row = dict(dir=int(j % 2))
        for tag, de in (('0', 0.0), ('p', EPS_N), ('m', -EPS_N)):
            pert = None if de == 0 else (None, de * unit * np.exp(2j * rt.pa_sky))
            im = [a + n for a, n in zip(images_real(cfg, blocks_real(cfg, rt, pert), flux_r, rt.col), noise)]
            try:
                s, _, inf = detect_and_fit(make_tims(cfg.exps, im, cfg.offsets), cfg.bands, cfg.N)
                ss = source_summary(s)
            except Exception as ex:
                ss, inf = dict(type='ERROR', re=np.nan, e1=np.nan, e2=np.nan, sersic=np.nan), dict(err=repr(ex))
            e1g, e2g = gal_frame(ss['e1'], ss['e2'], rt.pa_sky) if np.isfinite(ss.get('e1', np.nan)) else (np.nan, np.nan)
            row[tag] = dict(type=ss['type'], re=ss['re'], e1g=e1g, e2g=e2g, sersic=ss['sersic'],
                            flux_r=ss.get('flux', {}).get('r', np.nan))
        noisy.append(row)
    out['noisy'] = noisy
    out['t_total'] = time.time() - t0
    return out
