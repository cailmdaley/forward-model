"""One configuration = (brick, structure, angular size, S/N). Produces:

- noiseless: legacypipe's full detection + one_blob on noise-free exposures with the real inverse
  variance (so the ellipticity prior and the blob extent act as they do at that S/N); then a
  ring-response kernel K_k = d e_rec / d eps_k, from converged refits of the chosen model to images
  whose isophote shape is perturbed by +-eps in shell k (hat functions in ln a / r_half, which sum
  to one), in both spin-2 directions of the galaxy frame. sum_k K_k is the total shape response.
- noisy: n realisations; each fits (one_blob, model selection included) the noisy image and the
  same noise on the galaxy with its whole shape perturbed by +-eps along one galaxy-frame
  direction (alternating), giving per-realisation type, size, shape and response.
"""
import json
import time
import numpy as np

from . import truth as T
from . import render as R

BANDS = ('g', 'r', 'i', 'z')
# colours (AB mag differences relative to r) of a blue disc and a redder bulge
SED_DISC = dict(g=10 ** (-0.4 * 0.55), r=1.0, i=10 ** (0.4 * 0.25), z=10 ** (0.4 * 0.45))
SED_BULGE = dict(g=10 ** (-0.4 * 0.85), r=1.0, i=10 ** (0.4 * 0.40), z=10 ** (0.4 * 0.80))
SED_RED = SED_BULGE
NODES = np.array([0.15, 0.25, 0.4, 0.6, 0.85, 1.2, 1.7, 2.4, 3.4, 4.8])  # shell centres, a / r_half
EPS_K = 0.02   # kernel perturbation (complex ellipticity units)
EPS_N = 0.05   # noisy paired perturbation


def _sed(gr, rz):
    """Band fluxes relative to r from observed g-r and r-z; r-i interpolated in ln(lambda) as 0.55 (r-z)."""
    return dict(g=10 ** (-0.4 * gr), r=1.0, i=10 ** (0.4 * 0.55 * rz), z=10 ** (0.4 * rz))


# Median observed colours of the LSx shape sample per z bin (lsx_subsample.parquet, has_shape):
# blue discs (colour_tilt blue, structure disc) and red galaxies (colour_tilt red, as bulges), with
# the blue discs' median log M*; 29 Nov.
ZBIN = {0: dict(z=0.132, disc=(0.540, 0.377), bulge=(0.996, 0.674), logM=9.50),
        1: dict(z=0.263, disc=(0.844, 0.562), bulge=(1.371, 0.777), logM=10.15),
        2: dict(z=0.417, disc=(1.119, 0.692), bulge=(1.723, 0.935), logM=10.53)}
LAM = dict(g=4800., r=6420., i=7810., z=9180.)  # approximate DECam effective wavelengths (A)
DLOGN = 0.27  # d log n / d log lambda of GAMA discs: n_g 0.92 -> n_K 1.40 (Kelvin et al. 2012, Sec. 5.3.1)


def beta_vdw(z, logM):
    """d log R_e / d log lambda of late types (van der Wel et al. 2014, Eq. 1); positive values set to 0 as there.
    Without a mass (log M* NaN) no correction is made: beta = 0."""
    if not np.isfinite(logM):
        return 0.0
    return min(0.0, -0.35 + 0.12 * z - 0.25 * (logM - 10.0))


def colour_gradient_disc(R_unit, eps_fn, zb):
    """A disc whose r_e and Sersic n change with wavelength as power laws: one component per band,
    each carrying only its own band's light, r_e,b = R_unit (lam_b / lam_r)^beta, n_b = (lam_b / lam_r)^DLOGN,
    all sharing the geometric shape eps(a) (the stellar populations differ, the orientation does not).
    Band ratios of a power law are the same in every rest frame, so z enters through beta(z, M*) and the
    observed colours alone."""
    zz = ZBIN[zb]
    beta = beta_vdw(zz['z'], zz['logM'])
    sed = _sed(*zz['disc'])
    return [(T.Component((LAM[b] / LAM['r']) ** DLOGN, R_unit * (LAM[b] / LAM['r']) ** beta, eps_fn,
                         {bb: (sed[b] if bb == b else 0.0) for bb in BANDS}), 1.0) for b in BANDS]


def structure(name, R_unit=1.0, pa=0.0):
    """Components for a structure with characteristic radius R_unit (arcsec) and orientation pa (rad).
    Returns list of (Component, flux fraction in r). Radii are rescaled later to hit r_half."""
    rot = np.exp(2j * pa)
    e = T.q_to_e
    if name.startswith('cgexp_z'):  # q 0.5 disc with the colour gradient and colours of z bin k
        return colour_gradient_disc(R_unit, T.const_eps(e(0.5) * rot), int(name[-1]))
    if name.startswith('cgtwist_z'):  # twist30 with the colour gradient of z bin k
        return colour_gradient_disc(R_unit, T.twist_eps(e(0.5), pa, pa + np.radians(30), R_unit, 0.35), int(name[-1]))
    if name.startswith('exp_z'):  # control: q 0.5 disc in the colours of z bin k, no gradient
        return [(T.Component(1, R_unit, T.const_eps(e(0.5) * rot), _sed(*ZBIN[int(name[-1])]['disc'])), 1.0)]
    if name.startswith('bd30_z'):  # bd30 with bulge and disc colours of z bin k
        zz = ZBIN[int(name[-1])]
        return [(T.Component(4, 0.35 * R_unit, T.const_eps(e(0.85) * rot), _sed(*zz['bulge'])), 0.3),
                (T.Component(1, R_unit, T.const_eps(e(0.45) * rot), _sed(*zz['disc'])), 0.7)]
    if name.startswith('pc'):  # devgap.py: a nearly unresolved round core (r_e 0.03 R_unit) carrying a fraction f of
        # the light, in an envelope of q 0.7; 'pcexp30' = 30 % core + exponential, 'pcdev30' = 30 % core + n = 4
        f, n = int(name[5:]) / 100, (1 if name[2:5] == 'exp' else 4)
        return [(T.Component(1, 0.03 * R_unit, T.const_eps(0), SED_RED), f),
                (T.Component(n, R_unit, T.const_eps(e(0.7) * rot), SED_RED), 1 - f)]
    if name.startswith('rserq'):  # as serq, in red-galaxy colours (devgap.py)
        q, n = name[5:].split('n')
        return [(T.Component(float(n), R_unit, T.const_eps(e(float(q)) * rot), SED_RED), 1.0)]
    if name.startswith('serq'):  # constant-shape Sersic disc, e.g. 'serq0.62n0.80': axis ratio 0.62, index 0.80
        q, n = name[4:].split('n')
        return [(T.Component(float(n), R_unit, T.const_eps(e(float(q)) * rot), SED_DISC), 1.0)]
    if name.startswith('expq'):  # constant-shape exponential disc of axis ratio q, e.g. 'expq0.62'
        return [(T.Component(1, R_unit, T.const_eps(e(float(name[4:])) * rot), SED_DISC), 1.0)]
    if name == 'exp_q50':
        return [(T.Component(1, R_unit, T.const_eps(e(0.5) * rot), SED_DISC), 1.0)]
    if name == 'exp_q30':
        return [(T.Component(1, R_unit, T.const_eps(e(0.3) * rot), SED_DISC), 1.0)]
    if name in ('bd10', 'bd30'):
        bt = 0.1 if name == 'bd10' else 0.3
        return [(T.Component(4, 0.35 * R_unit, T.const_eps(e(0.85) * rot), SED_BULGE), bt),
                (T.Component(1, R_unit, T.const_eps(e(0.45) * rot), SED_DISC), 1 - bt)]
    if name == 'twist30':
        return [(T.Component(1, R_unit, T.twist_eps(e(0.5), pa, pa + np.radians(30), R_unit, 0.35), SED_DISC), 1.0)]
    if name == 'egrad':
        return [(T.Component(1, R_unit, T.logistic_eps(e(0.85) * rot, e(0.40) * rot, R_unit, 0.35), SED_DISC), 1.0)]
    if name == 'dev_q70':
        return [(T.Component(4, R_unit, T.const_eps(e(0.7) * rot), SED_RED), 1.0)]
    raise KeyError(name)


STRUCTURES = ('exp_q50', 'exp_q30', 'bd10', 'bd30', 'twist30', 'egrad', 'dev_q70')


def build_galaxy(name, r_half, pa, flux_r):
    """Galaxy with half-light semi-major axis r_half (arcsec; isophotal, measured numerically)."""
    u = _unit_rhalf(name)
    comps = structure(name, r_half / u, pa)
    gal = T.Galaxy([c for c, _ in comps], {b: 0.0 for b in BANDS}, r_ref=r_half)
    # per band, component weights: r-band fraction times colour
    for c, fr in comps:
        c.sed = {b: fr * c.sed[b] for b in BANDS}
    gal.flux = {b: flux_r * sum(c.sed[b] for c in gal.comps) / sum(c.sed['r'] for c in gal.comps) for b in BANDS}
    return gal


_RH = {}


def _unit_rhalf(name):
    """Isophotal half-light semi-major axis (r band) of the structure with R_unit = 1."""
    if name in _RH:
        return _RH[name]
    if name in ('exp_q50', 'exp_q30', 'twist30', 'dev_q70') or name.startswith(('expq', 'serq', 'rserq', 'exp_z', 'cgexp_z', 'cgtwist_z')):
        # (colour-gradient discs: the r-band component alone carries the r light, with r_e = R_unit)
        _RH[name] = 1.0  # constant |e|: isophote areas are pi a^2 q, so r_half = r_e exactly
        return 1.0
    comps = structure(name, 1.0, 0.0)
    gal = T.Galaxy([c for c, _ in comps], {b: 1.0 for b in BANDS}, r_ref=1.0)
    for c, fr in comps:
        c.sed = {b: fr * c.sed[b] for b in BANDS}
    n, L = 1601, 16.0
    x = np.linspace(-L, L, n)
    u, v = np.meshgrid(x, x)
    sb = gal.surface_brightness(u, v, 'r')
    _RH[name] = isophotal_rhalf(sb, x[1] - x[0], u, v)
    return _RH[name]


def isophotal_rhalf(sb, dpix, u, v):
    """Semi-major axis of the isophote enclosing half the light: 2 sqrt(lambda_max) of the second
    moments of the (filled) region brighter than that isophote."""
    f = sb.ravel()
    o = np.argsort(f)[::-1]
    c = np.cumsum(f[o])
    k = np.searchsorted(c, 0.5 * c[-1])
    sel = o[:k + 1]
    uu, vv = u.ravel()[sel], v.ravel()[sel]
    Q = np.cov(np.vstack([uu, vv]), bias=True)
    return float(2 * np.sqrt(np.linalg.eigvalsh(Q).max()))


def isophote_profile(gal, r_half, band='r', nlev=24):
    """Local isophote shape against semi-major axis from thin rings between brightness levels of the
    unconvolved truth: returns a (arcsec), complex e (Tractor convention) of each ring."""
    L = 6 * r_half
    n = 801
    x = np.linspace(-L, L, n)
    u, v = np.meshgrid(x, x)
    sb = gal.surface_brightness(u, v, band)
    lv = np.quantile(sb[sb > sb.max() * 1e-4], np.linspace(0.02, 0.995, nlev + 1))[::-1]
    A, E = [], []
    for hi, lo in zip(lv[:-1], lv[1:]):
        m = (sb <= hi) & (sb > lo)
        if m.sum() < 30:
            continue
        uu, vv = u[m], v[m]
        Q = np.cov(np.vstack([uu, vv]), bias=True)
        w, V = np.linalg.eigh(Q)
        a, b = np.sqrt(2 * w[1]), np.sqrt(2 * w[0])  # ring of radius a: <x^2> = a^2 / 2
        phi = np.arctan2(V[1, 1], V[0, 1])
        A.append(a)
        E.append((a - b) / (a + b) * np.exp(2j * phi))
    return np.array(A), np.array(E)


def stamp_size(r_half, fwhm):
    n = int(2 * np.ceil((5 * r_half + 2.5 * fwhm) / R.PIX))
    return int(min(max(n, 64), 480))


def oversample(r_half, pix=R.PIX):
    rp = r_half / pix
    return 7 if rp < 4 else (5 if rp < 10 else 3)


def exposure_stamp(N, pix):
    """Stamp size in a camera's pixels covering the target stamp (N pixels of R.PIX); N itself on the target scale."""
    return N if abs(pix - R.PIX) < 1e-9 else int(2 * np.ceil(N * R.PIX / pix / 2))


class Config:
    def __init__(self, brick, exps, struct, res, snr, seed):
        self.brick, self.exps, self.struct, self.res, self.snr, self.seed = brick, exps, struct, res, snr, seed
        rexp = [e for e in exps if e.band == 'r']
        # r-band FWHM as PSFSIZE_R: inverse-variance weighted mean over the exposures
        w = np.array([1 / e.sig1 ** 2 for e in rexp])
        self.fwhm_r = float(np.sum(w * np.array([e.fwhm * e.pix for e in rexp])) / w.sum())
        self.r_half = res * self.fwhm_r
        self.N = stamp_size(self.r_half, self.fwhm_r)  # target (brick) grid
        self.s = oversample(self.r_half)
        # one rendering grid per camera: (cd, stamp size, oversampling)
        self.grids = []
        self.grid_of = []
        for e in exps:
            g = (tuple(e.cd.ravel()), exposure_stamp(self.N, e.pix), oversample(self.r_half, e.pix))
            if g not in self.grids:
                self.grids.append(g)
            self.grid_of.append(self.grids.index(g))
        self.Ns = [self.grids[i][1] for i in self.grid_of]
        self.bands = tuple(b for b in BANDS if any(e.band == b for e in exps))
        self.rng = np.random.default_rng(seed)
        self.offsets = [tuple(self.rng.uniform(-0.5, 0.5, 2)) for _ in exps]
        self.PF = [R.psf_ft(e.psf_img, n) for e, n in zip(exps, self.Ns)]

    def noise(self):
        return [self.rng.normal(0, e.sig1, (n, n)) for e, n in zip(self.exps, self.Ns)]


def comp_blocks(cfg, gal):
    """Fourier blocks of each component at unit r-band flux in the stamp (so bands combine
    linearly). Each block is normalised by its own stamp flux, so a shape perturbation of a shell,
    which changes isophote areas, leaves the flux unchanged: the kernel is a pure shape response
    (review, 28 Nov: an unnormalised perturbation moved flux by ~2.25 d eps for q 0.5)."""
    blocks = []  # [grid][component]
    for gi, (cdt, N, s) in enumerate(cfg.grids):
        cd = np.array(cdt).reshape(2, 2)
        pixarea = abs(np.linalg.det(cd)) * 3600 ** 2
        bg = []
        for c in gal.comps:
            g1 = T.Galaxy([c], {'r': 1.0}, gal.r_ref)
            g1.pert = gal.pert
            g1.shear = gal.shear
            c_sed = c.sed
            c.sed = {'r': 1.0}
            blk = R.lowpass_block(lambda u, v: g1.surface_brightness(u, v, 'r') * pixarea, N, s, cd)
            c.sed = c_sed
            if gal.pert is None and gi == 0:
                c.stamp_norm = float(blk[0, 0].real)
            bg.append(blk / float(blk[0, 0].real))
        blocks.append(bg)
    return blocks


def images_from_blocks(cfg, gal, blocks):
    out = []
    tot_r = sum(c.sed['r'] for c in gal.comps)
    for e, PF, (dx, dy), gi in zip(cfg.exps, cfg.PF, cfg.offsets, cfg.grid_of):
        G = sum(blk * (gal.flux['r'] * c.sed[e.band] / tot_r) for blk, c in zip(blocks[gi], gal.comps))
        out.append(R.image_from_block(G, PF, dx, dy))
    return out


def snr_r(cfg, imgs):
    return float(np.sqrt(sum(np.sum((im / e.sig1) ** 2) for im, e in zip(imgs, cfg.exps) if e.band == 'r')))


def gal_frame(e1, e2, pa):
    """Rotate Tractor (e1, e2) into the galaxy frame whose axis 1 lies along position angle pa."""
    z = complex(e1, e2) * np.exp(-2j * pa)
    return z.real, z.imag


def production_mask(tims, bands, N, blobmask):
    """The pixels DR10 fits a lone source over (oneblob.py model_selection_one_source, mask_others):
    per-band detection S/N, symmetrised about the source, > 5 in any band, holes filled, the
    component at the source, dilated by 4 pixels, within the source's segment (here the whole
    blob: one source). With reoptimize off, this fit is the catalogue shape.
    Also returns whether the centre lies in the S/N mask: where it does not, DR10.0.1 skips a
    non-reference source, so no catalogue shape exists to model."""
    from astrometry.util.multiproc import multiproc
    from scipy.ndimage import binary_dilation, binary_fill_holes, label
    from legacypipe.detection import detection_maps
    from .fit import make_wcs
    detmaps, detivs, _ = detection_maps(tims, make_wcs(N), bands, multiproc())
    ix = iy = N // 2
    fl = min(ix, N - 1 - ix)
    slc = (slice(iy - fl, iy + fl + 1), slice(ix - fl, ix + fl + 1))
    flip = np.zeros((N, N), bool)
    for dm, dv in zip(detmaps, detivs):
        sn = dm * np.sqrt(dv)
        sn[slc] = np.minimum(sn[slc], np.flipud(np.fliplr(sn[slc])))
        flip |= sn > 5.
    flip = binary_fill_holes(flip)
    lab, _ = label(flip)
    centre_in = bool(flip[iy, ix])
    if lab[iy, ix] != 0:
        flip = lab == lab[iy, ix]
    return binary_dilation(flip, iterations=4) & blobmask, centre_in


def mask_tims(tims, mask, N):
    """Zero each tim's inverse error outside a target-grid mask."""
    from .fit import make_wcs, target_mask_to_tim
    tw = make_wcs(N)
    for t in tims:
        t.inverr = np.where(target_mask_to_tim(mask, t, tw), t.inverr, 0).astype(np.float32)


def refit(tims_masked, src0, imgs):
    """Converged refit (priors on, as legacypipe) of src0's model to new images; returns the source."""
    from tractor import Tractor
    from tractor.dense_optimizer import ConstrainedDenseOptimizer
    for t, im in zip(tims_masked, imgs):
        t.data = im.astype(np.float32)
    from tractor.ellipses import EllipseE, EllipseESoft
    from legacypipe.survey import LegacyEllipseWithPriors
    src = src0.copy()
    sh = src.shape
    if isinstance(sh, EllipseE) and not isinstance(sh, EllipseESoft):
        # one_blob converts final shapes to EllipseE; fit as legacypipe does, with its ellipticity prior
        es = EllipseESoft.fromEllipseE(sh)
        src.shape = LegacyEllipseWithPriors(es.logre, es.ee1, es.ee2)
    tr = Tractor(tims_masked, [src], optimizer=ConstrainedDenseOptimizer())
    tr.freezeParam('images')
    tr.optimize_loop(priors=True, shared_params=False, alphas=[0.1, 0.3, 1.0], dchisq=1e-10, steps=200)
    return src


def run_config(cfg, n_noise=12, pa_noiseless=0.3):
    from .fit import make_tims, detect_and_fit, source_summary
    t0 = time.time()
    out = dict(brick=cfg.brick, struct=cfg.struct, res=cfg.res, snr_target=cfg.snr, fwhm_r=cfg.fwhm_r,
               r_half=cfg.r_half, N=cfg.N, s=cfg.s, bands=''.join(cfg.bands), nodes=NODES.tolist(),
               grids=[dict(N=n, s=ss, pix=float(np.sqrt(abs(np.linalg.det(np.reshape(c, (2, 2))))) * 3600)) for c, n, ss in cfg.grids])
    # ---- flux scale for the target S/N
    pa = pa_noiseless
    gal = build_galaxy(cfg.struct, cfg.r_half, pa, 1.0)
    blocks = comp_blocks(cfg, gal)
    imgs = images_from_blocks(cfg, gal, blocks)
    flux_r = cfg.snr / snr_r(cfg, imgs)
    gal.flux = {b: f * flux_r for b, f in gal.flux.items()}
    imgs = [im * flux_r for im in imgs]
    out['flux_r'] = flux_r
    # stamp flux of each unit-normalised component (analytic for constant shapes; ~1 checks the centre sampling)
    out['comp_stamp_norm'] = [c.stamp_norm for c in gal.comps]
    A, E = isophote_profile(gal, cfg.r_half)
    E = E * np.exp(-2j * pa)
    out['iso_a'] = (A / cfg.r_half).tolist()
    out['iso_e1'], out['iso_e2'] = E.real.tolist(), E.imag.tolist()
    # light fraction per shell (r band, truth)
    L = 6 * cfg.r_half
    x = np.linspace(-L, L, 601)
    u, v = np.meshgrid(x, x)
    sh = T.Shells(NODES)
    lf = {b: np.zeros(len(NODES)) for b in cfg.bands}
    for c in gal.comps:
        a = T.solve_a(u, v, c.eps_of_a)
        e0 = np.abs(c.eps_of_a(np.array(c.re)))
        sb = c.profile(a) / (c.norm() * (1 - e0) / (1 + e0))  # as Galaxy.surface_brightness
        w = np.array([(sb * sh.weight(k, a / cfg.r_half)).sum() for k in range(len(NODES))])
        for b in cfg.bands:
            lf[b] += w * c.sed[b]
    out['light_frac'] = (lf['r'] / lf['r'].sum()).tolist()
    out['light_frac_band'] = {b: (v / v.sum()).tolist() for b, v in lf.items()}
    # share of the image S/N^2 carried by each band (noiseless), which weights the bands in the joint fit
    s2 = {b: sum(np.sum((im / ex.sig1) ** 2) for im, ex in zip(imgs, cfg.exps) if ex.band == b) for b in cfg.bands}
    out['snr2_band'] = {b: float(v / sum(s2.values())) for b, v in s2.items()}

    # ---- noiseless full pipeline
    tims = make_tims(cfg.exps, imgs, cfg.offsets, cfg.N)
    src, mask, info = detect_and_fit(tims, cfg.bands, cfg.N)
    s0 = source_summary(src)
    s0['e1g'], s0['e2g'] = gal_frame(s0['e1'], s0['e2'], pa) if np.isfinite(s0['e1']) else (np.nan, np.nan)
    out['noiseless'] = dict(info, **{k: v for k, v in s0.items()})
    # ---- kernel (refits of the chosen model)
    if src is not None and s0['type'] in ('EXP', 'DEV', 'SER'):
        tm = make_tims(cfg.exps, imgs, cfg.offsets, cfg.N)
        mask_tims(tm, mask, cfg.N)
        pmask, centre_in = production_mask(tm, cfg.bands, cfg.N, mask)
        mask_tims(tm, pmask, cfg.N)
        out['mask_npix'] = dict(blob=int(mask.sum()), source=int(pmask.sum()), centre_in=centre_in)
        base = refit(tm, src, imgs)
        b = source_summary(base)
        out['kernel_base'] = dict(re=b['re'], e1g=gal_frame(b['e1'], b['e2'], pa)[0], e2g=gal_frame(b['e1'], b['e2'], pa)[1],
                                  sersic=b['sersic'])
        K = np.zeros((len(NODES), 2, 2))
        for k in range(len(NODES)):
            for d, unit in enumerate((1.0, 1j)):
                res_pm = []
                for sgn in (+1, -1):
                    gal.pert = (sh, k, sgn * EPS_K * unit * np.exp(2j * pa))
                    bl = comp_blocks(cfg, gal)
                    im = images_from_blocks(cfg, gal, bl)
                    s1 = source_summary(refit(tm, base, im))
                    res_pm.append(gal_frame(s1['e1'], s1['e2'], pa))
                gal.pert = None
                K[k, 0, d] = (res_pm[0][0] - res_pm[1][0]) / (2 * EPS_K)
                K[k, 1, d] = (res_pm[0][1] - res_pm[1][1]) / (2 * EPS_K)
        out['K'] = K.tolist()
    out['t_noiseless'] = time.time() - t0

    # ---- noisy realisations, paired perturbations
    noisy = []
    for j in range(n_noise):
        paj = cfg.rng.uniform(0, np.pi)
        unit = 1.0 if j % 2 == 0 else 1j
        noise = cfg.noise()
        row = dict(pa=paj, dir=int(j % 2))
        for tag, de in (('0', 0.0), ('p', EPS_N), ('m', -EPS_N)):
            g = build_galaxy(cfg.struct, cfg.r_half, paj, flux_r)
            if de != 0.0:
                g.pert = (T.Shells([1.0]), 0, de * unit * np.exp(2j * paj))  # one shell: W = 1 at every a
            bl = comp_blocks(cfg, g)
            im = [a + n for a, n in zip(images_from_blocks(cfg, g, bl), noise)]
            tims = make_tims(cfg.exps, im, cfg.offsets, cfg.N)
            try:
                s, _, inf = detect_and_fit(tims, cfg.bands, cfg.N)
                ss = source_summary(s)
            except Exception as ex:  # record, do not hide
                ss, inf = dict(type='ERROR', re=np.nan, e1=np.nan, e2=np.nan, sersic=np.nan), dict(err=repr(ex))
            e1g, e2g = gal_frame(ss['e1'], ss['e2'], paj) if np.isfinite(ss.get('e1', np.nan)) else (np.nan, np.nan)
            row[tag] = dict(type=ss['type'], re=ss['re'], e1g=e1g, e2g=e2g, sersic=ss['sersic'],
                            flux_r=ss.get('flux', {}).get('r', np.nan), nsrc=inf.get('nsrc_out', 0), dcen=inf.get('dcen', np.nan))
        noisy.append(row)
    out['noisy'] = noisy
    out['t_total'] = time.time() - t0
    return out


def to_json(o):
    def conv(x):
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, tuple):
            return list(x)
        raise TypeError(type(x))
    return json.dumps(o, default=conv)
