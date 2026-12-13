"""Production-fit kernel: the ring response of DR10's own fit, not of a converged refit.

The converged-refit kernel (experiment.run_config) describes a fit run to dchisq 1e-10 from the
catalogue solution. For large bulgy galaxies DR10's optimiser halts long before that (dchisq 0.1;
bd30 at res 8 is catalogued as SER n = 2.000 while the refit runs to n 3.7), so the refit kernel
describes another fit and was dropped. Here every perturbed image goes through legacypipe's whole
detection + one_blob, model selection included, exactly as the noiseless catalogue fit: the kernel
is then d e_catalogue / d eps_k, whatever the optimiser does on the way.

Two costs of that. A shell perturbation can flip the chosen type; such a pair gives no derivative
and is recorded as a flip. And the halting point of a stopped optimiser need not move smoothly with
the image, so each kernel is taken at two amplitudes and its sum is checked against the response to
the whole-shape perturbation (one shell, W = 1) at the same amplitude.
"""
import time
import numpy as np

from .experiment import NODES, gal_frame


def _fit(cfg, imgs):
    from .fit import make_tims, detect_and_fit, source_summary
    s, _, inf = detect_and_fit(make_tims(cfg.exps, imgs, cfg.offsets), cfg.bands, cfg.N)
    return source_summary(s), inf


def production_kernel(cfg, images, pa, eps_list=(0.02, 0.05), ideal=(1.0, 1.0)):
    """images(pert) -> exposures, pert = None or (k, z): shell k (None: whole shape) perturbed by
    the complex z in sky coordinates. pa: the galaxy's position angle (for the galaxy frame).
    ideal: the ideal response along the two galaxy-frame directions, dividing K (1 for parametric
    ellipticity perturbations; 1 -+ eps0^2 for real-galaxy shears)."""
    t0 = time.time()
    s0, inf = _fit(cfg, images(None))
    base = dict(inf, **s0)
    if np.isfinite(s0['e1']):
        base['e1g'], base['e2g'] = gal_frame(s0['e1'], s0['e2'], pa)
    out = dict(base=base, eps=list(eps_list), nodes=NODES.tolist())
    if s0['type'] not in ('EXP', 'DEV', 'SER'):
        out['t'] = time.time() - t0
        return out
    runs = {}
    for eps in eps_list:
        K = np.full((len(NODES) + 1, 2, 2), np.nan)  # last row: whole shape
        fits = []
        for k in list(range(len(NODES))) + [None]:
            row = len(NODES) if k is None else k
            for d, unit in enumerate((1.0, 1j)):
                pm = []
                for sgn in (+1, -1):
                    s, _ = _fit(cfg, images((k, sgn * eps * unit * np.exp(2j * pa))))
                    eg = gal_frame(s['e1'], s['e2'], pa) if np.isfinite(s['e1']) else (np.nan, np.nan)
                    pm.append(dict(type=s['type'], re=s['re'], sersic=s['sersic'], e1g=eg[0], e2g=eg[1]))
                fits.append(dict(k=k, d=d, p=pm[0], m=pm[1]))
                if pm[0]['type'] == pm[1]['type'] == s0['type']:
                    for c, comp in enumerate(('e1g', 'e2g')):
                        K[row, c, d] = (pm[0][comp] - pm[1][comp]) / (2 * eps) / ideal[d]
        runs[str(eps)] = dict(K=K.tolist(), fits=fits)
    out['runs'] = runs
    out['t'] = time.time() - t0
    return out


def parametric_images(cfg, gal):
    """images(pert) for a tsims.experiment galaxy (flux already set)."""
    from . import truth as T
    from .experiment import comp_blocks, images_from_blocks
    shells, whole = T.Shells(NODES), T.Shells([1.0])

    def images(pert):
        if pert is None:
            gal.pert = None
        else:
            k, z = pert
            gal.pert = (whole, 0, z) if k is None else (shells, k, z)
        im = images_from_blocks(cfg, gal, comp_blocks(cfg, gal))
        gal.pert = None
        return im
    return images


def real_images(cfg, rt, flux_r):
    from .realgal import blocks_real, images_real

    def images(pert):
        return images_real(cfg, blocks_real(cfg, rt, pert), flux_r, rt.col)
    return images
