"""Controlled multi-epoch pixel-injection primitives for faint-galaxy systematics.

Built directly on :mod:`narcissus.images.rendering` (GalSim) to isolate and test
shear-measurement systematics from ground truth: noisy-S/N selection bias near
the S/N = 10 boundary, exposure-wide faint-galaxy PSF-aligned covariance and
multi-epoch B-modes, and ``T/T_PSF > 3`` close-pair plus PSF-wing leakage.

Every function takes explicit parameters and random generators so experiments
can pair sheared arms, 90-degree shape-noise-cancelling ring pairs, and
pipeline variants under Common Random Numbers (CRN).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage

from .rendering import (
    GalaxyParams,
    PsfSpec,
    build_galaxy,
    build_psf,
    get_backend_module,
)

# UNIONS MegaCam defaults (r-band CFIS).
MEGAM_PIXEL_SCALE = 0.1857
MEGAM_PHOTZP = 31.712
MEGAM_SKY_RMS = 15.0
DEFAULT_STAMP_SIZE = 51

# SExtractor's standard 3-px FWHM 7x7 Gaussian detection kernel (gauss_3.0_7x7.conv).
_GAUSS_3P0_7X7_RAW = np.array(
    [
        [0.015524, 0.044577, 0.088702, 0.111273, 0.088702, 0.044577, 0.015524],
        [0.044577, 0.127996, 0.254695, 0.319504, 0.254695, 0.127996, 0.044577],
        [0.088702, 0.254695, 0.506811, 0.635769, 0.506811, 0.254695, 0.088702],
        [0.111273, 0.319504, 0.635769, 0.797538, 0.635769, 0.319504, 0.111273],
        [0.088702, 0.254695, 0.506811, 0.635769, 0.506811, 0.254695, 0.088702],
        [0.044577, 0.127996, 0.254695, 0.319504, 0.254695, 0.127996, 0.044577],
        [0.015524, 0.044577, 0.088702, 0.111273, 0.088702, 0.044577, 0.015524],
    ],
    dtype=np.float64,
)
SEXTRACTOR_GAUSS_3P0_7X7 = _GAUSS_3P0_7X7_RAW / _GAUSS_3P0_7X7_RAW.sum()


@dataclass(frozen=True)
class EpochCondition:
    """Observing condition for one single-exposure postage stamp."""

    fwhm: float = 0.72
    g1_psf: float = 0.0
    g2_psf: float = 0.0
    sky_rms: float = MEGAM_SKY_RMS
    psf_kind: str = "moffat"
    moffat_beta: float = 3.0
    dx_dither: float = 0.0
    dy_dither: float = 0.0
    scale: float = MEGAM_PIXEL_SCALE
    psf_image: np.ndarray | None = None
    exp_id: int = 0
    ccd_id: int = 0

    def to_psf_spec(self) -> PsfSpec:
        """Convert to a :class:`narcissus.images.rendering.PsfSpec`.

        When ``psf_image`` is supplied, ``g1`` and ``g2`` are forced to zero so
        empirical PSF stamps are never double-sheared.
        """
        if self.psf_image is not None:
            return PsfSpec(
                kind="interpolated",
                image=self.psf_image,
                scale=self.scale,
                x_interpolant="lanczos5",
                g1=0.0,
                g2=0.0,
            )
        return PsfSpec(
            kind=self.psf_kind,
            fwhm=self.fwhm,
            beta=self.moffat_beta,
            g1=self.g1_psf,
            g2=self.g2_psf,
        )


@dataclass(frozen=True)
class CompanionSpec:
    """Controlled neighbour galaxy injected into the same multi-epoch scene."""

    sep_arcsec: float
    pos_angle_rad: float
    flux_ratio: float = 1.0
    hlr_arcsec: float | None = None
    g1: float = 0.0
    g2: float = 0.0
    sersic_n: float = 1.0
    profile: str = "sersic"
    apply_shear: bool = True


def ab_mag_to_adu(mag: float | np.ndarray, photzp: float = MEGAM_PHOTZP) -> float | np.ndarray:
    """Convert AB magnitude to single-exposure ADU flux at zero-point ``photzp``."""
    return 10.0 ** (-0.4 * (np.asarray(mag, dtype=np.float64) - photzp))


def compose_reduced_shear(
    g1_int: float, g2_int: float, g1_ext: float, g2_ext: float
) -> tuple[float, float]:
    """Exact complex reduced-shear composition ``(g_int + g_ext) / (1 + g_ext* g_int)``."""
    gi = complex(g1_int, g2_int)
    ge = complex(g1_ext, g2_ext)
    gtot = (gi + ge) / (1.0 + ge.conjugate() * gi)
    return float(gtot.real), float(gtot.imag)


def render_multiepoch_scene(
    primary: GalaxyParams,
    epochs: Sequence[EpochCondition],
    *,
    stamp_size: int = DEFAULT_STAMP_SIZE,
    shear: tuple[float, float] = (0.0, 0.0),
    companions: Sequence[CompanionSpec] = (),
    noise_cube: np.ndarray | None = None,
    mcal_noise_cube: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    psf_model_epochs: Sequence[EpochCondition] | None = None,
    gsparams: Any = None,
) -> dict[str, np.ndarray]:
    """Render a multi-epoch scene (primary + optional companions) and matching PSF stamps.

    Both the galaxy stamps and the PSF stamps are drawn with GalSim's ``method="fft"``
    (pixel-convolved effective PSF) on the same pixel grid so that deconvolution by
    the PSF stamp cancels the pixel response exactly. When ``noise_cube`` is supplied
    (standard-normal array of shape ``(n_epoch, stamp_size, stamp_size)``), the same
    sky noise realization is scaled by each epoch's ``sky_rms`` for Common Random
    Numbers across paired shear arms or pipeline variants.

    Parameters
    ----------
    primary : GalaxyParams
        Intrinsic morphology of the central galaxy (``g1, g2`` are intrinsic
        reduced ellipticity before ``shear`` is composed).
    epochs : sequence of EpochCondition
        True observing conditions for each exposure.
    stamp_size : int
        Square stamp width in pixels (odd, default 51).
    shear : (float, float)
        External reduced shear ``(g1, g2)`` applied to the primary (and to
        companions with ``apply_shear=True``).
    companions : sequence of CompanionSpec
        Optional neighbouring galaxies at controlled separation and angle.
    noise_cube : ndarray, optional
        Pre-drawn unit-variance Gaussian noise ``(E, N, N)`` for sky noise (CRN).
    mcal_noise_cube : ndarray, optional
        Pre-drawn unit-variance Gaussian noise ``(E, N, N)`` for metacal noise
        correction (CRN).
    rng : numpy.random.Generator, optional
        Used to draw ``noise_cube`` / ``mcal_noise_cube`` if not provided.
    psf_model_epochs : sequence of EpochCondition, optional
        Optional separate PSF conditions for the *model* PSF stamps handed to
        metacal (defaults to ``epochs``, i.e. exact true PSF).

    Returns
    -------
    dict of ndarray
        ``images``, ``clean_images``, ``noises``, ``weights``, ``psfs``,
        ``jmat`` ``(E, 2, 2)``, ``offsets_px`` ``(E, 2)`` as ``(dy, dx)`` in pixels,
        ``sky_rms`` ``(E,)``, ``psf_g`` ``(E, 2)``, ``psf_fwhm`` ``(E,)``.
    """
    gs = get_backend_module("galsim")
    n_epoch = len(epochs)
    if n_epoch == 0:
        raise ValueError("epochs must be non-empty.")
    if psf_model_epochs is not None and len(psf_model_epochs) != n_epoch:
        raise ValueError("psf_model_epochs must have the same length as epochs.")

    g1_ext, g2_ext = float(shear[0]), float(shear[1])
    g1_tot, g2_tot = compose_reduced_shear(primary.g1, primary.g2, g1_ext, g2_ext)
    sheared_primary = GalaxyParams(
        profile=primary.profile,
        flux=primary.flux,
        hlr=primary.hlr,
        g1=g1_tot,
        g2=g2_tot,
        mu=primary.mu,
        dx=primary.dx,
        dy=primary.dy,
        sersic_n=primary.sersic_n,
        spergel_nu=primary.spergel_nu,
        bulge_frac=primary.bulge_frac,
        bulge_hlr=primary.bulge_hlr,
        stamp_image=primary.stamp_image,
        stamp_scale=primary.stamp_scale,
    )
    gal_objs = [build_galaxy(sheared_primary, backend="galsim")]
    if companions:
        for comp in companions:
            c_g1, c_g2 = (
                compose_reduced_shear(comp.g1, comp.g2, g1_ext, g2_ext)
                if comp.apply_shear
                else (comp.g1, comp.g2)
            )
            c_params = GalaxyParams(
                profile=comp.profile,
                flux=float(primary.flux) * float(comp.flux_ratio),
                hlr=float(comp.hlr_arcsec) if comp.hlr_arcsec is not None else float(primary.hlr),
                g1=c_g1,
                g2=c_g2,
                sersic_n=comp.sersic_n,
            )
            c_obj = build_galaxy(c_params, backend="galsim")
            # Shift companion in arcsec (shear positions too when shear is applied).
            dx_c = comp.sep_arcsec * np.cos(comp.pos_angle_rad)
            dy_c = comp.sep_arcsec * np.sin(comp.pos_angle_rad)
            if comp.apply_shear and (g1_ext != 0.0 or g2_ext != 0.0):
                fac = 1.0 / np.sqrt(1.0 - g1_ext * g1_ext - g2_ext * g2_ext)
                dx_s = fac * ((1.0 + g1_ext) * dx_c + g2_ext * dy_c)
                dy_s = fac * (g2_ext * dx_c + (1.0 - g1_ext) * dy_c)
                dx_c, dy_c = dx_s, dy_s
            gal_objs.append(c_obj.shift(dx_c, dy_c))
        scene_obj = gs.Add(gal_objs, gsparams=gsparams)
    else:
        scene_obj = gal_objs[0]

    clean_images = np.empty((n_epoch, stamp_size, stamp_size), dtype=np.float64)
    psfs = np.empty((n_epoch, stamp_size, stamp_size), dtype=np.float64)
    weights = np.empty((n_epoch, stamp_size, stamp_size), dtype=np.float64)
    jmat = np.zeros((n_epoch, 2, 2), dtype=np.float64)
    offsets_px = np.empty((n_epoch, 2), dtype=np.float64)
    sky_rms = np.empty(n_epoch, dtype=np.float64)
    psf_g = np.empty((n_epoch, 2), dtype=np.float64)
    psf_fwhm = np.empty(n_epoch, dtype=np.float64)

    for e, ep in enumerate(epochs):
        psf_true = build_psf(ep.to_psf_spec(), backend="galsim")
        conv = gs.Convolve([scene_obj, psf_true], gsparams=gsparams)
        dx_px = float(primary.dx) + float(ep.dx_dither)
        dy_px = float(primary.dy) + float(ep.dy_dither)
        im = conv.drawImage(
            nx=stamp_size,
            ny=stamp_size,
            scale=ep.scale,
            offset=(dx_px, dy_px),
            method="fft",
            dtype=np.float64,
        )
        clean_images[e] = im.array

        ep_mod = ep if psf_model_epochs is None else psf_model_epochs[e]
        psf_mod = psf_true if psf_model_epochs is None else build_psf(ep_mod.to_psf_spec(), backend="galsim")
        psf_im = psf_mod.drawImage(
            nx=stamp_size,
            ny=stamp_size,
            scale=ep_mod.scale,
            offset=(0.0, 0.0),
            method="fft",
            dtype=np.float64,
        ).array
        psf_sum = float(psf_im.sum())
        if psf_sum > 0.0:
            psf_im = psf_im / psf_sum
        psfs[e] = psf_im

        sky_rms[e] = float(ep.sky_rms)
        weights[e].fill(1.0 / (ep.sky_rms * ep.sky_rms) if ep.sky_rms > 0.0 else 1.0)
        jmat[e, 0, 0] = ep.scale
        jmat[e, 1, 1] = ep.scale
        # (row, col) = (dy, dx) pixel offset from stamp centre.
        offsets_px[e, 0] = dy_px
        offsets_px[e, 1] = dx_px
        if ep.psf_image is not None and ep.g1_psf == 0.0 and ep.g2_psf == 0.0:
            mg1, mg2, _ = _adaptive_moments_g_sigma(psf_im)
            psf_g[e, 0] = mg1
            psf_g[e, 1] = mg2
        else:
            psf_g[e, 0] = ep.g1_psf
            psf_g[e, 1] = ep.g2_psf
        psf_fwhm[e] = ep.fwhm

    if noise_cube is None:
        if rng is None:
            noise_cube = np.zeros_like(clean_images)
        else:
            noise_cube = rng.standard_normal(clean_images.shape)
    if mcal_noise_cube is None:
        if rng is None:
            mcal_noise_cube = np.zeros_like(clean_images)
        else:
            mcal_noise_cube = rng.standard_normal(clean_images.shape)

    images = clean_images + noise_cube * sky_rms[:, None, None]
    noises = mcal_noise_cube * sky_rms[:, None, None]

    return {
        "images": images,
        "clean_images": clean_images,
        "noises": noises,
        "weights": weights,
        "psfs": psfs,
        "jmat": jmat,
        "offsets_px": offsets_px,
        "sky_rms": sky_rms,
        "psf_g": psf_g,
        "psf_fwhm": psf_fwhm,
    }


def _adaptive_moments_g_sigma(img: np.ndarray) -> tuple[float, float, float]:
    """Measure adaptive-moment ``(g1, g2, sigma_px)`` of a 2D stamp."""
    ny, nx = img.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    yc, xc = (ny - 1.0) / 2.0, (nx - 1.0) / 2.0
    sxx, syy, sxy = 4.0, 4.0, 0.0
    for _ in range(25):
        det = max(sxx * syy - sxy * sxy, 1e-12)
        dx = xx - xc
        dy = yy - yc
        q = (syy * dx * dx + sxx * dy * dy - 2.0 * sxy * dx * dy) / det
        w = np.exp(-0.5 * np.minimum(q, 100.0)) * img
        sw = float(w.sum())
        if sw <= 0.0:
            return 0.0, 0.0, 1.5
        xc = float((w * xx).sum() / sw)
        yc = float((w * yy).sum() / sw)
        dx = xx - xc
        dy = yy - yc
        mxx = float((w * dx * dx).sum() / sw)
        myy = float((w * dy * dy).sum() / sw)
        mxy = float((w * dx * dy).sum() / sw)
        detm = max(mxx * myy - mxy * mxy, 1e-12)
        nxx = myy / detm - syy / det
        nyy = mxx / detm - sxx / det
        nxy = -mxy / detm + sxy / det
        detn = max(nxx * nyy - nxy * nxy, 1e-12)
        sxx, syy, sxy = nyy / detn, nxx / detn, -nxy / detn
    tr = max(sxx + syy, 1e-6)
    det = max(sxx * syy - sxy * sxy, 1e-12)
    denom = tr + 2.0 * np.sqrt(det)
    return float((sxx - syy) / denom), float(2.0 * sxy / denom), float(det ** 0.25)


def make_counter_stretched_kernel(
    psf_stamp: np.ndarray,
    *,
    base_fwhm_px: float = 3.0,
    size: int = 15,
    max_iter: int = 15,
    stretch_fraction: float = 1.0,
) -> np.ndarray:
    """Solve for a constant-determinant counter-stretched Gaussian kernel so ``psf_stamp * kernel`` is round.

    Matches ``shapepipe.modules.psfex_interp_package.counter_filter``: uses
    covariance ``[[a - d1, -d2], [-d2, a + d1]]`` with ``a = sqrt(sigma_f^4 + d1^2 + d2^2)``
    so ``det(Sigma) = sigma_f^4`` and the L2 pixel-noise norm stay identical to
    a round Gaussian of width ``base_fwhm_px`` while reducing the convolved PSF
    ellipticity by ``stretch_fraction`` (1.0 nulls the point-source PSF to ``< 1e-4``;
    values in ``(0, 1)`` apply partial counter-stretching to avoid overshooting
    extended galaxies and filtered noise anisotropy).
    """
    psf = np.asarray(psf_stamp, dtype=np.float64)
    psf = psf / max(float(psf.sum()), 1e-30)

    def _gauss_kernel(sigma_f: float, d1: float, d2: float) -> np.ndarray:
        s4 = sigma_f ** 4
        a = float(np.sqrt(s4 + d1 * d1 + d2 * d2))
        half = (size - 1) / 2.0
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float64) - half
        q = ((a + d1) * xx * xx + 2.0 * d2 * xx * yy + (a - d1) * yy * yy) / s4
        k = np.exp(-0.5 * q)
        return k / float(k.sum())

    sigma_f = base_fwhm_px / 2.3548200450309493
    d_cap = 3.0 * sigma_f * sigma_f
    pg1, pg2, psig = _adaptive_moments_g_sigma(psf)
    g2_norm = min(pg1 * pg1 + pg2 * pg2, 0.25)
    scale0 = (psig * psig) * 2.0 / (1.0 - g2_norm)
    d1 = scale0 * pg1
    d2 = scale0 * pg2

    for _ in range(max_iter):
        r = float(np.hypot(d1, d2))
        if r > d_cap:
            d1 *= d_cap / r
            d2 *= d_cap / r
        ker = _gauss_kernel(sigma_f, d1, d2)
        conv = ndimage.convolve(psf, ker, mode="constant", cval=0.0)
        rg1, rg2, rsig = _adaptive_moments_g_sigma(conv)
        if np.hypot(rg1, rg2) < 1e-4:
            break
        step = 1.6 * rsig * rsig
        d1 += step * rg1
        d2 += step * rg2
    sf = float(stretch_fraction)
    return _gauss_kernel(sigma_f, sf * d1, sf * d2)


def detect_and_mask_stamp(
    coadd: np.ndarray,
    coadd_rms: float,
    *,
    filter_kernel: np.ndarray | None = None,
    thresh_sigma: float = 1.0,
    minarea: int = 3,
    blend_handling: str = "uberseg",
    dilate_neighbour: int = 1,
    deblend_min_sep_px: int = 2,
) -> dict[str, Any]:
    """SExtractor-style detection, deblending, centroiding, and UberSeg/noisefill mask.

    Matches ShapePipe's ``default_tile.sex`` (``DETECT_THRESH = 1.0`` in units of
    unfiltered pixel ``coadd_rms``, ``DETECT_MINAREA = 3``, ``gauss_3.0_7x7.conv``):
    convolves ``coadd`` with ``filter_kernel``, thresholds ``filt > thresh_sigma * coadd_rms``
    (equivalent to ~4.5 sigma of the filtered noise, giving <0.5% false sky islands),
    splits multi-peak footprints via nearest-peak assignment, measures the Gaussian-
    windowed centroid of the central detection, and builds either an ``uberseg``
    Voronoi neighbour mask or a direct ``noisefill`` segmentation mask.
    """
    ker = SEXTRACTOR_GAUSS_3P0_7X7 if filter_kernel is None else np.asarray(filter_kernel, dtype=np.float64)
    ker = ker / float(ker.sum())
    filt = ndimage.convolve(coadd, ker, mode="constant", cval=0.0)
    filt_rms = coadd_rms * float(np.sqrt(np.sum(ker * ker)))
    # SExtractor's DETECT_THRESH scales the unfiltered pixel RMS (default_tile.sex: 1.0).
    above = filt > (thresh_sigma * coadd_rms)

    # Connected components with 8-connectivity.
    raw_labels, n_comp = ndimage.label(above, structure=np.ones((3, 3), dtype=int))
    # Prune components smaller than minarea.
    if n_comp > 0:
        counts = np.bincount(raw_labels.ravel())
        keep = counts >= minarea
        keep[0] = False
        above = keep[raw_labels]
        raw_labels, n_comp = ndimage.label(above, structure=np.ones((3, 3), dtype=int))

    ny, nx = coadd.shape
    cy, cx = (ny - 1) // 2, (nx - 1) // 2

    # Deblend multi-peak islands using SExtractor-style saddle-contrast verification:
    # a secondary local maximum is only split if the intensity along the straight line
    # connecting it to the primary peak drops to a genuine saddle (< 0.85 * peak_2) and
    # the peak exceeds DEBLEND_MINCONT-like contrast above the saddle (preventing noise
    # peaks in the outer wings of large T/T_PSF > 3 isolated galaxies from shredding).
    seg = np.zeros_like(raw_labels)
    next_id = 1
    if n_comp > 0:
        foot_size = 2 * deblend_min_sep_px + 1
        loc_max = (filt == ndimage.maximum_filter(filt, size=foot_size)) & above
        for comp_id in range(1, n_comp + 1):
            mask_c = raw_labels == comp_id
            peaks = np.argwhere(loc_max & mask_c)
            if len(peaks) <= 1:
                seg[mask_c] = next_id
                next_id += 1
            else:
                pvals = filt[peaks[:, 0], peaks[:, 1]]
                order = np.argsort(pvals)[::-1]
                peaks = peaks[order]
                pvals = pvals[order]
                # Keep primary peak, then accept secondary peaks only with real saddle dip & significance.
                kept_peaks = [peaks[0]]
                for k_i in range(1, len(peaks)):
                    pk = peaks[k_i]
                    pv = float(pvals[k_i])
                    if pv < max(1.5 * coadd_rms, 0.03 * float(pvals[0])):
                        continue
                    # Check saddle along line to every already-kept peak.
                    is_distinct = True
                    for kp in kept_peaks:
                        dist = float(np.hypot(pk[0] - kp[0], pk[1] - kp[1]))
                        if dist < max(3.0, float(deblend_min_sep_px) + 1.0):
                            is_distinct = False
                            break
                        n_samp = max(int(np.ceil(dist * 2.0)), 5)
                        ys = np.rint(np.linspace(kp[0], pk[0], n_samp)).astype(int)
                        xs = np.rint(np.linspace(kp[1], pk[1], n_samp)).astype(int)
                        saddle = float(np.min(filt[ys, xs]))
                        # Require genuine valley: prominence above saddle >= max(1.0*coadd_rms, 0.15*pv).
                        if (pv - saddle) < max(1.0 * coadd_rms, 0.15 * pv):
                            is_distinct = False
                            break
                    if is_distinct:
                        kept_peaks.append(pk)
                if len(kept_peaks) <= 1:
                    seg[mask_c] = next_id
                    next_id += 1
                else:
                    kp_arr = np.asarray(kept_peaks)
                    py, px = np.nonzero(mask_c)
                    d2 = (py[:, None] - kp_arr[None, :, 0]) ** 2 + (px[:, None] - kp_arr[None, :, 1]) ** 2
                    nearest = np.argmin(d2, axis=1)
                    for k in range(len(kp_arr)):
                        sub = nearest == k
                        if np.count_nonzero(sub) >= 2:
                            seg[py[sub], px[sub]] = next_id
                            next_id += 1

    # Find central object label (check 3x3 box around centre).
    central_id = int(seg[cy, cx])
    if central_id == 0:
        box = seg[max(0, cy - 2) : cy + 3, max(0, cx - 2) : cx + 3]
        nz = box[box > 0]
        if nz.size > 0:
            vals, cnts = np.unique(nz, return_counts=True)
            central_id = int(vals[np.argmax(cnts)])

    detected = central_id > 0
    unique_ids = [int(u) for u in np.unique(seg) if u > 0]
    n_objects = len(unique_ids)
    has_neighbour = any(u != central_id for u in unique_ids)

    # Windowed centroid (XWIN/YWIN proxy) around the detected central footprint.
    cen_y, cen_x = float(cy), float(cx)
    if detected:
        cmask = seg == central_id
        yy, xx = np.mgrid[0:ny, 0:nx]
        w0 = np.maximum(coadd, 0.0) * cmask
        sw0 = float(w0.sum())
        if sw0 > 0.0:
            cen_y = float((w0 * yy).sum() / sw0)
            cen_x = float((w0 * xx).sum() / sw0)
        # 3 iterations of Gaussian-windowed centroid (sigma = 2.0 px, SExtractor XWIN).
        for _ in range(3):
            r2 = (yy - cen_y) ** 2 + (xx - cen_x) ** 2
            gw = np.exp(-0.5 * r2 / 4.0) * np.maximum(coadd, 0.0) * cmask
            sgw = float(gw.sum())
            if sgw > 0.0:
                cen_y = float((gw * yy).sum() / sgw)
                cen_x = float((gw * xx).sum() / sgw)

    # Build neighbour mask matching ShapePipe's uberseg vs noisefill.
    neighbour_mask = np.zeros((ny, nx), dtype=bool)
    if detected and has_neighbour:
        other = (seg > 0) & (seg != central_id)
        if blend_handling == "uberseg":
            if dilate_neighbour > 0:
                other_dil = ndimage.binary_dilation(other, iterations=dilate_neighbour)
            else:
                other_dil = other
            own = (seg == central_id) & (~other_dil)
            if own.any() and other_dil.any():
                dist_own = ndimage.distance_transform_edt(~own)
                dist_other = ndimage.distance_transform_edt(~other_dil)
                neighbour_mask = other_dil | (dist_other < dist_own)
            else:
                neighbour_mask = other_dil
        elif blend_handling == "noisefill":
            neighbour_mask = (
                ndimage.binary_dilation(other, iterations=dilate_neighbour)
                if dilate_neighbour > 0
                else other
            )
        elif blend_handling == "none":
            pass
        else:
            raise ValueError(f"Unknown blend_handling {blend_handling!r}")

    return {
        "detected": detected,
        "central_id": central_id,
        "n_objects": n_objects,
        "has_neighbour": has_neighbour,
        "seg": seg,
        "neighbour_mask": neighbour_mask,
        "cen_dy_px": cen_y - float(cy),
        "cen_dx_px": cen_x - float(cx),
        "peak_snr_filt": float(filt[cy, cx] / filt_rms) if filt_rms > 0 else 0.0,
    }


def compute_template_snr(
    images: np.ndarray,
    weights: np.ndarray,
    *,
    aperture_sigma_px: float = 2.5,
) -> float:
    """Fixed circular Gaussian aperture S/N on the raw stamps, independent of fitted ``(g1, g2, T)``.

    Because the circular weight window does not adapt to the galaxy's noisy
    fitted ellipticity, size, or ``chi2/dof``, it decouples S/N from fitted
    shape parameters.
    """
    _n_e, ny, nx = images.shape
    cy, cx = (ny - 1.0) / 2.0, (nx - 1.0) / 2.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    tpl = np.exp(-0.5 * ((yy - cy) ** 2 + (xx - cx) ** 2) / (aperture_sigma_px ** 2))
    num = float(np.sum(images * weights * tpl[None, :, :]))
    den = float(np.sum(weights * (tpl[None, :, :] ** 2)))
    return num / np.sqrt(den) if den > 0.0 else 0.0


def cross_ccd_exposure_covariance(
    exp_id: np.ndarray,
    ccd_id: np.ndarray,
    e1_err: np.ndarray,
    e2_err: np.ndarray,
    p1_exp: np.ndarray,
    p2_exp: np.ndarray,
    weights: np.ndarray | None = None,
) -> dict[str, float]:
    """Exact cross-CCD (``ccd_a != ccd_b``) exposure-wide covariance and PSF-aligned power.

    Implements the unbiased cross-CCD estimator used in UNIONS B-mode forensics:
    for each exposure ``a``, aggregates weighted sums per CCD ``(W_c, S1_c, S2_c)``
    and computes exact off-diagonal pairs ``c != c'``:
      - ``xi_plus``: ``<(e1_i e1_j + e2_i e2_j)>_{ccd_i != ccd_j}``
      - ``xi_minus_axis``: ``<(e1_i e1_j - e2_i e2_j)>_{ccd_i != ccd_j}``
      - ``power_along_psf``: ``<e_par_i e_par_j>_{ccd_i != ccd_j}`` where ``e_par`` is
        projected onto the unit vector along the exposure's mean PSF ``(P1_a, P2_a)``
      - ``power_across_psf``: ``<e_perp_i e_perp_j>_{ccd_i != ccd_j}``
    along with leave-one-exposure-out jackknife standard errors.
    """
    exp_id = np.asarray(exp_id)
    ccd_id = np.asarray(ccd_id)
    e1 = np.asarray(e1_err, dtype=np.float64)
    e2 = np.asarray(e2_err, dtype=np.float64)
    p1 = np.asarray(p1_exp, dtype=np.float64)
    p2 = np.asarray(p2_exp, dtype=np.float64)
    w = np.ones_like(e1) if weights is None else np.asarray(weights, dtype=np.float64)

    ok = np.isfinite(e1) & np.isfinite(e2) & np.isfinite(p1) & np.isfinite(p2) & np.isfinite(w) & (w > 0)
    exp_id, ccd_id, e1, e2, p1, p2, w = exp_id[ok], ccd_id[ok], e1[ok], e2[ok], p1[ok], p2[ok], w[ok]

    uniq_exps = np.unique(exp_id)
    # Per-exposure pair numerators & denominators: [W_pairs, N_plus, N_minus, N_par, N_perp].
    per_exp = np.zeros((len(uniq_exps), 5), dtype=np.float64)

    for idx, eid in enumerate(uniq_exps):
        m = exp_id == eid
        ccds = ccd_id[m]
        we = w[m]
        x1, x2 = e1[m], e2[m]
        # Exposure-mean PSF direction (unit vector in spin-2 plane).
        pm1 = float(np.average(p1[m], weights=we))
        pm2 = float(np.average(p2[m], weights=we))
        pnorm = float(np.hypot(pm1, pm2))
        if pnorm > 1e-12:
            u1, u2 = pm1 / pnorm, pm2 / pnorm
        else:
            u1, u2 = 1.0, 0.0
        epar = x1 * u1 + x2 * u2
        eperp = -x1 * u2 + x2 * u1

        _, inv = np.unique(ccds, return_inverse=True)
        nc = int(inv.max()) + 1
        if nc < 2:
            continue
        wc = np.bincount(inv, weights=we, minlength=nc)
        s1 = np.bincount(inv, weights=we * x1, minlength=nc)
        s2 = np.bincount(inv, weights=we * x2, minlength=nc)
        sp = np.bincount(inv, weights=we * epar, minlength=nc)
        sq = np.bincount(inv, weights=we * eperp, minlength=nc)

        # Sum_{c != c'} a_c b_{c'} = (sum a)(sum b) - sum(a_c b_c).
        wtot = float(wc.sum() ** 2 - np.sum(wc * wc))
        if wtot <= 0.0:
            continue
        n11 = float(s1.sum() ** 2 - np.sum(s1 * s1))
        n22 = float(s2.sum() ** 2 - np.sum(s2 * s2))
        npp = float(sp.sum() ** 2 - np.sum(sp * sp))
        nqq = float(sq.sum() ** 2 - np.sum(sq * sq))
        per_exp[idx] = [wtot, n11 + n22, n11 - n22, npp, nqq]

    valid = per_exp[:, 0] > 0
    per_exp = per_exp[valid]
    n_exp = len(per_exp)
    if n_exp == 0:
        return {
            "n_exp": 0,
            "xi_plus": np.nan,
            "xi_plus_err": np.nan,
            "xi_minus_axis": np.nan,
            "xi_minus_axis_err": np.nan,
            "power_along_psf": np.nan,
            "power_along_psf_err": np.nan,
            "power_across_psf": np.nan,
            "power_across_psf_err": np.nan,
        }

    tot = per_exp.sum(axis=0)
    est = tot[1:] / tot[0]
    if n_exp >= 2:
        del_tot = tot[None, :] - per_exp
        del_est = del_tot[:, 1:] / del_tot[:, 0:1]
        mean_del = del_est.mean(axis=0)
        se = np.sqrt((n_exp - 1.0) / n_exp * np.sum((del_est - mean_del) ** 2, axis=0))
    else:
        se = np.full(4, np.nan)

    return {
        "n_exp": int(n_exp),
        "xi_plus": float(est[0]),
        "xi_plus_err": float(se[0]),
        "xi_minus_axis": float(est[1]),
        "xi_minus_axis_err": float(se[1]),
        "power_along_psf": float(est[2]),
        "power_along_psf_err": float(se[2]),
        "power_across_psf": float(est[3]),
        "power_across_psf_err": float(se[3]),
    }
