"""Multi-exposure dithered MegaCam coadd PSF propagation & stacking utilities.

Propagates single-exposure physical PSFs (`GriddedPsfField` / `PhysicalPsfField`)
through realistic 4–6 exposure CFHT/UNIONS MegaCam dithered coadd stacking:

1. `MegaCamDitherPattern` models realistic 4–6 exposure dither offsets and
   inter-CCD chip gaps (`~13"` between MegaCam CCDs) so sky positions near
   dithered CCD edges experience realistic `N_exp` coverage jumps (e.g., 5 -> 4
   or 5 -> 3 exposures).
2. `stack_coadd_psf_stamps` performs inverse-variance weighted Lanczos3
   subpixel resampling and stacking onto the common coadd pixel grid.
3. `evaluate_coadd_psf_step_residuals` quantifies coadd PSF size/ellipticity
   recovery in continuous interior vs CCD-edge coverage-jump zones and evaluates
   the exact PSF-induced B-mode / additive-shear contribution from sharp
   coadd-boundary PSF discontinuities.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "MegaCamDitherPattern",
    "CoaddPsfSummary",
    "build_default_megacam_dither",
    "coadd_coverage_mask",
    "stack_coadd_psf_stamps",
    "stack_coadd_galaxy_stamps",
]


@dataclass(frozen=True)
class MegaCamDitherPattern:
    """Dithered multi-exposure MegaCam pointing geometry with inter-CCD chip gaps."""

    # Dither offsets [arcsec] relative to tile centre for each exposure: shape (n_exp, 2)
    offsets_arcsec: tuple[tuple[float, float], ...]
    # Relative inverse-variance weights per exposure (e.g. 1 / (sigma_sky^2 * T_psf))
    exp_weights: tuple[float, ...]
    # MegaCam CCD physical span [arcsec] (2048 x 4612 px at 0.187"/px -> 383" x 862")
    ccd_width_arcsec: float = 383.0
    ccd_height_arcsec: float = 862.4
    # Inter-CCD gap width [arcsec] (~70 px small gap, ~425 px large gap between rows)
    gap_x_arcsec: float = 13.1
    gap_y_arcsec: float = 13.1

    @property
    def n_exp(self) -> int:
        return len(self.offsets_arcsec)


@dataclass(frozen=True)
class CoaddPsfSummary:
    """Moments and coverage metadata for a stacked multi-exposure coadd PSF."""

    n_exp_eff: int
    coverage_mask: tuple[bool, ...]
    t_coadd_arcsec2: float
    e1_coadd: float
    e2_coadd: float
    t_linear_avg_arcsec2: float
    e1_linear_avg: float
    e2_linear_avg: float


def build_default_megacam_dither(
    n_exp: int = 5,
    *,
    exp_weights: np.ndarray | None = None,
) -> MegaCamDitherPattern:
    """Construct a realistic UNIONS/CFIS MegaCam 4–6 exposure dither pattern.

    CFIS/UNIONS uses large (~30"–150") dithers across 4–6 exposures to bridge
    both the 13" inter-CCD gaps and the wider CCD-row gaps.
    """
    base_offsets = [
        (0.0, 0.0),
        (35.0, 25.0),
        (-40.0, 55.0),
        (75.0, -35.0),
        (-65.0, -50.0),
        (20.0, 95.0),
    ]
    if n_exp < 1 or n_exp > len(base_offsets):
        raise ValueError(f"n_exp must be in [1, {len(base_offsets)}], got {n_exp}")
    offsets = tuple(base_offsets[: int(n_exp)])
    if exp_weights is None:
        w = tuple(1.0 / n_exp for _ in range(n_exp))
    else:
        wa = np.asarray(exp_weights, dtype=np.float64)
        if len(wa) != n_exp or np.any(wa <= 0.0):
            raise ValueError("exp_weights must have length n_exp and all positive entries")
        wa = wa / float(np.sum(wa))
        w = tuple(float(v) for v in wa)
    return MegaCamDitherPattern(offsets_arcsec=offsets, exp_weights=w)


def coadd_coverage_mask(
    u_arcsec: np.ndarray,
    v_arcsec: np.ndarray,
    pattern: MegaCamDitherPattern,
) -> np.ndarray:
    """Return boolean coverage array `(N_pos, n_exp)` indicating which exposures cover `(u, v)`.

    A position falls in a chip gap on exposure `k` if its modulo position in the
    periodic CCD+gap lattice lies inside `[ccd_width, ccd_width + gap_x)` or
    `[ccd_height, ccd_height + gap_y)`.
    """
    u = np.asarray(u_arcsec, dtype=np.float64)
    v = np.asarray(v_arcsec, dtype=np.float64)
    px = float(pattern.ccd_width_arcsec) + float(pattern.gap_x_arcsec)
    py = float(pattern.ccd_height_arcsec) + float(pattern.gap_y_arcsec)
    cov = np.empty((len(u), pattern.n_exp), dtype=bool)
    for k, (du, dv) in enumerate(pattern.offsets_arcsec):
        ux = np.mod(u + du, px)
        vy = np.mod(v + dv, py)
        cov[:, k] = (ux < float(pattern.ccd_width_arcsec)) & (vy < float(pattern.ccd_height_arcsec))
    return cov


def _shift_stamp_lanczos3(
    stamp: np.ndarray,
    dx_px: float,
    dy_px: float,
    *,
    pixel_scale: float = 0.187,
) -> np.ndarray:
    """Resample a postage stamp by subpixel shift `(dx_px, dy_px)` using Lanczos-3 (SWarp-like)."""
    if abs(dx_px) < 1e-9 and abs(dy_px) < 1e-9:
        return np.asarray(stamp, dtype=np.float64).copy()
    import galsim

    arr = np.ascontiguousarray(stamp, dtype=np.float64)
    ny, nx = arr.shape
    obj = galsim.InterpolatedImage(
        galsim.Image(arr, scale=float(pixel_scale)),
        normalization="flux",
        x_interpolant=galsim.Lanczos(3),
    ).shift(float(dx_px) * float(pixel_scale), float(dy_px) * float(pixel_scale))
    return obj.drawImage(nx=nx, ny=ny, scale=float(pixel_scale), method="no_pixel").array.astype(np.float64)


def stack_coadd_psf_stamps(
    stamps: list[np.ndarray] | np.ndarray,
    weights: np.ndarray,
    *,
    coverage: np.ndarray | None = None,
    subpix_shifts_px: np.ndarray | None = None,
    pixel_scale: float = 0.187,
) -> np.ndarray:
    """Stack single-exposure PSF stamps into a unit-sum coadd PSF stamp via Lanczos-3 resampling.

    Parameters
    ----------
    stamps : sequence or array of shape `(n_exp, ny, nx)`
        Single-exposure unit-sum PSF stamps.
    weights : array of shape `(n_exp,)`
        Inverse-variance exposure weights.
    coverage : optional boolean array of shape `(n_exp,)`
        Which exposures cover the sky position (defaults to all True).
    subpix_shifts_px : optional array of shape `(n_exp, 2)`
        Subpixel dither offsets `(dx_px, dy_px)` resampled back onto the common coadd grid.
    """
    st_arr = np.asarray(stamps, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    n_exp = st_arr.shape[0]
    cov = np.ones(n_exp, dtype=bool) if coverage is None else np.asarray(coverage, dtype=bool)
    if not np.any(cov):
        raise ValueError("At least one exposure must cover the position")

    w_eff = np.where(cov, w, 0.0)
    w_sum = float(np.sum(w_eff))
    if w_sum <= 0.0:
        raise ValueError("Effective exposure weight sum must be > 0")
    w_eff = w_eff / w_sum

    coadd = np.zeros(st_arr.shape[1:], dtype=np.float64)
    for k in range(n_exp):
        if not cov[k]:
            continue
        sk = st_arr[k]
        if subpix_shifts_px is not None:
            dx, dy = float(subpix_shifts_px[k, 0]), float(subpix_shifts_px[k, 1])
            # Shift forward by (dx, dy) during exposure, then resample back by (-dx, -dy)
            # (Caller passes net residual resampling shift; pass 0 for exact registration or
            # pass forward-then-back in stamp generation.)
            sk = _shift_stamp_lanczos3(sk, dx, dy, pixel_scale=pixel_scale)
        coadd += w_eff[k] * sk

    tot = float(coadd.sum())
    return coadd / tot if tot > 0.0 else coadd


def stack_coadd_galaxy_stamps(
    exp_stamps: list[np.ndarray] | np.ndarray,
    weights: np.ndarray,
    *,
    coverage: np.ndarray | None = None,
    resample_shifts_px: np.ndarray | None = None,
    pixel_scale: float = 0.187,
) -> np.ndarray:
    """Stack single-exposure noisy galaxy stamps with inverse-variance weights & Lanczos-3 resampling.

    Preserves flux scaling (weighted average with normalized weights summing to 1).
    """
    st_arr = np.asarray(exp_stamps, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    n_exp = st_arr.shape[0]
    cov = np.ones(n_exp, dtype=bool) if coverage is None else np.asarray(coverage, dtype=bool)
    if not np.any(cov):
        raise ValueError("At least one exposure must cover the position")

    w_eff = np.where(cov, w, 0.0)
    w_eff = w_eff / float(np.sum(w_eff))

    coadd = np.zeros(st_arr.shape[1:], dtype=np.float64)
    for k in range(n_exp):
        if not cov[k]:
            continue
        sk = st_arr[k]
        if resample_shifts_px is not None:
            sk = _shift_stamp_lanczos3(
                sk,
                float(resample_shifts_px[k, 0]),
                float(resample_shifts_px[k, 1]),
                pixel_scale=pixel_scale,
            )
        coadd += w_eff[k] * sk
    return coadd
