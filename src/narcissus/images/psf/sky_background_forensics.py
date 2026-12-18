"""SExtractor sky-background oversubtraction, lens-halo sky moat & shear-response forensics.

Resolves two coupled UNIONS MegaCam shear-systematics questions:
1. High-precision 90-deg CRN `dm / d(bkg/sigma)` closure for decoupled `gs_0.4_smooth`
   vs `mcal_0.707` (with/without smooth weights, decomposed into `R_gamma` and `R_sel`),
   plus local radial sky-gradient (`db/dr`) and quadrupole-curvature (`d^2 b / dr^2`)
   additive shear sensitivity.
2. Direct real-sky empty-pixel measurement of global blank-sky residuals (coadd vs
   128-px clipped-median blank-sky mesh) and lens-centric radial sky-background moats
   `<b_res(R)> / sigma_sky` around `frostz` `L1-L5` lenses, bright galaxies, and matched
   random controls, propagated into strictly mock 5-bin 3x2pt Fisher `(S_8, Omega_m)`
   and `X_lens` shifts.

SIGN CONVENTION (explicitly matching `sextractor-background-over-subtracts-three-times-the-mesh`):
- `delta_b_img_sigma`: residual sky pedestal LEFT IN the background-subtracted image,
  in units of the per-pixel sky noise `sigma_sky` (i.e. a constant `+delta_b_img_sigma * sigma_sky`
  added to every stamp pixel).
- `delta_b_model_sigma = -delta_b_img_sigma`: background-model over-subtraction error.
  A background model that over-subtracts by `+0.022` to `+0.040 sigma` leaves a NEGATIVE
  residual pedestal `delta_b_img_sigma = -0.022` to `-0.040 sigma` under galaxies.
- Therefore `dm / d(delta_b_img / sigma) > 0` (e.g. `+0.079 / sigma` for `genshear`)
  implies that sky over-subtraction (`delta_b_model > 0`, `delta_b_img < 0`) LOWERS `m`,
  LOWERS `n_eff`, and RAISES mean response `R`.

HARD BLINDING WALL:
- Strictly injected-mock Balrog calibration (Euclid DR1 Wide North morphology, zero Q1),
  strictly empty-sky pixels outside source masks (NEVER touching real UNIONS galaxy
  ellipticities or real shear), and strictly mock 5-bin 3x2pt Fisher forecasts.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping, Sequence

import numpy as np
from scipy import ndimage

__all__ = [
    "SIGN_CONVENTION_NOTE",
    "BlankSkyMeshResult",
    "FisherShiftSummary",
    "GradientCurvatureResponse",
    "PedestalSlopeSummary",
    "RadialMoatDerivatives",
    "RadialSkyProfile",
    "build_uberseg_noise_replaced_stamp",
    "compute_fisher_bias",
    "compute_lower_tail_sky_sigma",
    "estimate_blank_sky_mesh",
    "make_sky_perturbation_stamp",
    "measure_radial_empty_sky_profile",
    "propagate_global_sky_offset_to_tomo_dm",
    "propagate_radial_moat_to_gammat_and_xlens",
    "radial_moat_derivatives",
    "summarize_gradient_curvature_response",
    "summarize_paired_pedestal_slope",
]

SIGN_CONVENTION_NOTE = (
    "delta_b_img_sigma > 0 means positive residual sky left in the subtracted image "
    "(under-subtraction); background model over-subtraction by +delta_b_model_sigma > 0 "
    "corresponds to delta_b_img_sigma = -delta_b_model_sigma < 0."
)


@dataclass(frozen=True)
class PedestalSlopeSummary:
    """Paired 90-deg CRN tile-jackknife sky-pedestal sensitivity summary."""

    levels_sigma: tuple[float, ...]
    m_by_level: tuple[float, ...]
    dm_vs_zero: tuple[float, ...]
    dm_vs_zero_err: tuple[float, ...]
    r_tot_by_level: tuple[float, ...]
    r_gamma_by_level: tuple[float, ...]
    r_sel_by_level: tuple[float, ...]
    n_eff_by_level: tuple[float, ...]
    dm_db_slope: float
    dm_db_slope_err: float
    d2m_db2_curv: float
    d2m_db2_curv_err: float
    dln_neff_db: float
    dln_neff_db_err: float
    dln_rtot_db: float
    dln_rtot_db_err: float
    dln_rgamma_db: float
    dln_rgamma_db_err: float
    drsel_db: float
    drsel_db_err: float
    n_tiles: int


@dataclass(frozen=True)
class GradientCurvatureResponse:
    """Paired tile-jackknife response to local sky gradient & quadrupole/isotropic curvature."""

    dgt_dcq: float
    dgt_dcq_err: float
    dm_dcq: float
    dm_dcq_err: float
    dgt_dgx2: float
    dgt_dgx2_err: float
    dgt_dgx_linear: float
    dgt_dgx_linear_err: float
    dm_dgx2: float
    dm_dgx2_err: float
    dgt_dciso: float
    dgt_dciso_err: float
    dm_dciso: float
    dm_dciso_err: float
    n_tiles: int


@dataclass(frozen=True)
class BlankSkyMeshResult:
    """128-px clipped-median blank-sky mesh and global coadd residual statistics."""

    mesh_bg: np.ndarray
    global_blank_median: float
    global_blank_mean: float
    lower_tail_sigma: float
    blank_fraction: float
    mesh_rms_sigma: float


@dataclass(frozen=True)
class RadialSkyProfile:
    """Stacked radial empty-sky residual profile around foreground objects or randoms."""

    r_edges_arcsec: np.ndarray
    r_mid_arcsec: np.ndarray
    mean_b_sigma: np.ndarray
    err_b_sigma: np.ndarray
    n_pixels: np.ndarray
    n_objects: int


@dataclass(frozen=True)
class RadialMoatDerivatives:
    """Local radial derivatives of a stacked sky moat profile `b_res(R) / sigma_sky`."""

    r_arcsec: np.ndarray
    b_sigma: np.ndarray
    db_dr_sigma_per_arcsec: np.ndarray
    d2b_dr2_sigma_per_arcsec2: np.ndarray
    quad_curv_cq_sigma_per_arcsec2: np.ndarray
    iso_curv_ciso_sigma_per_arcsec2: np.ndarray


@dataclass(frozen=True)
class FisherShiftSummary:
    """Strictly mock 5-bin 3x2pt Fisher `(S_8, Omega_m)` parameter bias summary."""

    delta_s8: float
    sigma_s8: float
    delta_s8_over_sigma: float
    delta_om: float
    sigma_om: float
    delta_om_over_sigma: float
    delta_chi2: float


def compute_lower_tail_sky_sigma(pixels: np.ndarray) -> tuple[float, float]:
    """Estimate blank-sky median and lower-tail per-pixel RMS `sigma_sky`.

    Uses the negative half of the distribution (median minus 15.8655th percentile)
    to remain unbiased by faint undetected positive source wings, matching the
    `tail2` convention of `real-mesh-sits-a-poisson-median-below-the-sky`.
    """
    vals = np.asarray(pixels, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size < 16:
        raise ValueError(f"Need at least 16 finite blank pixels, got {vals.size}")
    med = float(np.median(vals))
    q16 = float(np.percentile(vals, 15.865525393145708))
    sig_lower = med - q16
    if sig_lower <= 0.0:
        mad = float(np.median(np.abs(vals - med)))
        sig_lower = 1.482602218505602 * mad
    if sig_lower <= 0.0:
        sig_lower = float(np.std(vals))
    return med, max(sig_lower, 1e-12)


def make_sky_perturbation_stamp(
    nx: int,
    ny: int,
    sigma_sky: float,
    *,
    pedestal_sigma: float = 0.0,
    grad_x_sigma_per_arcsec: float = 0.0,
    quad_e1_sigma_per_arcsec2: float = 0.0,
    iso_curv_sigma_per_arcsec2: float = 0.0,
    pixel_scale: float = 0.18577,
) -> np.ndarray:
    """Build a deterministic 2D sky perturbation stamp in image flux units.

    Coordinates `(x, y)` are in arcseconds relative to the stamp center:
    - `pedestal_sigma`: uniform sky residual `delta_b_img * sigma_sky`
    - `grad_x_sigma_per_arcsec`: linear radial ramp `g_x * x * sigma_sky`
    - `quad_e1_sigma_per_arcsec2`: quadrupole curvature `c_Q * (x^2 - y^2) * sigma_sky`
      (around a foreground lens along the `x`-axis, a radial moat `b(r)` has
       `c_Q(R) = 0.25 * [b''(R) - b'(R)/R]`, coupling directly to `e_1` / `-gamma_t`)
    - `iso_curv_sigma_per_arcsec2`: isotropic curvature `c_iso * (x^2 + y^2) * sigma_sky`
      (where `c_iso(R) = 0.25 * [b''(R) + b'(R)/R]`)
    """
    yy, xx = np.mgrid[0:ny, 0:nx]
    x_arc = (xx.astype(np.float64) - 0.5 * (nx - 1)) * float(pixel_scale)
    y_arc = (yy.astype(np.float64) - 0.5 * (ny - 1)) * float(pixel_scale)
    pert = (
        float(pedestal_sigma)
        + float(grad_x_sigma_per_arcsec) * x_arc
        + float(quad_e1_sigma_per_arcsec2) * (x_arc * x_arc - y_arc * y_arc)
        + float(iso_curv_sigma_per_arcsec2) * (x_arc * x_arc + y_arc * y_arc)
    )
    return (pert * float(sigma_sky)).astype(np.float64)


def build_uberseg_noise_replaced_stamp(
    cut_sub: np.ndarray,
    sigma_sky: float,
    rng: np.random.Generator,
    *,
    detect_sigma: float = 3.5,
    smooth_sigma: float = 1.5,
    min_area: int = 5,
    central_radius: float = 3.5,
    dilate_px: int = 1,
) -> tuple[np.ndarray, bool]:
    """Zero-oracle post-injection uberseg neighbor masking with Gaussian noise replacement.

    Replaces non-central detected neighbor segments (and pixels closer to a neighbor
    than to the center) with i.i.d. `N(0, sigma_sky^2)` draws, matching our Wave 8 /
    Burst 22 production `genshear` + `metacal` Balrog recipe.
    """
    img = np.asarray(cut_sub, dtype=np.float64)
    ny, nx = img.shape
    cy, cx = 0.5 * (ny - 1), 0.5 * (nx - 1)
    sm = ndimage.gaussian_filter(img, sigma=float(smooth_sigma))
    sm_sig = float(sigma_sky) / (2.0 * math.sqrt(math.pi) * float(smooth_sigma))
    det = sm > (float(detect_sigma) * sm_sig)
    labeled, n_lab = ndimage.label(det, structure=np.ones((3, 3), dtype=int))
    if n_lab == 0:
        return img.astype(np.float32), False

    yy, xx = np.mgrid[0:ny, 0:nx]
    r2_cen = (xx - cx) ** 2 + (yy - cy) ** 2
    keep_nb = np.zeros((ny, nx), dtype=bool)
    has_nb = False
    for lab in range(1, n_lab + 1):
        m = labeled == lab
        if int(np.sum(m)) < int(min_area):
            continue
        if float(np.min(r2_cen[m])) <= float(central_radius) ** 2:
            continue
        keep_nb |= m
        has_nb = True

    if not has_nb:
        return img.astype(np.float32), False

    if int(dilate_px) > 0:
        keep_nb = ndimage.binary_dilation(keep_nb, iterations=int(dilate_px))

    # Voronoi-like uberseg: mask pixels closer to neighbor segment than to central core
    dist_nb = ndimage.distance_transform_edt(~keep_nb)
    dist_cen = np.sqrt(r2_cen)
    nb_mask = keep_nb | (dist_nb < dist_cen)
    out = img.copy()
    n_mask = int(np.sum(nb_mask))
    if n_mask > 0:
        out[nb_mask] = rng.normal(0.0, float(sigma_sky), size=n_mask)
    return out.astype(np.float32), True


def _jk_mean_and_err(values: np.ndarray) -> tuple[float, float]:
    """Leave-one-out jackknife mean and standard error across tiles."""
    arr = np.asarray(values, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    n = fin.size
    if n == 0:
        return float("nan"), float("nan")
    mean = float(np.mean(fin))
    if n == 1:
        return mean, 0.0
    var = ((n - 1.0) / n) * float(np.sum((fin - mean) ** 2))
    return mean, math.sqrt(max(var, 0.0))


def summarize_paired_pedestal_slope(
    m_jk: np.ndarray,
    r_tot_jk: np.ndarray,
    r_gamma_jk: np.ndarray,
    r_sel_jk: np.ndarray,
    n_eff_jk: np.ndarray,
    levels_sigma: Sequence[float] | np.ndarray,
) -> PedestalSlopeSummary:
    """Fit linear slope `dm / d(delta_b_img / sigma)` and curvature with tile jackknife.

    Parameters
    ----------
    m_jk, r_tot_jk, r_gamma_jk, r_sel_jk, n_eff_jk:
        Arrays of shape `(n_tiles, n_levels)` containing leave-one-tile-out jackknife
        estimates (i.e. entry `[t, k]` is the estimate computed excluding tile `t` at
        sky-pedestal level `levels_sigma[k]`).
    levels_sigma:
        Sequence of `n_levels` uniform image sky pedestals `delta_b_img / sigma_sky`
        (must include `0.0`).
    """
    x = np.asarray(levels_sigma, dtype=np.float64)
    m_jk = np.asarray(m_jk, dtype=np.float64)
    r_tot_jk = np.asarray(r_tot_jk, dtype=np.float64)
    r_gamma_jk = np.asarray(r_gamma_jk, dtype=np.float64)
    r_sel_jk = np.asarray(r_sel_jk, dtype=np.float64)
    n_eff_jk = np.asarray(n_eff_jk, dtype=np.float64)

    n_tiles, n_levels = m_jk.shape
    if x.size != n_levels or n_levels < 3:
        raise ValueError(f"Expected >= 3 levels matching m_jk shape, got {x.size} vs {n_levels}")
    zero_matches = np.where(np.isclose(x, 0.0, atol=1e-12))[0]
    if zero_matches.size == 0:
        raise ValueError("levels_sigma must contain 0.0 as the fiducial reference level")
    i0 = int(zero_matches[0])

    # Paired differences vs fiducial delta_b = 0.0 on each JK resample
    dm_jk = m_jk - m_jk[:, [i0]]

    # Linear fit y = a + b*x and quadratic fit y = a + b*x + 0.5*c*x^2 on each JK resample
    design_lin = np.column_stack([np.ones(n_levels), x])
    pinv_lin = np.linalg.pinv(design_lin)
    design_quad = np.column_stack([np.ones(n_levels), x, 0.5 * x * x])
    pinv_quad = np.linalg.pinv(design_quad)

    slopes_m = np.empty(n_tiles, dtype=np.float64)
    curvs_m = np.empty(n_tiles, dtype=np.float64)
    slopes_ln_neff = np.empty(n_tiles, dtype=np.float64)
    slopes_ln_rtot = np.empty(n_tiles, dtype=np.float64)
    slopes_ln_rgamma = np.empty(n_tiles, dtype=np.float64)
    slopes_rsel = np.empty(n_tiles, dtype=np.float64)

    for t in range(n_tiles):
        slopes_m[t] = float((pinv_lin @ dm_jk[t])[1])
        curvs_m[t] = float((pinv_quad @ dm_jk[t])[2])
        slopes_ln_neff[t] = float((pinv_lin @ np.log(np.maximum(n_eff_jk[t], 1e-12)))[1])
        slopes_ln_rtot[t] = float((pinv_lin @ np.log(np.maximum(r_tot_jk[t], 1e-12)))[1])
        slopes_ln_rgamma[t] = float((pinv_lin @ np.log(np.maximum(r_gamma_jk[t], 1e-12)))[1])
        slopes_rsel[t] = float((pinv_lin @ r_sel_jk[t])[1])

    dm_means = []
    dm_errs = []
    for k in range(n_levels):
        mu, err = _jk_mean_and_err(dm_jk[:, k])
        dm_means.append(mu)
        dm_errs.append(err)

    s_m, s_m_err = _jk_mean_and_err(slopes_m)
    c_m, c_m_err = _jk_mean_and_err(curvs_m)
    s_n, s_n_err = _jk_mean_and_err(slopes_ln_neff)
    s_rt, s_rt_err = _jk_mean_and_err(slopes_ln_rtot)
    s_rg, s_rg_err = _jk_mean_and_err(slopes_ln_rgamma)
    s_rs, s_rs_err = _jk_mean_and_err(slopes_rsel)

    return PedestalSlopeSummary(
        levels_sigma=tuple(float(v) for v in x),
        m_by_level=tuple(float(np.mean(m_jk[:, k])) for k in range(n_levels)),
        dm_vs_zero=tuple(dm_means),
        dm_vs_zero_err=tuple(dm_errs),
        r_tot_by_level=tuple(float(np.mean(r_tot_jk[:, k])) for k in range(n_levels)),
        r_gamma_by_level=tuple(float(np.mean(r_gamma_jk[:, k])) for k in range(n_levels)),
        r_sel_by_level=tuple(float(np.mean(r_sel_jk[:, k])) for k in range(n_levels)),
        n_eff_by_level=tuple(float(np.mean(n_eff_jk[:, k])) for k in range(n_levels)),
        dm_db_slope=s_m,
        dm_db_slope_err=s_m_err,
        d2m_db2_curv=c_m,
        d2m_db2_curv_err=c_m_err,
        dln_neff_db=s_n,
        dln_neff_db_err=s_n_err,
        dln_rtot_db=s_rt,
        dln_rtot_db_err=s_rt_err,
        dln_rgamma_db=s_rg,
        dln_rgamma_db_err=s_rg_err,
        drsel_db=s_rs,
        drsel_db_err=s_rs_err,
        n_tiles=n_tiles,
    )


def summarize_gradient_curvature_response(
    *,
    gt_zero_jk: np.ndarray,
    m_zero_jk: np.ndarray,
    gt_grad_pos_jk: np.ndarray,
    gt_grad_neg_jk: np.ndarray,
    m_grad_pos_jk: np.ndarray,
    m_grad_neg_jk: np.ndarray,
    grad_amp: float,
    gt_quad_pos_jk: np.ndarray,
    gt_quad_neg_jk: np.ndarray,
    m_quad_pos_jk: np.ndarray,
    m_quad_neg_jk: np.ndarray,
    quad_amp: float,
    gt_iso_pos_jk: np.ndarray,
    gt_iso_neg_jk: np.ndarray,
    m_iso_pos_jk: np.ndarray,
    m_iso_neg_jk: np.ndarray,
    iso_amp: float,
) -> GradientCurvatureResponse:
    """Summarize paired `±` sky-gradient and curvature shear/m-bias responses.

    Note on sign: for a foreground lens along the `+x` axis, tangential shear is
    `gamma_t = -e_1 / R`. Passing `gt_*_jk = -c1_*_jk` directly yields tangential
    shear responses `d(gamma_t)/d(c_Q)` and `d(gamma_t)/d(g_x^2)`.
    """
    n_tiles = int(np.asarray(gt_zero_jk).size)
    # Odd linear response to quadrupole curvature: (pos - neg) / (2 * amp)
    dgt_dcq, dgt_dcq_err = _jk_mean_and_err((gt_quad_pos_jk - gt_quad_neg_jk) / (2.0 * quad_amp))
    dm_dcq, dm_dcq_err = _jk_mean_and_err((m_quad_pos_jk - m_quad_neg_jk) / (2.0 * quad_amp))
    # Linear (null by symmetry) and quadratic responses to sky gradient g_x
    dgt_dgx_lin, dgt_dgx_lin_err = _jk_mean_and_err((gt_grad_pos_jk - gt_grad_neg_jk) / (2.0 * grad_amp))
    dgt_dgx2, dgt_dgx2_err = _jk_mean_and_err(
        (0.5 * (gt_grad_pos_jk + gt_grad_neg_jk) - gt_zero_jk) / (grad_amp * grad_amp)
    )
    dm_dgx2, dm_dgx2_err = _jk_mean_and_err(
        (0.5 * (m_grad_pos_jk + m_grad_neg_jk) - m_zero_jk) / (grad_amp * grad_amp)
    )
    # Linear responses to isotropic curvature c_iso
    dgt_dciso, dgt_dciso_err = _jk_mean_and_err((gt_iso_pos_jk - gt_iso_neg_jk) / (2.0 * iso_amp))
    dm_dciso, dm_dciso_err = _jk_mean_and_err((m_iso_pos_jk - m_iso_neg_jk) / (2.0 * iso_amp))

    return GradientCurvatureResponse(
        dgt_dcq=dgt_dcq,
        dgt_dcq_err=dgt_dcq_err,
        dm_dcq=dm_dcq,
        dm_dcq_err=dm_dcq_err,
        dgt_dgx2=dgt_dgx2,
        dgt_dgx2_err=dgt_dgx2_err,
        dgt_dgx_linear=dgt_dgx_lin,
        dgt_dgx_linear_err=dgt_dgx_lin_err,
        dm_dgx2=dm_dgx2,
        dm_dgx2_err=dm_dgx2_err,
        dgt_dciso=dgt_dciso,
        dgt_dciso_err=dgt_dciso_err,
        dm_dciso=dm_dciso,
        dm_dciso_err=dm_dciso_err,
        n_tiles=n_tiles,
    )


def estimate_blank_sky_mesh(
    image: np.ndarray,
    empty_mask: np.ndarray,
    *,
    cell_size: int = 128,
    clip_sigma: float = 3.0,
    min_blank_per_cell: int = 32,
) -> BlankSkyMeshResult:
    """Build a 128-px clipped-median blank-sky mesh on strictly empty-sky pixels.

    Matches the blank-sky mesh definition of `genshear`'s real-data path
    (`real-mesh-sits-a-poisson-median-below-the-sky`).
    """
    img = np.asarray(image, dtype=np.float64)
    mask = np.asarray(empty_mask, dtype=bool) & np.isfinite(img)
    ny, nx = img.shape
    blank_vals = img[mask]
    global_med, sig_lower = compute_lower_tail_sky_sigma(blank_vals)
    clipped_global = blank_vals[np.abs(blank_vals - global_med) <= float(clip_sigma) * sig_lower]
    global_mean = float(np.mean(clipped_global)) if clipped_global.size > 0 else global_med

    nc_y = max(1, (ny + int(cell_size) - 1) // int(cell_size))
    nc_x = max(1, (nx + int(cell_size) - 1) // int(cell_size))
    grid = np.full((nc_y, nc_x), np.nan, dtype=np.float64)

    for iy in range(nc_y):
        y0 = iy * int(cell_size)
        y1 = min(ny, y0 + int(cell_size))
        for ix in range(nc_x):
            x0 = ix * int(cell_size)
            x1 = min(nx, x0 + int(cell_size))
            m_cell = mask[y0:y1, x0:x1]
            if int(np.sum(m_cell)) < int(min_blank_per_cell):
                continue
            vals = img[y0:y1, x0:x1][m_cell]
            med = float(np.median(vals))
            keep = np.abs(vals - med) <= float(clip_sigma) * sig_lower
            grid[iy, ix] = float(np.median(vals[keep])) if np.any(keep) else med

    # Fill sparse cells by nearest valid cell (or global median)
    valid = np.isfinite(grid)
    if not np.any(valid):
        grid[:, :] = global_med
    elif not np.all(valid):
        _, nearest_idx = ndimage.distance_transform_edt(~valid, return_indices=True)
        grid = grid[nearest_idx[0], nearest_idx[1]]

    # Bilinear interpolation to full image coordinates
    yc = (np.arange(ny, dtype=np.float64) + 0.5) / float(cell_size) - 0.5
    xc = (np.arange(nx, dtype=np.float64) + 0.5) / float(cell_size) - 0.5
    yc = np.clip(yc, 0.0, max(nc_y - 1, 0))
    xc = np.clip(xc, 0.0, max(nc_x - 1, 0))
    mesh_bg = ndimage.map_coordinates(
        grid,
        np.meshgrid(yc, xc, indexing="ij"),
        order=1,
        mode="nearest",
    )
    mesh_rms_sigma = float(np.std(grid) / sig_lower) if grid.size > 1 else 0.0
    return BlankSkyMeshResult(
        mesh_bg=mesh_bg,
        global_blank_median=global_med,
        global_blank_mean=global_mean,
        lower_tail_sigma=sig_lower,
        blank_fraction=float(np.mean(mask)),
        mesh_rms_sigma=mesh_rms_sigma,
    )


def measure_radial_empty_sky_profile(
    residual_sigma: np.ndarray,
    empty_mask: np.ndarray,
    x_cen: np.ndarray,
    y_cen: np.ndarray,
    r_edges_arcsec: Sequence[float] | np.ndarray,
    *,
    pixel_scale: float = 0.18577,
    clip_sigma: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Accumulate pixel-weighted radial empty-sky sums around `(x_cen, y_cen)`.

    Strictly reads pixels where `empty_mask == True` and `|residual_sigma| <= clip_sigma`.
    Returns `(sum_b, sum_b2, n_pix)` of shape `(n_bins,)` so multiple tiles can be
    combined cleanly with exact leave-one-tile-out jackknife uncertainties.
    """
    res = np.asarray(residual_sigma, dtype=np.float64)
    mask = np.asarray(empty_mask, dtype=bool) & np.isfinite(res) & (np.abs(res) <= float(clip_sigma))
    ny, nx = res.shape
    edges_arc = np.asarray(r_edges_arcsec, dtype=np.float64)
    edges_px = edges_arc / float(pixel_scale)
    r_max_px = int(math.ceil(float(edges_px[-1])))
    n_bins = edges_px.size - 1

    sum_b = np.zeros(n_bins, dtype=np.float64)
    sum_b2 = np.zeros(n_bins, dtype=np.float64)
    n_pix = np.zeros(n_bins, dtype=np.int64)

    xs = np.asarray(x_cen, dtype=np.float64)
    ys = np.asarray(y_cen, dtype=np.float64)
    for x0, y0 in zip(xs, ys):
        ix0 = max(0, int(math.floor(x0)) - r_max_px)
        ix1 = min(nx, int(math.ceil(x0)) + r_max_px + 1)
        iy0 = max(0, int(math.floor(y0)) - r_max_px)
        iy1 = min(ny, int(math.ceil(y0)) + r_max_px + 1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        sub_m = mask[iy0:iy1, ix0:ix1]
        if not np.any(sub_m):
            continue
        yy, xx = np.mgrid[iy0:iy1, ix0:ix1]
        rr = np.hypot(xx[sub_m] - x0, yy[sub_m] - y0)
        vals = res[iy0:iy1, ix0:ix1][sub_m]
        bidx = np.searchsorted(edges_px, rr, side="right") - 1
        in_range = (bidx >= 0) & (bidx < n_bins)
        if not np.any(in_range):
            continue
        bidx = bidx[in_range]
        vals = vals[in_range]
        sum_b += np.bincount(bidx, weights=vals, minlength=n_bins)
        sum_b2 += np.bincount(bidx, weights=vals * vals, minlength=n_bins)
        n_pix += np.bincount(bidx, minlength=n_bins).astype(np.int64)

    return sum_b, sum_b2, n_pix


def radial_moat_derivatives(
    r_arcsec: np.ndarray,
    b_sigma: np.ndarray,
) -> RadialMoatDerivatives:
    """Compute radial slope `b'(R)` and curvature `b''(R)`, `c_Q(R)`, `c_iso(R)`.

    For a circularly symmetric radial sky moat `b(r)` around a lens at `(0, 0)`,
    expanding around `(R, 0)` gives:
      `b(R+dx, dy) = b(R) + b'(R) dx + 0.5 b''(R) dx^2 + 0.5 (b'(R)/R) dy^2`
                   `= b(R) + b'(R) dx + c_iso(R) (dx^2 + dy^2) + c_Q(R) (dx^2 - dy^2)`
    with `c_Q(R) = 0.25 * [b''(R) - b'(R)/R]` and `c_iso(R) = 0.25 * [b''(R) + b'(R)/R]`.
    """
    r = np.asarray(r_arcsec, dtype=np.float64)
    b = np.asarray(b_sigma, dtype=np.float64)
    if r.size < 3:
        raise ValueError("Need at least 3 radial points to compute second derivatives")
    db_dr = np.gradient(b, r, edge_order=2)
    d2b_dr2 = np.gradient(db_dr, r, edge_order=2)
    cq = 0.25 * (d2b_dr2 - db_dr / np.maximum(r, 1e-6))
    ciso = 0.25 * (d2b_dr2 + db_dr / np.maximum(r, 1e-6))
    return RadialMoatDerivatives(
        r_arcsec=r,
        b_sigma=b,
        db_dr_sigma_per_arcsec=db_dr,
        d2b_dr2_sigma_per_arcsec2=d2b_dr2,
        quad_curv_cq_sigma_per_arcsec2=cq,
        iso_curv_ciso_sigma_per_arcsec2=ciso,
    )


def propagate_global_sky_offset_to_tomo_dm(
    dm_db_by_bin: Mapping[str, float],
    dm_db_err_by_bin: Mapping[str, float],
    delta_b_model_sigma: float,
    delta_b_model_err_sigma: float = 0.0,
) -> dict[str, tuple[float, float]]:
    """Propagate global background-model over-subtraction into tomographic `Delta m(S1-S4)`.

    Explicit sign convention: model over-subtraction `+delta_b_model_sigma > 0` leaves
    residual image sky `delta_b_img_sigma = -delta_b_model_sigma < 0`, so
    `Delta m = (dm / d delta_b_img) * (-delta_b_model_sigma)`.
    """
    delta_b_img = -float(delta_b_model_sigma)
    out: dict[str, tuple[float, float]] = {}
    for bname, slope in dm_db_by_bin.items():
        s = float(slope)
        se = float(dm_db_err_by_bin.get(bname, 0.0))
        dm = s * delta_b_img
        err = math.hypot(se * abs(delta_b_img), abs(s) * float(delta_b_model_err_sigma))
        out[str(bname)] = (dm, err)
    return out


def propagate_radial_moat_to_gammat_and_xlens(
    theta_arcmin: np.ndarray,
    chi_lens_mpc_h: float,
    moat_r_arcsec: np.ndarray,
    moat_b_sigma: np.ndarray,
    *,
    dm_db_slope: float,
    dgt_dcq_slope: float,
    dgt_dgx2_slope: float,
    gammat_theory: np.ndarray,
    r_min_mpc_h: float = 6.0,
) -> dict[str, np.ndarray | float]:
    """Propagate a lens-centric radial sky moat into `Delta gamma_t(theta)` and `Delta X_lens`.

    Evaluates both:
    - Multiplicative moat shift: `Delta gamma_t^mult(theta) = (dm/db) * b_res(theta) * gamma_t^th(theta)`
    - Additive curvature+gradient shift:
      `Delta gamma_t^add(theta) = (dgt/dc_Q) * c_Q(theta) + (dgt/dg_x^2) * [b'(theta)]^2`
    Outside the measured `[r_min, r_max]` moat range, the residual sky moat smoothly
    tapers to zero (no spurious constant extrapolation to large scales).
    """
    th_arcmin = np.asarray(theta_arcmin, dtype=np.float64)
    th_arcsec = th_arcmin * 60.0
    r_phys_mpc_h = th_arcmin * (math.pi / (180.0 * 60.0)) * float(chi_lens_mpc_h)
    gt_th = np.asarray(gammat_theory, dtype=np.float64)

    derivs = radial_moat_derivatives(moat_r_arcsec, moat_b_sigma)
    b_th = np.interp(th_arcsec, derivs.r_arcsec, derivs.b_sigma, left=derivs.b_sigma[0], right=0.0)
    db_th = np.interp(th_arcsec, derivs.r_arcsec, derivs.db_dr_sigma_per_arcsec, left=0.0, right=0.0)
    cq_th = np.interp(
        th_arcsec, derivs.r_arcsec, derivs.quad_curv_cq_sigma_per_arcsec2, left=0.0, right=0.0
    )

    dm_th = float(dm_db_slope) * b_th
    dgt_mult = dm_th * gt_th
    dgt_add = float(dgt_dcq_slope) * cq_th + float(dgt_dgx2_slope) * (db_th ** 2)
    dgt_tot = dgt_mult + dgt_add
    frac = np.where(np.abs(gt_th) > 1e-12, dgt_tot / gt_th, 0.0)

    prod_mask = r_phys_mpc_h >= float(r_min_mpc_h)
    small_mask = (r_phys_mpc_h >= 0.1) & (r_phys_mpc_h < float(r_min_mpc_h))

    def _eff_dxlens(m: np.ndarray) -> float:
        if not np.any(m):
            return 0.0
        num = float(np.sum(gt_th[m] * dgt_tot[m]))
        den = float(np.sum(gt_th[m] ** 2))
        return num / den if den > 1e-30 else 0.0

    return {
        "r_phys_mpc_h": r_phys_mpc_h,
        "b_sigma": b_th,
        "dm_radial": dm_th,
        "dgt_mult": dgt_mult,
        "dgt_add": dgt_add,
        "dgt_tot": dgt_tot,
        "frac_dgt": frac,
        "delta_xlens_prod": _eff_dxlens(prod_mask),
        "delta_xlens_small": _eff_dxlens(small_mask),
    }


def compute_fisher_bias(
    delta_dv: np.ndarray,
    jacobian: np.ndarray,
    cov_inv: np.ndarray,
    *,
    s8_idx: int,
    om_idx: int,
) -> FisherShiftSummary:
    """Linear Fisher parameter bias `Delta theta = F^{-1} J^T C^{-1} Delta d`."""
    dd = np.asarray(delta_dv, dtype=np.float64)
    J = np.asarray(jacobian, dtype=np.float64)
    cinv = np.asarray(cov_inv, dtype=np.float64)
    fisher = J.T @ cinv @ J
    fcov = np.linalg.inv(fisher)
    dtheta = fcov @ (J.T @ (cinv @ dd))
    sigma_s8 = math.sqrt(max(float(fcov[s8_idx, s8_idx]), 1e-30))
    sigma_om = math.sqrt(max(float(fcov[om_idx, om_idx]), 1e-30))
    ds8 = float(dtheta[s8_idx])
    dom = float(dtheta[om_idx])
    dchi2 = float(dd @ (cinv @ dd))
    return FisherShiftSummary(
        delta_s8=ds8,
        sigma_s8=sigma_s8,
        delta_s8_over_sigma=ds8 / sigma_s8,
        delta_om=dom,
        sigma_om=sigma_om,
        delta_om_over_sigma=dom / sigma_om,
        delta_chi2=dchi2,
    )
