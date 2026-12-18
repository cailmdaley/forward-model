"""Multi-tile real-sky Balrog calibration utilities for `genshear` vs `metacal`.

Provides realistic zero-oracle post-injection uberseg neighbor masking and
tile-jackknife 90-degree CRN paired-shear calibration estimators comparing
`ngmix` Metacal (`mcal_0.707`, `mcal_0.4`) and `genshear` Moments
(`gs_0.707`, `gs_0.4`, `gs_0.4_smooth`) across synthetic-noise, unmasked
real-sky, and uberseg-masked real-sky Balrog arms.

HARD BLINDING WALL: Strictly injected-mock Balrog calibration utilities.
Never measures real-data galaxy-galaxy E-mode shear auto-spectra or cosmology.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
from scipy import ndimage

__all__ = [
    "BalrogArmDelta",
    "CentroidResult",
    "ChromaticPsfShiftSpec",
    "CoShearMitigationSummary",
    "PsfLeakageSummary",
    "PsfLeakageXiBudget",
    "RealSkyBalrogSummary",
    "SplitCoaddBackground",
    "UbersegResult",
    "apply_chromatic_psf_size_shift",
    "apply_coshear_offset",
    "build_dr1_blend_prior_transfer_table",
    "build_uberseg_mask",
    "calibrate_genshear_real_sky",
    "calibrate_metacal_real_sky",
    "combine_cross_coadd_genshear",
    "compute_balrog_arm_delta",
    "compute_coshear_mitigation",
    "compute_psf_leakage_delta",
    "compute_psf_leakage_xi_budget",
    "measure_psf_leakage_genshear_paired",
    "measure_psf_leakage_metacal_paired",
    "measure_windowed_centroid",
    "simulate_external_band_centroid",
    "split_coadd_background_orthogonal",
]


@dataclass(frozen=True)
class UbersegResult:
    """Output of zero-oracle post-injection uberseg neighbor masking on a stamp."""

    mask: np.ndarray
    has_neighbor: bool
    frac_masked: float
    nearest_neighbor_px: float
    n_neighbor_segments: int


@dataclass(frozen=True)
class RealSkyBalrogSummary:
    """Tile-jackknife 90-deg CRN paired-shear Balrog calibration summary."""

    m: float
    m_err: float
    c1: float
    c1_err: float
    c2: float
    c2_err: float
    alpha_psf: float
    alpha_psf_err: float
    delta_m_size: float
    delta_m_size_err: float
    delta_e_size: float
    delta_e_size_err: float
    m_small: float
    m_large: float
    mean_R11: float
    R_shear: float
    R_sel: float
    fom_total: float
    fom_per_pair: float
    fom_per_pair_err: float
    n_eff: float
    n_pairs_total: int
    det_frac: float
    jk_m: tuple[float, ...] = ()
    jk_alpha: tuple[float, ...] = ()
    jk_delta_m_size: tuple[float, ...] = ()
    jk_fom_per_pair: tuple[float, ...] = ()


@dataclass(frozen=True)
class BalrogArmDelta:
    """Correlated tile-jackknife difference/ratio between two Balrog arms or estimators."""

    delta_m: float
    delta_m_err: float
    z_m: float
    delta_alpha: float
    delta_alpha_err: float
    delta_size_m: float
    delta_size_m_err: float
    fom_ratio: float
    fom_ratio_err: float


@dataclass(frozen=True)
class CoShearMitigationSummary:
    """Correlated tile-jackknife co-shear mitigation of DR1 same-z physical companions."""

    dm_unsheared: float
    dm_unsheared_err: float
    dm_coshear: float
    dm_coshear_err: float
    dm_mitigation: float
    dm_mitigation_err: float
    mitigation_frac: float
    mitigation_frac_err: float


@dataclass(frozen=True)
class ChromaticPsfShiftSpec:
    """Tomographic MegaCam chromatic PSF size shift `dT_PSF / T_PSF` per bin `S1-S4`."""

    name: str
    mean_dt_over_t: Mapping[str, float]
    rms_dt_over_t: Mapping[str, float]
    source: str = "Delta Burst 11 (7.75M real UNIONS MegaCam PSFEx stars, Euclid DR1-only)"


def build_uberseg_mask(
    image: np.ndarray,
    sigma_sky: float,
    *,
    base_mask: np.ndarray | None = None,
    center: tuple[float, float] | None = None,
    detect_sigma: float = 3.5,
    smooth_sigma: float = 1.5,
    min_area: int = 5,
    central_radius: float = 3.5,
    border_width: int = 3,
    dilate_px: int = 0,
) -> UbersegResult:
    """Build a zero-oracle post-injection uberseg neighbor mask for one galaxy stamp.

    Implements the DES Y3/Y6 / Jarvis et al. (2016) uberseg algorithm without
    oracle knowledge of which pixels belong to the injected galaxy vs real sky
    neighbors:

    1. Subtracts a robust outer-border sky pedestal.
    2. Smooths the stamp with a Gaussian kernel (`smooth_sigma`) and detects
       8-connected segments above `detect_sigma` times the smoothed noise RMS
       with pixel area `>= min_area`.
    3. Identifies the central target segment (at `center` or nearest within
       `central_radius` pixels).
    4. Assigns every pixel to its nearest segment by Euclidean distance transform;
       any pixel belonging to a non-central neighbor segment or strictly closer
       to a neighbor segment than to the central target is masked (`True`).

    Parameters
    ----------
    image : np.ndarray
        2D post-injection stamp (sky + injected galaxy).
    sigma_sky : float
        Per-pixel sky noise RMS in the same units as `image`.
    base_mask : np.ndarray | None
        Optional boolean bad-pixel mask (`True` = masked).
    center : tuple[float, float] | None
        `(cy, cx)` target center in 0-based pixel coordinates. Defaults to stamp center.
    detect_sigma : float
        Detection threshold in units of the Gaussian-smoothed sky noise RMS.
    smooth_sigma : float
        Gaussian smoothing kernel standard deviation [pixels].
    min_area : int
        Minimum connected-component pixel count to retain as a detected source.
    central_radius : float
        Maximum distance [pixels] from `center` to associate a segment with the target.
    border_width : int
        Outer border width [pixels] used for local pedestal estimation.
    """
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D stamp, got shape {arr.shape}")
    ny, nx = arr.shape
    cy, cx = ((ny - 1) / 2.0, (nx - 1) / 2.0) if center is None else (float(center[0]), float(center[1]))

    bmask = (
        np.zeros((ny, nx), dtype=bool)
        if base_mask is None
        else np.asarray(base_mask, dtype=bool).copy()
    )
    bmask |= ~np.isfinite(arr)

    # Robust local sky pedestal from outer border ring
    bw = max(1, min(int(border_width), min(ny, nx) // 4))
    border = np.ones((ny, nx), dtype=bool)
    border[bw : ny - bw, bw : nx - bw] = False
    border_valid = border & (~bmask)
    pedestal = float(np.median(arr[border_valid])) if np.any(border_valid) else 0.0

    clean = np.where(bmask, 0.0, arr - pedestal)
    sig = max(float(sigma_sky), 1e-12)
    if smooth_sigma > 0.0:
        smoothed = ndimage.gaussian_filter(clean, sigma=float(smooth_sigma))
        # Exact 2D white-noise RMS reduction factor, floored by empirical MAD of
        # negative-side smoothed fluctuations to guard against correlated coadd noise.
        sig_white = sig / (2.0 * np.sqrt(np.pi) * float(smooth_sigma))
        sm_valid = smoothed[~bmask]
        if sm_valid.size >= 32:
            sm_med = float(np.median(sm_valid))
            neg_dev = sm_med - sm_valid[sm_valid <= sm_med]
            sig_emp = float(1.4826 * np.median(neg_dev)) if neg_dev.size >= 16 else sig_white
            sig_sm = max(sig_white, sig_emp)
        else:
            sig_sm = sig_white
    else:
        smoothed = clean
        sig_sm = sig
    thresh = float(detect_sigma) * sig_sm

    det = (smoothed > thresh) & (~bmask)
    labels, n_feat = ndimage.label(det, structure=np.ones((3, 3), dtype=int))
    if n_feat == 0:
        return UbersegResult(
            mask=bmask,
            has_neighbor=False,
            frac_masked=float(np.mean(bmask)),
            nearest_neighbor_px=float("inf"),
            n_neighbor_segments=0,
        )

    # Deblend multi-peak connected components (e.g., bright neighbors 2"-4" away whose
    # smoothed wings touch at the detection isophote) using local maxima >= 5 px apart.
    peak_footprint = 5
    local_max = (smoothed == ndimage.maximum_filter(smoothed, size=peak_footprint)) & det & (smoothed > 2.0 * thresh)
    next_label = int(n_feat) + 1
    yy_grid, xx_grid = np.indices((ny, nx))
    for fid in range(1, int(n_feat) + 1):
        comp = labels == fid
        py, px = np.nonzero(local_max & comp)
        if py.size >= 2:
            # Assign each pixel in this bridged component to its nearest peak
            cy_c, cx_c = np.nonzero(comp)
            d2 = (cy_c[:, None] - py[None, :]) ** 2 + (cx_c[:, None] - px[None, :]) ** 2
            nearest_k = np.argmin(d2, axis=1)
            for k in range(1, py.size):
                sel_k = nearest_k == k
                if np.any(sel_k):
                    labels[cy_c[sel_k], cx_c[sel_k]] = next_label
                    next_label += 1
    del yy_grid, xx_grid

    areas = np.bincount(labels.ravel())
    keep_ids = np.flatnonzero(areas >= int(min_area))
    keep_ids = keep_ids[keep_ids > 0]
    if keep_ids.size == 0:
        return UbersegResult(
            mask=bmask,
            has_neighbor=False,
            frac_masked=float(np.mean(bmask)),
            nearest_neighbor_px=float("inf"),
            n_neighbor_segments=0,
        )

    # Identify central target segment
    iy0 = int(np.clip(np.round(cy), 0, ny - 1))
    ix0 = int(np.clip(np.round(cx), 0, nx - 1))
    cand_label = int(labels[iy0, ix0])
    target_label = cand_label if cand_label in keep_ids else 0

    yy, xx = np.ogrid[:ny, :nx]
    dist_center = np.hypot(yy - cy, xx - cx)

    if target_label == 0:
        # Look for closest kept segment within central_radius
        best_d = float(central_radius)
        for lid in keep_ids:
            d_min = float(np.min(dist_center[labels == lid]))
            if d_min <= best_d:
                best_d = d_min
                target_label = int(lid)

    neighbor_ids = [int(lid) for lid in keep_ids if int(lid) != target_label]
    if not neighbor_ids:
        return UbersegResult(
            mask=bmask,
            has_neighbor=False,
            frac_masked=float(np.mean(bmask)),
            nearest_neighbor_px=float("inf"),
            n_neighbor_segments=0,
        )

    neighbor_seg = np.isin(labels, neighbor_ids)
    nearest_px = float(np.min(dist_center[neighbor_seg]))
    d_neigh = ndimage.distance_transform_edt(~neighbor_seg)

    if target_label > 0:
        target_seg = labels == target_label
        d_targ = ndimage.distance_transform_edt(~target_seg)
        uberseg_bad = neighbor_seg | ((d_neigh < d_targ) & (~target_seg))
    else:
        target_seg = dist_center <= min(float(central_radius), 3.0)
        uberseg_bad = neighbor_seg | (d_neigh < dist_center)

    if int(dilate_px) > 0:
        uberseg_bad = ndimage.binary_dilation(
            uberseg_bad,
            structure=np.ones((3, 3), dtype=bool),
            iterations=int(dilate_px),
        ) & (~target_seg)

    out_mask = bmask | uberseg_bad
    return UbersegResult(
        mask=out_mask,
        has_neighbor=True,
        frac_masked=float(np.mean(out_mask)),
        nearest_neighbor_px=nearest_px,
        n_neighbor_segments=len(neighbor_ids),
    )


def _jk_err(jk_vals: np.ndarray) -> float:
    ok = np.isfinite(jk_vals)
    n = int(np.sum(ok))
    if n < 2:
        return float("nan")
    v = jk_vals[ok]
    mean = float(np.mean(v))
    return float(np.sqrt(((n - 1) / n) * np.sum((v - mean) ** 2)))


def _regress_slope(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0.0)
    if int(np.sum(ok)) < 5:
        return float("nan")
    xs, ys, ws = x[ok], y[ok], w[ok]
    wsum = float(np.sum(ws))
    xm = float(np.sum(ws * xs) / wsum)
    ym = float(np.sum(ws * ys) / wsum)
    denom = float(np.sum(ws * (xs - xm) ** 2))
    if denom <= 1e-18:
        return float("nan")
    return float(np.sum(ws * (xs - xm) * (ys - ym)) / denom)


def _resolve_jk_blocks(
    pair_ids_unique: np.ndarray,
    tile_id_per_pair: np.ndarray | None,
    n_jackknife: int,
) -> tuple[np.ndarray, int]:
    """Build tile-level jackknife block indices (fallback to modulo pair blocks)."""
    n_p = len(pair_ids_unique)
    if tile_id_per_pair is not None:
        uniq_tiles, inv_t = np.unique(tile_id_per_pair, return_inverse=True)
        if len(uniq_tiles) >= 2:
            return inv_t.astype(np.int64), int(len(uniq_tiles))
    n_jk = max(2, min(int(n_jackknife), n_p))
    return (np.arange(n_p, dtype=np.int64) % n_jk), n_jk


def _pair_aggregate_gs(
    gs_pos: Mapping[str, np.ndarray],
    gs_neg: Mapping[str, np.ndarray],
    pair_id: np.ndarray,
) -> dict[str, np.ndarray]:
    pid = np.asarray(pair_id, dtype=np.int64)
    uniq, inv = np.unique(pid, return_inverse=True)
    n_p = len(uniq)

    w_p = np.where(
        (gs_pos["flags"] == 0) & np.isfinite(gs_pos["w"]) & np.isfinite(gs_pos["e1"]) & np.isfinite(gs_pos["Rw11"]),
        gs_pos["w"],
        0.0,
    )
    w_m = np.where(
        (gs_neg["flags"] == 0) & np.isfinite(gs_neg["w"]) & np.isfinite(gs_neg["e1"]) & np.isfinite(gs_neg["Rw11"]),
        gs_neg["w"],
        0.0,
    )

    e1_p = np.where(w_p > 0, gs_pos["e1"], 0.0)
    e2_p = np.where(w_p > 0, gs_pos["e2"], 0.0)
    r11_p = np.where(w_p > 0, gs_pos["Rw11"], 0.0)
    r22_p = np.where(w_p > 0, gs_pos["Rw22"], 0.0)

    e1_m = np.where(w_m > 0, gs_neg["e1"], 0.0)
    e2_m = np.where(w_m > 0, gs_neg["e2"], 0.0)
    r11_m = np.where(w_m > 0, gs_neg["Rw11"], 0.0)
    r22_m = np.where(w_m > 0, gs_neg["Rw22"], 0.0)

    we1_p = np.bincount(inv, weights=w_p * e1_p, minlength=n_p)
    we1_m = np.bincount(inv, weights=w_m * e1_m, minlength=n_p)
    we2_p = np.bincount(inv, weights=w_p * e2_p, minlength=n_p)
    we2_m = np.bincount(inv, weights=w_m * e2_m, minlength=n_p)
    r11_p_s = np.bincount(inv, weights=r11_p, minlength=n_p)
    r11_m_s = np.bincount(inv, weights=r11_m, minlength=n_p)
    r22_p_s = np.bincount(inv, weights=r22_p, minlength=n_p)
    r22_m_s = np.bincount(inv, weights=r22_m, minlength=n_p)
    ws_p = np.bincount(inv, weights=w_p, minlength=n_p)
    ws_m = np.bincount(inv, weights=w_m, minlength=n_p)
    # Per-object squared weighted shear noise (not pair-cancelled, so FoM reflects single-galaxy shape noise)
    we1_sq_p = np.bincount(inv, weights=(w_p * e1_p) ** 2, minlength=n_p)
    we1_sq_m = np.bincount(inv, weights=(w_m * e1_m) ** 2, minlength=n_p)
    n_det_p = np.bincount(inv, weights=(w_p > 0.05).astype(np.float64), minlength=n_p)
    n_det_m = np.bincount(inv, weights=(w_m > 0.05).astype(np.float64), minlength=n_p)

    return {
        "uniq_pid": uniq,
        "we1_diff": 0.5 * (we1_p - we1_m),
        "we1_avg": 0.5 * (we1_p + we1_m),
        "we2_avg": 0.5 * (we2_p + we2_m),
        "r11_avg": 0.5 * (r11_p_s + r11_m_s),
        "r22_avg": 0.5 * (r22_p_s + r22_m_s),
        "w_avg": 0.5 * (ws_p + ws_m),
        "we1_sq_avg": 0.5 * (we1_sq_p + we1_sq_m),
        "n_det_avg": 0.5 * (n_det_p + n_det_m),
    }


def calibrate_genshear_real_sky(
    gs_pos: Mapping[str, Mapping[str, np.ndarray]],
    gs_neg: Mapping[str, Mapping[str, np.ndarray]],
    pair_id: np.ndarray,
    *,
    e1_psf: np.ndarray,
    e2_psf: np.ndarray,
    tile_id: np.ndarray | None = None,
    g_true: float = 0.02,
    n_jackknife: int = 20,
) -> RealSkyBalrogSummary:
    """Compute tile-jackknife `(m, c, alpha_psf, delta_m_size, FoM)` for `genshear`."""
    agg_all = _pair_aggregate_gs(gs_pos["all"], gs_neg["all"], pair_id)
    has_split = ("small" in gs_pos) and ("large" in gs_pos) and ("small" in gs_neg) and ("large" in gs_neg)
    agg_sm = _pair_aggregate_gs(gs_pos["small"], gs_neg["small"], pair_id) if has_split else None
    agg_lg = _pair_aggregate_gs(gs_pos["large"], gs_neg["large"], pair_id) if has_split else None

    pid = np.asarray(pair_id, dtype=np.int64)
    uniq, first_idx = np.unique(pid, return_index=True)
    n_p = len(uniq)
    ep1 = np.asarray(e1_psf, dtype=np.float64)[first_idx]
    ep2 = np.asarray(e2_psf, dtype=np.float64)[first_idx]
    tid_p = np.asarray(tile_id)[first_idx] if tile_id is not None else None
    blocks, n_jk = _resolve_jk_blocks(uniq, tid_p, n_jackknife)

    def _eval(mask: np.ndarray) -> tuple[float, ...]:
        n_m = int(np.sum(mask))
        r11 = float(np.sum(agg_all["r11_avg"][mask]))
        r22 = float(np.sum(agg_all["r22_avg"][mask]))
        wsum = float(np.sum(agg_all["w_avg"][mask]))
        if abs(r11) <= 1e-12 or wsum <= 1e-12 or n_m == 0:
            return (float("nan"),) * 11

        m_val = float(np.sum(agg_all["we1_diff"][mask]) / (r11 * g_true) - 1.0)
        c1_val = float(np.sum(agg_all["we1_avg"][mask]) / r11)
        c2_val = float(np.sum(agg_all["we2_avg"][mask]) / r22) if abs(r22) > 1e-12 else float("nan")
        mean_r11 = float(r11 / wsum)
        mean_r22 = float(r22 / wsum)

        we_sq = float(np.sum(agg_all["we1_sq_avg"][mask]))
        fom_tot = float((r11 * r11) / max(we_sq, 1e-12))
        fom_pp = float(fom_tot / n_m)

        # Zero-shear pair residual regressed on PSF ellipticity (both components stacked)
        w_m = agg_all["w_avg"][mask]
        ok_w = w_m > 1e-12
        g1_res = np.where(ok_w, agg_all["we1_avg"][mask] / np.where(ok_w, w_m * mean_r11, 1.0), np.nan)
        g2_res = np.where(ok_w, agg_all["we2_avg"][mask] / np.where(ok_w, w_m * mean_r22, 1.0), np.nan)
        alpha = _regress_slope(
            np.concatenate([ep1[mask], ep2[mask]]),
            np.concatenate([g1_res, g2_res]),
            np.concatenate([w_m, w_m]),
        )

        if has_split and agg_sm is not None and agg_lg is not None:
            r11_s = float(np.sum(agg_sm["r11_avg"][mask]))
            r11_l = float(np.sum(agg_lg["r11_avg"][mask]))
            m_s = float(np.sum(agg_sm["we1_diff"][mask]) / (r11_s * g_true) - 1.0) if abs(r11_s) > 1e-12 else float("nan")
            m_l = float(np.sum(agg_lg["we1_diff"][mask]) / (r11_l * g_true) - 1.0) if abs(r11_l) > 1e-12 else float("nan")
            dm_sz = float(m_s - m_l)
            e1_s = float(np.sum(agg_sm["we1_avg"][mask]) / r11_s) if abs(r11_s) > 1e-12 else float("nan")
            e1_l = float(np.sum(agg_lg["we1_avg"][mask]) / r11_l) if abs(r11_l) > 1e-12 else float("nan")
            de_sz = float(e1_s - e1_l)
        else:
            m_s, m_l, dm_sz, de_sz = float("nan"), float("nan"), float("nan"), float("nan")

        return m_val, c1_val, c2_val, alpha, dm_sz, de_sz, m_s, m_l, mean_r11, fom_tot, fom_pp

    full = _eval(np.ones(n_p, dtype=bool))
    jk_arr = np.empty((n_jk, 11), dtype=np.float64)
    for b in range(n_jk):
        jk_arr[b] = _eval(blocks != b)

    n_eff = float(np.sum(agg_all["n_det_avg"]))
    det_frac = float(n_eff / max(2.0 * n_p, 1.0))

    return RealSkyBalrogSummary(
        m=float(full[0]),
        m_err=_jk_err(jk_arr[:, 0]),
        c1=float(full[1]),
        c1_err=_jk_err(jk_arr[:, 1]),
        c2=float(full[2]),
        c2_err=_jk_err(jk_arr[:, 2]),
        alpha_psf=float(full[3]),
        alpha_psf_err=_jk_err(jk_arr[:, 3]),
        delta_m_size=float(full[4]),
        delta_m_size_err=_jk_err(jk_arr[:, 4]),
        delta_e_size=float(full[5]),
        delta_e_size_err=_jk_err(jk_arr[:, 5]),
        m_small=float(full[6]),
        m_large=float(full[7]),
        mean_R11=float(full[8]),
        R_shear=float(full[8]),
        R_sel=0.0,
        fom_total=float(full[9]),
        fom_per_pair=float(full[10]),
        fom_per_pair_err=_jk_err(jk_arr[:, 10]),
        n_eff=n_eff,
        n_pairs_total=n_p,
        det_frac=det_frac,
        jk_m=tuple(float(x) for x in jk_arr[:, 0]),
        jk_alpha=tuple(float(x) for x in jk_arr[:, 3]),
        jk_delta_m_size=tuple(float(x) for x in jk_arr[:, 4]),
        jk_fom_per_pair=tuple(float(x) for x in jk_arr[:, 10]),
    )


def calibrate_metacal_real_sky(
    mc_pos: Mapping[str, np.ndarray],
    mc_neg: Mapping[str, np.ndarray],
    pair_id: np.ndarray,
    *,
    size_cut: float,
    e1_psf: np.ndarray,
    e2_psf: np.ndarray,
    tile_id: np.ndarray | None = None,
    snr_cut: float = 10.0,
    size_max: float = 9.0,
    metacal_step: float = 0.01,
    g_true: float = 0.02,
    n_jackknife: int = 20,
    t_split_fixed: float | None = None,
) -> RealSkyBalrogSummary:
    """Compute tile-jackknife `(m, c, alpha_psf, delta_m_size, FoM)` for `ngmix` Metacal."""
    pid = np.asarray(pair_id, dtype=np.int64)
    uniq, first_idx = np.unique(pid, return_index=True)
    n_p = len(uniq)
    tid_p = np.asarray(tile_id)[first_idx] if tile_id is not None else None
    blocks_p, n_jk = _resolve_jk_blocks(uniq, tid_p, n_jackknife)

    # Map each object to its pair's jackknife block
    _, inv_p = np.unique(pid, return_inverse=True)
    blocks_obj = blocks_p[inv_p]

    ep1_obj = np.asarray(e1_psf, dtype=np.float64)
    ep2_obj = np.asarray(e2_psf, dtype=np.float64)
    dg_mc = 2.0 * float(metacal_step)

    def _valid_base(mc: Mapping[str, np.ndarray]) -> np.ndarray:
        return (
            (mc["flags"] == 0)
            & np.isfinite(mc["e1"])
            & np.isfinite(mc["e2"])
            & np.isfinite(mc["e1_1p"])
            & np.isfinite(mc["e1_1m"])
            & np.isfinite(mc["snr"])
            & np.isfinite(mc["Tratio"])
        )

    ok_pos = _valid_base(mc_pos)
    ok_neg = _valid_base(mc_neg)

    # Determine median Tratio split point on full selected sample if not fixed
    if t_split_fixed is not None:
        t_split = float(t_split_fixed)
    else:
        sel_full = ok_pos & (mc_pos["snr"] > snr_cut) & (mc_pos["Tratio"] > size_cut) & (mc_pos["Tratio"] < size_max)
        t_split = float(np.nanmedian(mc_pos["Tratio"][sel_full])) if int(np.sum(sel_full)) >= 20 else float("nan")

    def _arm_stats(
        mc: Mapping[str, np.ndarray],
        ok_m: np.ndarray,
        obj_mask: np.ndarray,
        t_lo: float,
        t_hi: float,
    ) -> tuple[float, float, float, float, float, float, float, np.ndarray, np.ndarray]:
        m_ok = ok_m & obj_mask
        sel = m_ok & (mc["snr"] > snr_cut) & (mc["Tratio"] > t_lo) & (mc["Tratio"] < t_hi)
        sel_1p = m_ok & (mc["snr_1p"] > snr_cut) & (mc["Tratio_1p"] > t_lo) & (mc["Tratio_1p"] < t_hi)
        sel_1m = m_ok & (mc["snr_1m"] > snr_cut) & (mc["Tratio_1m"] > t_lo) & (mc["Tratio_1m"] < t_hi)
        if int(np.sum(sel)) < 10 or int(np.sum(sel_1p)) < 10 or int(np.sum(sel_1m)) < 10:
            return (float("nan"),) * 7 + (sel, np.zeros_like(mc["e1"], dtype=np.float64))

        w = 1.0 / (0.26**2 + np.clip(np.where(np.isfinite(mc["e_err"]), mc["e_err"], 0.26), 0.0, 1.0) ** 2)
        e1 = mc["e1"]
        e2 = mc["e2"]
        r11 = (mc["e1_1p"] - mc["e1_1m"]) / dg_mc
        r22 = (mc["e2_2p"] - mc["e2_2m"]) / dg_mc if ("e2_2p" in mc and "e2_2m" in mc) else r11

        r_sh = float(np.average(r11[sel], weights=w[sel]))
        r_sl = float((np.average(e1[sel_1p], weights=w[sel_1p]) - np.average(e1[sel_1m], weights=w[sel_1m])) / dg_mc)
        r_tot = r_sh + r_sl
        r22_sh = float(np.average(r22[sel], weights=w[sel]))
        if ("snr_2p" in mc) and ("Tratio_2p" in mc) and ("snr_2m" in mc) and ("Tratio_2m" in mc):
            sel_2p = m_ok & (mc["snr_2p"] > snr_cut) & (mc["Tratio_2p"] > t_lo) & (mc["Tratio_2p"] < t_hi)
            sel_2m = m_ok & (mc["snr_2m"] > snr_cut) & (mc["Tratio_2m"] > t_lo) & (mc["Tratio_2m"] < t_hi)
            if int(np.sum(sel_2p)) >= 10 and int(np.sum(sel_2m)) >= 10:
                r22_sl = float((np.average(e2[sel_2p], weights=w[sel_2p]) - np.average(e2[sel_2m], weights=w[sel_2m])) / dg_mc)
            else:
                r22_sl = r_sl
        else:
            r22_sl = r_sl
        r22_tot = r22_sh + r22_sl

        if abs(r_tot) <= 1e-6:
            return (float("nan"),) * 7 + (sel, w)

        g1 = float(np.average(e1[sel], weights=w[sel]) / r_tot)
        g2 = float(np.average(e2[sel], weights=w[sel]) / r22_tot) if abs(r22_tot) > 1e-6 else float("nan")
        wsum = float(np.sum(w[sel]))
        we_sq = float(np.sum((w[sel] * e1[sel]) ** 2))
        fom = float(((r_tot * wsum) ** 2) / max(we_sq, 1e-12))
        return g1, g2, r_tot, r_sh, r_sl, r22_tot, fom, sel, w

    def _eval(obj_mask: np.ndarray, n_pairs_m: int) -> tuple[float, ...]:
        p = _arm_stats(mc_pos, ok_pos, obj_mask, size_cut, size_max)
        n = _arm_stats(mc_neg, ok_neg, obj_mask, size_cut, size_max)
        if not (np.isfinite(p[0]) and np.isfinite(n[0])) or n_pairs_m == 0:
            return (float("nan"),) * 13

        m_val = float((p[0] - n[0]) / (2.0 * g_true) - 1.0)
        c1_val = float(0.5 * (p[0] + n[0]))
        c2_val = float(0.5 * (p[1] + n[1]))
        r_tot = float(0.5 * (p[2] + n[2]))
        r_sh = float(0.5 * (p[3] + n[3]))
        r_sl = float(0.5 * (p[4] + n[4]))
        r22_tot = float(0.5 * (p[5] + n[5]))
        fom_tot = float(0.5 * (p[6] + n[6]))
        fom_pp = float(fom_tot / n_pairs_m)

        # PSF leakage alpha from common selected objects (zero-shear average cancels injected shear)
        sel_both = p[7] & n[7]
        if int(np.sum(sel_both)) >= 20 and abs(r_tot) > 1e-6 and abs(r22_tot) > 1e-6:
            w_b = 0.5 * (p[8][sel_both] + n[8][sel_both])
            g1_0 = 0.5 * (mc_pos["e1"][sel_both] + mc_neg["e1"][sel_both]) / r_tot
            g2_0 = 0.5 * (mc_pos["e2"][sel_both] + mc_neg["e2"][sel_both]) / r22_tot
            alpha = _regress_slope(
                np.concatenate([ep1_obj[sel_both], ep2_obj[sel_both]]),
                np.concatenate([g1_0, g2_0]),
                np.concatenate([w_b, w_b]),
            )
        else:
            alpha = float("nan")

        # Size-split residual
        if np.isfinite(t_split):
            ps = _arm_stats(mc_pos, ok_pos, obj_mask, size_cut, t_split)
            ns = _arm_stats(mc_neg, ok_neg, obj_mask, size_cut, t_split)
            pl = _arm_stats(mc_pos, ok_pos, obj_mask, t_split, size_max)
            nl = _arm_stats(mc_neg, ok_neg, obj_mask, t_split, size_max)
            m_s = float((ps[0] - ns[0]) / (2.0 * g_true) - 1.0) if (np.isfinite(ps[0]) and np.isfinite(ns[0])) else float("nan")
            m_l = float((pl[0] - nl[0]) / (2.0 * g_true) - 1.0) if (np.isfinite(pl[0]) and np.isfinite(nl[0])) else float("nan")
            dm_sz = float(m_s - m_l)
            de_sz = float(0.5 * (ps[0] + ns[0]) - 0.5 * (pl[0] + nl[0])) if (np.isfinite(ps[0]) and np.isfinite(pl[0])) else float("nan")
        else:
            m_s, m_l, dm_sz, de_sz = float("nan"), float("nan"), float("nan"), float("nan")

        return m_val, c1_val, c2_val, alpha, dm_sz, de_sz, m_s, m_l, r_tot, r_sh, r_sl, fom_tot, fom_pp

    full_obj = np.ones(len(pid), dtype=bool)
    full = _eval(full_obj, n_p)

    jk_arr = np.empty((n_jk, 13), dtype=np.float64)
    for b in range(n_jk):
        n_pm = int(np.sum(blocks_p != b))
        jk_arr[b] = _eval(blocks_obj != b, n_pm)

    sel_p_all = ok_pos & (mc_pos["snr"] > snr_cut) & (mc_pos["Tratio"] > size_cut) & (mc_pos["Tratio"] < size_max)
    sel_n_all = ok_neg & (mc_neg["snr"] > snr_cut) & (mc_neg["Tratio"] > size_cut) & (mc_neg["Tratio"] < size_max)
    n_eff = float(0.5 * (np.sum(sel_p_all) + np.sum(sel_n_all)))
    det_frac = float(n_eff / max(2.0 * n_p, 1.0))

    return RealSkyBalrogSummary(
        m=float(full[0]),
        m_err=_jk_err(jk_arr[:, 0]),
        c1=float(full[1]),
        c1_err=_jk_err(jk_arr[:, 1]),
        c2=float(full[2]),
        c2_err=_jk_err(jk_arr[:, 2]),
        alpha_psf=float(full[3]),
        alpha_psf_err=_jk_err(jk_arr[:, 3]),
        delta_m_size=float(full[4]),
        delta_m_size_err=_jk_err(jk_arr[:, 4]),
        delta_e_size=float(full[5]),
        delta_e_size_err=_jk_err(jk_arr[:, 5]),
        m_small=float(full[6]),
        m_large=float(full[7]),
        mean_R11=float(full[8]),
        R_shear=float(full[9]),
        R_sel=float(full[10]),
        fom_total=float(full[11]),
        fom_per_pair=float(full[12]),
        fom_per_pair_err=_jk_err(jk_arr[:, 12]),
        n_eff=n_eff,
        n_pairs_total=n_p,
        det_frac=det_frac,
        jk_m=tuple(float(x) for x in jk_arr[:, 0]),
        jk_alpha=tuple(float(x) for x in jk_arr[:, 3]),
        jk_delta_m_size=tuple(float(x) for x in jk_arr[:, 4]),
        jk_fom_per_pair=tuple(float(x) for x in jk_arr[:, 12]),
    )


def compute_balrog_arm_delta(
    summary_a: RealSkyBalrogSummary,
    summary_b: RealSkyBalrogSummary,
) -> BalrogArmDelta:
    """Compute correlated tile-jackknife `(A - B)` shifts and `FoM(A) / FoM(B)` ratio."""
    dm = float(summary_a.m - summary_b.m)
    da = float(summary_a.alpha_psf - summary_b.alpha_psf)
    dsz = float(summary_a.delta_m_size - summary_b.delta_m_size)
    fom_ratio = float(summary_a.fom_per_pair / summary_b.fom_per_pair) if summary_b.fom_per_pair > 0 else float("nan")

    if len(summary_a.jk_m) >= 2 and len(summary_a.jk_m) == len(summary_b.jk_m):
        j_ma, j_mb = np.asarray(summary_a.jk_m), np.asarray(summary_b.jk_m)
        j_aa, j_ab = np.asarray(summary_a.jk_alpha), np.asarray(summary_b.jk_alpha)
        j_sa, j_sb = np.asarray(summary_a.jk_delta_m_size), np.asarray(summary_b.jk_delta_m_size)
        j_fa, j_fb = np.asarray(summary_a.jk_fom_per_pair), np.asarray(summary_b.jk_fom_per_pair)

        dm_err = _jk_err(j_ma - j_mb)
        da_err = _jk_err(j_aa - j_ab)
        dsz_err = _jk_err(j_sa - j_sb)
        with np.errstate(divide="ignore", invalid="ignore"):
            fr_err = _jk_err(np.where(j_fb > 0, j_fa / j_fb, np.nan))
    else:
        dm_err = float(np.hypot(summary_a.m_err, summary_b.m_err))
        da_err = float(np.hypot(summary_a.alpha_psf_err, summary_b.alpha_psf_err))
        dsz_err = float(np.hypot(summary_a.delta_m_size_err, summary_b.delta_m_size_err))
        fr_err = float("nan")

    z_m = float(dm / dm_err) if np.isfinite(dm_err) and dm_err > 1e-12 else float("nan")
    return BalrogArmDelta(
        delta_m=dm,
        delta_m_err=dm_err,
        z_m=z_m,
        delta_alpha=da,
        delta_alpha_err=da_err,
        delta_size_m=dsz,
        delta_size_m_err=dsz_err,
        fom_ratio=fom_ratio,
        fom_ratio_err=fr_err,
    )


def apply_coshear_offset(
    dx_arc: float | np.floating | np.ndarray,
    dy_arc: float | np.floating | np.ndarray,
    g1: float,
    g2: float = 0.0,
) -> tuple[float | np.floating | np.ndarray, float | np.floating | np.ndarray]:
    """Transform a companion separation vector `(dx, dy)` under reduced shear `(g1, g2)`.

    Matches GalSim's area-preserving `.shear(g1=g1, g2=g2)` Jacobian so that
    shearing a composite `(primary + shifted companion)` scene is bit-identical
    to shearing both galaxy profiles and shifting the companion by the
    transformed offset.
    """
    g1_f = float(g1)
    g2_f = float(g2)
    g2_norm = g1_f * g1_f + g2_f * g2_f
    if g2_norm >= 1.0:
        raise ValueError(f"Reduced shear |g| must be < 1, got |g|^2={g2_norm}")
    inv_det = 1.0 / np.sqrt(1.0 - g2_norm)
    dx_a = np.asarray(dx_arc, dtype=np.float64)
    dy_a = np.asarray(dy_arc, dtype=np.float64)
    dx_out = inv_det * ((1.0 + g1_f) * dx_a + g2_f * dy_a)
    dy_out = inv_det * (g2_f * dx_a + (1.0 - g1_f) * dy_a)
    return dx_out, dy_out


def apply_chromatic_psf_size_shift(
    T_psf: np.ndarray,
    delta_T_frac: float | np.ndarray,
    *,
    T_min: float = 0.04,
    T_max: float = 1.2,
) -> np.ndarray:
    """Apply fractional chromatic PSF size mismatch `T_gal_PSF = T_star_PSF * (1 + dT/T)`."""
    t_arr = np.asarray(T_psf, dtype=np.float64)
    dt_arr = np.asarray(delta_T_frac, dtype=np.float64)
    return np.clip(t_arr * (1.0 + dt_arr), float(T_min), float(T_max))


def compute_coshear_mitigation(
    summary_nom: RealSkyBalrogSummary,
    summary_unsheared: RealSkyBalrogSummary,
    summary_coshear: RealSkyBalrogSummary,
) -> CoShearMitigationSummary:
    """Compute correlated tile-jackknife co-shear mitigation fraction.

    Defines:
        dm_unsheared   = m(unsheared companion) - m(nominal real sky)
        dm_coshear     = m(co-sheared companion) - m(nominal real sky)
        dm_mitigation  = dm_coshear - dm_unsheared
        mitigation_frac = 1 - dm_coshear / dm_unsheared = -dm_mitigation / dm_unsheared
    """
    dm_un = float(summary_unsheared.m - summary_nom.m)
    dm_co = float(summary_coshear.m - summary_nom.m)
    dm_mit = float(dm_co - dm_un)
    mit_frac = float(1.0 - dm_co / dm_un) if abs(dm_un) > 1e-9 else float("nan")

    has_jk = (
        len(summary_nom.jk_m) >= 2
        and len(summary_nom.jk_m) == len(summary_unsheared.jk_m)
        and len(summary_nom.jk_m) == len(summary_coshear.jk_m)
    )
    if has_jk:
        j_nom = np.asarray(summary_nom.jk_m, dtype=np.float64)
        j_un = np.asarray(summary_unsheared.jk_m, dtype=np.float64)
        j_co = np.asarray(summary_coshear.jk_m, dtype=np.float64)
        j_dm_un = j_un - j_nom
        j_dm_co = j_co - j_nom
        j_dm_mit = j_dm_co - j_dm_un
        dm_un_err = _jk_err(j_dm_un)
        dm_co_err = _jk_err(j_dm_co)
        dm_mit_err = _jk_err(j_dm_mit)
        with np.errstate(divide="ignore", invalid="ignore"):
            j_mit_frac = np.where(np.abs(j_dm_un) > 1e-9, 1.0 - j_dm_co / j_dm_un, np.nan)
        mit_frac_err = _jk_err(j_mit_frac)
    else:
        dm_un_err = float(np.hypot(summary_unsheared.m_err, summary_nom.m_err))
        dm_co_err = float(np.hypot(summary_coshear.m_err, summary_nom.m_err))
        dm_mit_err = float(np.hypot(summary_coshear.m_err, summary_unsheared.m_err))
        mit_frac_err = float("nan")

    return CoShearMitigationSummary(
        dm_unsheared=dm_un,
        dm_unsheared_err=dm_un_err,
        dm_coshear=dm_co,
        dm_coshear_err=dm_co_err,
        dm_mitigation=dm_mit,
        dm_mitigation_err=dm_mit_err,
        mitigation_frac=mit_frac,
        mitigation_frac_err=mit_frac_err,
    )


def build_dr1_blend_prior_transfer_table(
    per_bin_summaries: Mapping[str, Mapping[str, RealSkyBalrogSummary]],
    per_bin_mitigation: Mapping[str, Mapping[str, CoShearMitigationSummary]],
    *,
    bins: tuple[str, ...] = ("S1", "S2", "S3", "S4"),
    estimators: tuple[str, ...] = ("gs_0.4_smooth", "mcal_0.707", "mcal_0.4"),
    schema_version: str = "unions.dr1_balrog_blend_transfer.v1",
) -> dict[str, object]:
    """Build a versioned `S1-S4` calibration & blend-transfer table for `EuclidDR1BlendPrior`."""
    table: dict[str, object] = {
        "schema_version": schema_version,
        "bins": list(bins),
        "euclid_dr1_only": True,
        "estimators": {},
    }
    est_dict: dict[str, object] = {}
    for est in estimators:
        m_vec = [float(per_bin_summaries[b][est].m) for b in bins]
        m_err_vec = [float(per_bin_summaries[b][est].m_err) for b in bins]
        alpha_vec = [float(per_bin_summaries[b][est].alpha_psf) for b in bins]
        alpha_err_vec = [float(per_bin_summaries[b][est].alpha_psf_err) for b in bins]
        dm_size_vec = [float(per_bin_summaries[b][est].delta_m_size) for b in bins]
        dm_size_err_vec = [float(per_bin_summaries[b][est].delta_m_size_err) for b in bins]
        fom_vec = [float(per_bin_summaries[b][est].fom_per_pair) for b in bins]
        mit_vec = [float(per_bin_mitigation[b][est].mitigation_frac) for b in bins]
        mit_err_vec = [float(per_bin_mitigation[b][est].mitigation_frac_err) for b in bins]
        est_dict[est] = {
            "dr1_s1_s4_m": m_vec,
            "dr1_s1_s4_m_err": m_err_vec,
            "dr1_s1_s4_alpha_psf": alpha_vec,
            "dr1_s1_s4_alpha_psf_err": alpha_err_vec,
            "dr1_s1_s4_delta_m_size": dm_size_vec,
            "dr1_s1_s4_delta_m_size_err": dm_size_err_vec,
            "dr1_s1_s4_fom_per_pair": fom_vec,
            "dr1_s1_s4_coshear_mitigation_frac": mit_vec,
            "dr1_s1_s4_coshear_mitigation_frac_err": mit_err_vec,
            "euclid_dr1_blend_prior_kwargs": {
                "dr1_s1_s4_ref": m_vec,
                "alpha_mean": 1.0,
                "alpha_std": float(
                    max(
                        0.10,
                        np.nanmean([
                            e / max(abs(mv), 0.005)
                            for mv, e in zip(m_vec, m_err_vec, strict=True)
                        ]),
                    )
                ),
            },
        }
    table["estimators"] = est_dict
    return table


@dataclass(frozen=True)
class CentroidResult:
    """Output of iterative windowed centroiding + matched-filter detection on one stamp."""

    cy: float
    cx: float
    dy: float
    dx: float
    snr_det: float
    detected: bool
    converged: bool


@dataclass(frozen=True)
class PsfLeakageSummary:
    """Tile-jackknife `+-e_PSF` CRN PSF-ellipticity leakage summary with exact same+sel split."""

    alpha_psf: float
    alpha_psf_err: float
    alpha_1: float
    alpha_2: float
    alpha_same: float
    alpha_same_err: float
    alpha_sel: float
    alpha_sel_err: float
    mean_R: float
    n_pairs_total: int
    det_frac: float
    mean_abs_epsf: float
    jk_alpha: tuple[float, ...] = ()
    jk_alpha_same: tuple[float, ...] = ()
    jk_alpha_sel: tuple[float, ...] = ()


@dataclass(frozen=True)
class PsfLeakageXiBudget:
    """Propagated cosmic-shear `dxi_plus / xi_plus` and coadd B-mode budget from `alpha_PSF`."""

    theta_arcmin: tuple[float, ...]
    dxi_alpha2: tuple[float, ...]
    dxi_2alphabeta: tuple[float, ...]
    dxi_beta2: tuple[float, ...]
    dxi_leakage_only: tuple[float, ...]
    dxi_total: tuple[float, ...]
    frac_dxi_leakage: tuple[float, ...]
    frac_dxi_total: tuple[float, ...]
    max_abs_frac_leakage: float
    max_abs_frac_total: float
    passes_0p3_pct_leakage: bool
    passes_0p3_pct_total: bool
    r_ap_arcmin: tuple[float, ...] = ()
    mx2_leakage: tuple[float, ...] = ()
    mx2_total: tuple[float, ...] = ()


def measure_windowed_centroid(
    image: np.ndarray,
    sigma_sky: float,
    *,
    init_center: tuple[float, float] | None = None,
    mode: str = "round",
    psf_stamp: np.ndarray | None = None,
    filter_sigma_px: float = 1.5,
    window_sigma_px: float = 2.0,
    max_shift_px: float = 3.0,
    n_iter: int = 10,
    detect_snr_thresh: float = 3.5,
    search_radius_px: int = 3,
) -> CentroidResult:
    """Measure a SExtractor-like filtered detection S/N and iterative windowed centroid.

    Supports two detection-filter modes:
    - ``mode="round"``: isotropic Gaussian detection filter (``filter_sigma_px=1.5``,
      matching ShapePipe's ``gauss_3.0_7x7``) followed by iterative Gaussian-windowed
      centroiding (``XWIN_IMAGE``-like, ``window_sigma_px=2.0``) on the stamp.
    - ``mode="psf_matched"``: PSF-matched correlation filter using ``psf_stamp``
      (matching decoupled PSF-matched detection) followed by iterative Gaussian-windowed
      centroiding seeded at the PSF-matched peak.

    Passing an independent-noise realization of the same stamp implements the
    ``decoupled`` (noise-independent) centroiding regime.
    """
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D stamp, got shape {arr.shape}")
    ny, nx = arr.shape
    cy0, cx0 = ((ny - 1) / 2.0, (nx - 1) / 2.0) if init_center is None else (float(init_center[0]), float(init_center[1]))
    sig = max(float(sigma_sky), 1e-12)
    clean = np.where(np.isfinite(arr), arr, 0.0)

    # 1. Detection filter (round Gaussian or PSF-matched kernel)
    if mode == "round":
        rad = max(2, int(np.ceil(3.0 * float(filter_sigma_px))))
        ky, kx = np.mgrid[-rad : rad + 1, -rad : rad + 1]
        kern = np.exp(-0.5 * (ky * ky + kx * kx) / (float(filter_sigma_px) ** 2))
        kern /= np.sum(kern)
    elif mode == "psf_matched":
        if psf_stamp is None:
            raise ValueError("psf_stamp is required when mode='psf_matched'")
        pk = np.asarray(psf_stamp, dtype=np.float64)
        # Crop central 15x15 core around PSF peak to match ShapePipe coadd_psf_map kernel
        py, px = pk.shape
        r_crop = min(7, py // 2, px // 2)
        cy_p, cx_p = py // 2, px // 2
        kern = pk[cy_p - r_crop : cy_p + r_crop + 1, cx_p - r_crop : cx_p + r_crop + 1].copy()
        ksum = float(np.sum(kern))
        if abs(ksum) <= 1e-12:
            raise ValueError("psf_stamp has zero flux in central core")
        kern /= ksum
    else:
        raise ValueError(f"Unknown centroiding mode: {mode!r}")

    filt = ndimage.correlate(clean, kern, mode="constant", cval=0.0)
    sig_filt = sig * float(np.sqrt(np.sum(kern * kern)))

    # Local peak search within search_radius_px of init_center
    iy0 = int(np.clip(np.round(cy0), 0, ny - 1))
    ix0 = int(np.clip(np.round(cx0), 0, nx - 1))
    sr = max(1, int(search_radius_px))
    y_lo, y_hi = max(0, iy0 - sr), min(ny, iy0 + sr + 1)
    x_lo, x_hi = max(0, ix0 - sr), min(nx, ix0 + sr + 1)
    sub = filt[y_lo:y_hi, x_lo:x_hi]
    flat_idx = int(np.argmax(sub))
    py_loc, px_loc = divmod(flat_idx, sub.shape[1])
    pk_y = float(y_lo + py_loc)
    pk_x = float(x_lo + px_loc)
    snr_det = float(sub[py_loc, px_loc] / max(sig_filt, 1e-12))

    # 2. Iterative Gaussian-windowed centroid (XWIN_IMAGE-like) on a compact cutout
    # Use the detection-filtered peak as seed if detected, else init_center
    cy = pk_y if snr_det >= 2.0 else cy0
    cx = pk_x if snr_det >= 2.0 else cx0
    w_sig2 = float(window_sigma_px) ** 2
    cut_r = max(4, int(np.ceil(4.0 * float(window_sigma_px))))
    yc_lo, yc_hi = max(0, iy0 - cut_r), min(ny, iy0 + cut_r + 1)
    xc_lo, xc_hi = max(0, ix0 - cut_r), min(nx, ix0 + cut_r + 1)
    patch = clean[yc_lo:yc_hi, xc_lo:xc_hi]
    yy, xx = np.mgrid[yc_lo:yc_hi, xc_lo:xc_hi]

    converged = False
    for _ in range(max(1, int(n_iter))):
        w = np.exp(-0.5 * ((yy - cy) ** 2 + (xx - cx) ** 2) / w_sig2)
        denom = float(np.sum(w * patch))
        if denom <= 1e-6 * sig:
            break
        dy_step = float(np.sum(w * patch * (yy - cy)) / denom)
        dx_step = float(np.sum(w * patch * (xx - cx)) / denom)
        # SExtractor XWIN factor-of-2 Newton step, softly damped for faint stability
        step_y = np.clip(1.5 * dy_step, -1.0, 1.0)
        step_x = np.clip(1.5 * dx_step, -1.0, 1.0)
        cy_new = cy + step_y
        cx_new = cx + step_x
        if np.hypot(cy_new - cy0, cx_new - cx0) > float(max_shift_px):
            break
        cy, cx = float(cy_new), float(cx_new)
        if np.hypot(step_y, step_x) < 1e-3:
            converged = True
            break

    shift = float(np.hypot(cy - cy0, cx - cx0))
    if not np.isfinite(cy) or not np.isfinite(cx) or shift > float(max_shift_px):
        cy, cx = cy0, cx0
        converged = False

    detected = bool((snr_det >= float(detect_snr_thresh)) and np.isfinite(snr_det))
    return CentroidResult(
        cy=float(cy),
        cx=float(cx),
        dy=float(cy - cy0),
        dx=float(cx - cx0),
        snr_det=snr_det,
        detected=detected,
        converged=converged,
    )


def _split_same_and_sel_diff(
    w_pos: np.ndarray,
    e_pos: np.ndarray,
    w_neg: np.ndarray,
    e_neg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact algebraic split of `0.5 * (w_pos*e_pos - w_neg*e_neg)` into `same + sel`.

    When both arms have finite weights and ellipticities (`w > 0`), uses the exact identity:
      `0.5*(w+ e+ - w- e-) = 0.5 * 0.5*(w+ + w-) * (e+ - e-) + 0.5 * (w+ - w-) * 0.5*(e+ + e-)`.
    When only one arm is valid/selected, the entire difference is attributed to `sel`.
    """
    vp = (w_pos > 0.0) & np.isfinite(e_pos)
    vn = (w_neg > 0.0) & np.isfinite(e_neg)
    both = vp & vn

    wp_c = np.where(vp, w_pos, 0.0)
    wn_c = np.where(vn, w_neg, 0.0)
    ep_c = np.where(vp, e_pos, 0.0)
    en_c = np.where(vn, e_neg, 0.0)

    total = 0.5 * (wp_c * ep_c - wn_c * en_c)
    same = np.where(both, 0.25 * (wp_c + wn_c) * (ep_c - en_c), 0.0)
    sel = total - same
    return same, sel


def measure_psf_leakage_genshear_paired(
    gs_pos: Mapping[str, np.ndarray],
    gs_neg: Mapping[str, np.ndarray],
    pair_id: np.ndarray,
    *,
    e1_psf: np.ndarray,
    e2_psf: np.ndarray,
    tile_id: np.ndarray | None = None,
    det_pos: np.ndarray | None = None,
    det_neg: np.ndarray | None = None,
    n_jackknife: int = 20,
) -> PsfLeakageSummary:
    """Measure `alpha_PSF` for `genshear` from `+-e_PSF` CRN + 90-deg pairs with exact same/sel split."""
    pid = np.asarray(pair_id, dtype=np.int64)
    uniq, first_idx, inv = np.unique(pid, return_index=True, return_inverse=True)
    n_p = len(uniq)
    tid_p = np.asarray(tile_id)[first_idx] if tile_id is not None else None
    blocks, n_jk = _resolve_jk_blocks(uniq, tid_p, n_jackknife)

    ep1_obj = np.asarray(e1_psf, dtype=np.float64)
    ep2_obj = np.asarray(e2_psf, dtype=np.float64)
    d_pos = np.ones(len(pid), dtype=bool) if det_pos is None else np.asarray(det_pos, dtype=bool)
    d_neg = np.ones(len(pid), dtype=bool) if det_neg is None else np.asarray(det_neg, dtype=bool)

    ok_p = (
        d_pos
        & (gs_pos["flags"] == 0)
        & np.isfinite(gs_pos["w"])
        & (gs_pos["w"] > 0.0)
        & np.isfinite(gs_pos["e1"])
        & np.isfinite(gs_pos["e2"])
        & np.isfinite(gs_pos["Rw11"])
        & np.isfinite(gs_pos["Rw22"])
    )
    ok_n = (
        d_neg
        & (gs_neg["flags"] == 0)
        & np.isfinite(gs_neg["w"])
        & (gs_neg["w"] > 0.0)
        & np.isfinite(gs_neg["e1"])
        & np.isfinite(gs_neg["e2"])
        & np.isfinite(gs_neg["Rw11"])
        & np.isfinite(gs_neg["Rw22"])
    )

    wp = np.where(ok_p, gs_pos["w"], 0.0)
    wn = np.where(ok_n, gs_neg["w"], 0.0)
    r11_avg = 0.5 * (np.where(ok_p, gs_pos["Rw11"], 0.0) + np.where(ok_n, gs_neg["Rw11"], 0.0))
    r22_avg = 0.5 * (np.where(ok_p, gs_pos["Rw22"], 0.0) + np.where(ok_n, gs_neg["Rw22"], 0.0))
    w_avg = 0.5 * (wp + wn)

    same1, sel1 = _split_same_and_sel_diff(wp, gs_pos["e1"], wn, gs_neg["e1"])
    same2, sel2 = _split_same_and_sel_diff(wp, gs_pos["e2"], wn, gs_neg["e2"])

    num1_same = np.bincount(inv, weights=ep1_obj * same1, minlength=n_p)
    num1_sel = np.bincount(inv, weights=ep1_obj * sel1, minlength=n_p)
    num2_same = np.bincount(inv, weights=ep2_obj * same2, minlength=n_p)
    num2_sel = np.bincount(inv, weights=ep2_obj * sel2, minlength=n_p)
    den1 = np.bincount(inv, weights=(ep1_obj**2) * r11_avg, minlength=n_p)
    den2 = np.bincount(inv, weights=(ep2_obj**2) * r22_avg, minlength=n_p)
    r_pair = np.bincount(inv, weights=0.5 * (r11_avg + r22_avg), minlength=n_p)
    w_pair = np.bincount(inv, weights=w_avg, minlength=n_p)

    def _eval(mask: np.ndarray) -> tuple[float, float, float, float, float, float]:
        d1 = float(np.sum(den1[mask]))
        d2 = float(np.sum(den2[mask]))
        dtot = d1 + d2
        if abs(dtot) <= 1e-18:
            return (float("nan"),) * 6
        ns_1 = float(np.sum(num1_same[mask]))
        nl_1 = float(np.sum(num1_sel[mask]))
        ns_2 = float(np.sum(num2_same[mask]))
        nl_2 = float(np.sum(num2_sel[mask]))
        a_same = (ns_1 + ns_2) / dtot
        a_sel = (nl_1 + nl_2) / dtot
        a_tot = a_same + a_sel
        a1 = (ns_1 + nl_1) / d1 if abs(d1) > 1e-18 else float("nan")
        a2 = (ns_2 + nl_2) / d2 if abs(d2) > 1e-18 else float("nan")
        wsum = float(np.sum(w_pair[mask]))
        mean_r = float(np.sum(r_pair[mask]) / wsum) if wsum > 1e-12 else float("nan")
        return a_tot, a1, a2, a_same, a_sel, mean_r

    full = _eval(np.ones(n_p, dtype=bool))
    jk = np.empty((n_jk, 6), dtype=np.float64)
    for b in range(n_jk):
        jk[b] = _eval(blocks != b)

    det_frac = float(0.5 * (np.mean(wp > 0.05) + np.mean(wn > 0.05)))
    mean_abs_e = float(np.mean(np.hypot(ep1_obj, ep2_obj)))
    return PsfLeakageSummary(
        alpha_psf=float(full[0]),
        alpha_psf_err=_jk_err(jk[:, 0]),
        alpha_1=float(full[1]),
        alpha_2=float(full[2]),
        alpha_same=float(full[3]),
        alpha_same_err=_jk_err(jk[:, 3]),
        alpha_sel=float(full[4]),
        alpha_sel_err=_jk_err(jk[:, 4]),
        mean_R=float(full[5]),
        n_pairs_total=n_p,
        det_frac=det_frac,
        mean_abs_epsf=mean_abs_e,
        jk_alpha=tuple(float(x) for x in jk[:, 0]),
        jk_alpha_same=tuple(float(x) for x in jk[:, 3]),
        jk_alpha_sel=tuple(float(x) for x in jk[:, 4]),
    )


def measure_psf_leakage_metacal_paired(
    mc_pos: Mapping[str, np.ndarray],
    mc_neg: Mapping[str, np.ndarray],
    pair_id: np.ndarray,
    *,
    size_cut: float,
    e1_psf: np.ndarray,
    e2_psf: np.ndarray,
    tile_id: np.ndarray | None = None,
    det_pos: np.ndarray | None = None,
    det_neg: np.ndarray | None = None,
    snr_cut: float = 10.0,
    size_max: float = 9.0,
    metacal_step: float = 0.01,
    n_jackknife: int = 20,
) -> PsfLeakageSummary:
    """Measure `alpha_PSF` for `ngmix` Metacal from `+-e_PSF` CRN pairs with exact same/sel split."""
    pid = np.asarray(pair_id, dtype=np.int64)
    uniq, first_idx, inv = np.unique(pid, return_index=True, return_inverse=True)
    n_p = len(uniq)
    tid_p = np.asarray(tile_id)[first_idx] if tile_id is not None else None
    blocks_p, n_jk = _resolve_jk_blocks(uniq, tid_p, n_jackknife)
    blocks_obj = blocks_p[inv]

    ep1_obj = np.asarray(e1_psf, dtype=np.float64)
    ep2_obj = np.asarray(e2_psf, dtype=np.float64)
    d_pos = np.ones(len(pid), dtype=bool) if det_pos is None else np.asarray(det_pos, dtype=bool)
    d_neg = np.ones(len(pid), dtype=bool) if det_neg is None else np.asarray(det_neg, dtype=bool)
    dg = 2.0 * float(metacal_step)

    def _valid(mc: Mapping[str, np.ndarray], det_m: np.ndarray) -> np.ndarray:
        return (
            det_m
            & (mc["flags"] == 0)
            & np.isfinite(mc["e1"])
            & np.isfinite(mc["e2"])
            & np.isfinite(mc["e1_1p"])
            & np.isfinite(mc["e1_1m"])
            & np.isfinite(mc["snr"])
            & np.isfinite(mc["Tratio"])
        )

    ok_p = _valid(mc_pos, d_pos)
    ok_n = _valid(mc_neg, d_neg)

    def _inv_var_w(mc: Mapping[str, np.ndarray]) -> np.ndarray:
        err = np.clip(np.where(np.isfinite(mc["e_err"]), mc["e_err"], 0.26), 0.0, 1.0)
        return 1.0 / (0.26**2 + err**2)

    w_iv_p = _inv_var_w(mc_pos)
    w_iv_n = _inv_var_w(mc_neg)

    sel_p_base = ok_p & (mc_pos["snr"] > snr_cut) & (mc_pos["Tratio"] > size_cut) & (mc_pos["Tratio"] < size_max)
    sel_n_base = ok_n & (mc_neg["snr"] > snr_cut) & (mc_neg["Tratio"] > size_cut) & (mc_neg["Tratio"] < size_max)

    def _arm_response(mc: Mapping[str, np.ndarray], ok_m: np.ndarray, w_iv: np.ndarray, obj_m: np.ndarray) -> tuple[float, float]:
        m = ok_m & obj_m
        s0 = m & (mc["snr"] > snr_cut) & (mc["Tratio"] > size_cut) & (mc["Tratio"] < size_max)
        s1p = m & (mc["snr_1p"] > snr_cut) & (mc["Tratio_1p"] > size_cut) & (mc["Tratio_1p"] < size_max)
        s1m = m & (mc["snr_1m"] > snr_cut) & (mc["Tratio_1m"] > size_cut) & (mc["Tratio_1m"] < size_max)
        if int(np.sum(s0)) < 10 or int(np.sum(s1p)) < 10 or int(np.sum(s1m)) < 10:
            return float("nan"), float("nan")
        r11_sh = float(np.average((mc["e1_1p"][s0] - mc["e1_1m"][s0]) / dg, weights=w_iv[s0]))
        r11_sl = float((np.average(mc["e1"][s1p], weights=w_iv[s1p]) - np.average(mc["e1"][s1m], weights=w_iv[s1m])) / dg)
        r11 = r11_sh + r11_sl
        if ("e2_2p" in mc) and ("e2_2m" in mc):
            r22_sh = float(np.average((mc["e2_2p"][s0] - mc["e2_2m"][s0]) / dg, weights=w_iv[s0]))
        else:
            r22_sh = r11_sh
        if ("snr_2p" in mc) and ("Tratio_2p" in mc) and ("snr_2m" in mc) and ("Tratio_2m" in mc):
            s2p = m & (mc["snr_2p"] > snr_cut) & (mc["Tratio_2p"] > size_cut) & (mc["Tratio_2p"] < size_max)
            s2m = m & (mc["snr_2m"] > snr_cut) & (mc["Tratio_2m"] > size_cut) & (mc["Tratio_2m"] < size_max)
            if int(np.sum(s2p)) >= 10 and int(np.sum(s2m)) >= 10:
                r22_sl = float((np.average(mc["e2"][s2p], weights=w_iv[s2p]) - np.average(mc["e2"][s2m], weights=w_iv[s2m])) / dg)
            else:
                r22_sl = r11_sl
        else:
            r22_sl = r11_sl
        return r11, r22_sh + r22_sl

    wp = np.where(sel_p_base, w_iv_p, 0.0)
    wn = np.where(sel_n_base, w_iv_n, 0.0)
    w_avg = 0.5 * (wp + wn)
    same1, sel1 = _split_same_and_sel_diff(wp, mc_pos["e1"], wn, mc_neg["e1"])
    same2, sel2 = _split_same_and_sel_diff(wp, mc_pos["e2"], wn, mc_neg["e2"])

    def _eval(obj_m: np.ndarray) -> tuple[float, float, float, float, float, float]:
        r11_p, r22_p = _arm_response(mc_pos, ok_p, w_iv_p, obj_m)
        r11_n, r22_n = _arm_response(mc_neg, ok_n, w_iv_n, obj_m)
        if not (np.isfinite(r11_p) and np.isfinite(r11_n) and np.isfinite(r22_p) and np.isfinite(r22_n)):
            return (float("nan"),) * 6
        r11 = 0.5 * (r11_p + r11_n)
        r22 = 0.5 * (r22_p + r22_n)
        if abs(r11) <= 1e-6 or abs(r22) <= 1e-6:
            return (float("nan"),) * 6
        d1 = float(np.sum((ep1_obj[obj_m] ** 2) * w_avg[obj_m])) * r11
        d2 = float(np.sum((ep2_obj[obj_m] ** 2) * w_avg[obj_m])) * r22
        dtot = d1 + d2
        if abs(dtot) <= 1e-18:
            return (float("nan"),) * 6
        ns_1 = float(np.sum(ep1_obj[obj_m] * same1[obj_m]))
        nl_1 = float(np.sum(ep1_obj[obj_m] * sel1[obj_m]))
        ns_2 = float(np.sum(ep2_obj[obj_m] * same2[obj_m]))
        nl_2 = float(np.sum(ep2_obj[obj_m] * sel2[obj_m]))
        a_same = (ns_1 + ns_2) / dtot
        a_sel = (nl_1 + nl_2) / dtot
        a_tot = a_same + a_sel
        a1 = (ns_1 + nl_1) / d1 if abs(d1) > 1e-18 else float("nan")
        a2 = (ns_2 + nl_2) / d2 if abs(d2) > 1e-18 else float("nan")
        return a_tot, a1, a2, a_same, a_sel, 0.5 * (r11 + r22)

    full = _eval(np.ones(len(pid), dtype=bool))
    jk = np.empty((n_jk, 6), dtype=np.float64)
    for b in range(n_jk):
        jk[b] = _eval(blocks_obj != b)

    det_frac = float(0.5 * (np.mean(sel_p_base) + np.mean(sel_n_base)))
    mean_abs_e = float(np.mean(np.hypot(ep1_obj, ep2_obj)))
    return PsfLeakageSummary(
        alpha_psf=float(full[0]),
        alpha_psf_err=_jk_err(jk[:, 0]),
        alpha_1=float(full[1]),
        alpha_2=float(full[2]),
        alpha_same=float(full[3]),
        alpha_same_err=_jk_err(jk[:, 3]),
        alpha_sel=float(full[4]),
        alpha_sel_err=_jk_err(jk[:, 4]),
        mean_R=float(full[5]),
        n_pairs_total=n_p,
        det_frac=det_frac,
        mean_abs_epsf=mean_abs_e,
        jk_alpha=tuple(float(x) for x in jk[:, 0]),
        jk_alpha_same=tuple(float(x) for x in jk[:, 3]),
        jk_alpha_sel=tuple(float(x) for x in jk[:, 4]),
    )


def compute_psf_leakage_delta(
    summary_a: PsfLeakageSummary,
    summary_b: PsfLeakageSummary,
) -> dict[str, float]:
    """Correlated tile-jackknife difference `A - B` between two `PsfLeakageSummary` objects."""
    da = float(summary_a.alpha_psf - summary_b.alpha_psf)
    ds = float(summary_a.alpha_same - summary_b.alpha_same)
    dl = float(summary_a.alpha_sel - summary_b.alpha_sel)
    if len(summary_a.jk_alpha) >= 2 and len(summary_a.jk_alpha) == len(summary_b.jk_alpha):
        da_err = _jk_err(np.asarray(summary_a.jk_alpha) - np.asarray(summary_b.jk_alpha))
        ds_err = _jk_err(np.asarray(summary_a.jk_alpha_same) - np.asarray(summary_b.jk_alpha_same))
        dl_err = _jk_err(np.asarray(summary_a.jk_alpha_sel) - np.asarray(summary_b.jk_alpha_sel))
    else:
        da_err = float(np.hypot(summary_a.alpha_psf_err, summary_b.alpha_psf_err))
        ds_err = float(np.hypot(summary_a.alpha_same_err, summary_b.alpha_same_err))
        dl_err = float(np.hypot(summary_a.alpha_sel_err, summary_b.alpha_sel_err))
    z = float(da / da_err) if np.isfinite(da_err) and da_err > 1e-12 else float("nan")
    return {
        "delta_alpha": da,
        "delta_alpha_err": da_err,
        "z_alpha": z,
        "delta_alpha_same": ds,
        "delta_alpha_same_err": ds_err,
        "delta_alpha_sel": dl,
        "delta_alpha_sel_err": dl_err,
    }


def compute_psf_leakage_xi_budget(
    alpha_psf: float,
    theta_arcmin: np.ndarray,
    rho0_xip: np.ndarray,
    rho1_xip: np.ndarray,
    rho2_xip: np.ndarray,
    xi_plus_fid: np.ndarray,
    *,
    beta: float = 1.0,
    budget_frac: float = 0.003,
    r_ap_arcmin: np.ndarray | None = None,
    ep_mx2: np.ndarray | None = None,
    de_mx2: np.ndarray | None = None,
) -> PsfLeakageXiBudget:
    """Propagate `alpha_PSF` through star-only MegaCam `rho_0, rho_1, rho_2` into `dxi_+/xi_+` & `M_x^2`.

    From `delta e = alpha_PSF * e_p + beta * de_p`, the additive shear correlation bias is:
      `dxi_+ = alpha_PSF^2 * rho_0 + 2 * alpha_PSF * beta * rho_2 + beta^2 * rho_1`,
    where `rho_0 = <e_p e_p>`, `rho_1 = <de_p de_p>`, and `rho_2 = <e_p de_p>`.
    """
    a = float(alpha_psf)
    b = float(beta)
    th = np.asarray(theta_arcmin, dtype=np.float64)
    r0 = np.asarray(rho0_xip, dtype=np.float64)
    r1 = np.asarray(rho1_xip, dtype=np.float64)
    r2 = np.asarray(rho2_xip, dtype=np.float64)
    xi = np.asarray(xi_plus_fid, dtype=np.float64)

    t_a2 = (a * a) * r0
    t_2ab = (2.0 * a * b) * r2
    t_b2 = (b * b) * r1
    dxi_leak = t_a2 + t_2ab
    dxi_tot = dxi_leak + t_b2
    frac_leak = dxi_leak / xi
    frac_tot = dxi_tot / xi

    max_leak = float(np.nanmax(np.abs(frac_leak)))
    max_tot = float(np.nanmax(np.abs(frac_tot)))

    if r_ap_arcmin is not None and ep_mx2 is not None and de_mx2 is not None:
        rap = tuple(float(x) for x in np.asarray(r_ap_arcmin, dtype=np.float64))
        m_ep = np.asarray(ep_mx2, dtype=np.float64)
        m_de = np.asarray(de_mx2, dtype=np.float64)
        mx2_leak = tuple(float(x) for x in (a * a) * m_ep)
        mx2_tot = tuple(float(x) for x in ((a * a) * m_ep + (b * b) * m_de))
    else:
        rap, mx2_leak, mx2_tot = (), (), ()

    return PsfLeakageXiBudget(
        theta_arcmin=tuple(float(x) for x in th),
        dxi_alpha2=tuple(float(x) for x in t_a2),
        dxi_2alphabeta=tuple(float(x) for x in t_2ab),
        dxi_beta2=tuple(float(x) for x in t_b2),
        dxi_leakage_only=tuple(float(x) for x in dxi_leak),
        dxi_total=tuple(float(x) for x in dxi_tot),
        frac_dxi_leakage=tuple(float(x) for x in frac_leak),
        frac_dxi_total=tuple(float(x) for x in frac_tot),
        max_abs_frac_leakage=max_leak,
        max_abs_frac_total=max_tot,
        passes_0p3_pct_leakage=bool(max_leak <= float(budget_frac)),
        passes_0p3_pct_total=bool(max_tot <= float(budget_frac)),
        r_ap_arcmin=rap,
        mx2_leakage=mx2_leak,
        mx2_total=mx2_tot,
    )


@dataclass(frozen=True)
class SplitCoaddBackground:
    """Exact orthogonal noise-split decomposition of a real-sky coadd stamp into disjoint sub-coadds."""

    bg_a: np.ndarray
    bg_b: np.ndarray
    sigma_a: float
    sigma_b: float
    frac_a: float
    frac_b: float


def split_coadd_background_orthogonal(
    bg_full: np.ndarray,
    sigma_full: float,
    frac_a: float,
    rng: np.random.Generator,
    *,
    frac_b: float | None = None,
    base_mask: np.ndarray | None = None,
) -> SplitCoaddBackground:
    """Split a real-sky coadd stamp into two noise-independent sub-coadd backgrounds.

    Uses the exact orthogonal Gaussian noise-splitting identity so that:
    1. Real astronomical background structure (neighbors, faint sky) is preserved
       identically in both sub-coadds `bg_a` and `bg_b`.
    2. Sky noise in `bg_a` and `bg_b` has exact variance `sigma_full^2 / frac_a`
       and `sigma_full^2 / frac_b` and **zero covariance** `Cov(n_a, n_b) = 0`.
    3. When `frac_a + frac_b == 1.0`, `frac_a * bg_a + frac_b * bg_b == bg_full`
       to machine precision. When `frac_a + frac_b < 1.0` (e.g., symmetric `2+2`
       out of 5 MegaCam exposures), an independent Gaussian noise field first
       degrades the full coadd to `frac_ab = frac_a + frac_b` before the
       orthogonal split.
    """
    arr = np.asarray(bg_full, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D stamp, got shape {arr.shape}")
    fa = float(frac_a)
    fb = float(1.0 - fa) if frac_b is None else float(frac_b)
    if fa <= 0.0 or fb <= 0.0 or (fa + fb) > 1.0 + 1e-12:
        raise ValueError(f"Invalid exposure fractions: frac_a={fa}, frac_b={fb}")
    sig = max(float(sigma_full), 1e-12)

    f_ab = min(fa + fb, 1.0)
    f_drop = max(0.0, 1.0 - f_ab)
    if f_drop > 1e-12:
        z_drop = rng.normal(0.0, sig, size=arr.shape)
        bg_ab = arr + np.sqrt(f_drop / f_ab) * z_drop
        sig_ab = sig / np.sqrt(f_ab)
    else:
        bg_ab = arr
        sig_ab = sig

    pa = fa / f_ab
    pb = fb / f_ab
    z_orth = rng.normal(0.0, sig_ab, size=arr.shape)
    bg_a = bg_ab + np.sqrt(pb / pa) * z_orth
    bg_b = bg_ab - np.sqrt(pa / pb) * z_orth

    if base_mask is not None:
        bmk = np.asarray(base_mask, dtype=bool)
        bg_a = np.where(bmk, arr, bg_a)
        bg_b = np.where(bmk, arr, bg_b)

    return SplitCoaddBackground(
        bg_a=bg_a.astype(np.float32),
        bg_b=bg_b.astype(np.float32),
        sigma_a=float(sig / np.sqrt(fa)),
        sigma_b=float(sig / np.sqrt(fb)),
        frac_a=fa,
        frac_b=fb,
    )


def combine_cross_coadd_genshear(
    gs_a_from_b: Mapping[str, np.ndarray],
    gs_b_from_a: Mapping[str, np.ndarray],
    *,
    weight_a: float = 0.5,
    weight_b: float = 0.5,
) -> dict[str, np.ndarray]:
    """Combine two cross-coadd `genshear` catalogs (`cen(B)->shape(A)` + `cen(A)->shape(B)`).

    Forms the per-galaxy exposure-weighted average of the weighted ellipticity
    `w * e` and shear response `Rw` from two disjoint, noise-independent half-coadds.
    The returned catalog dictionary has the standard `genshear` keys
    (`e1, e2, w, Rw11, Rw22, flags`) and plugs directly into
    `calibrate_genshear_real_sky` and `measure_psf_leakage_genshear_paired`.
    """
    wa_coef = float(weight_a)
    wb_coef = float(weight_b)
    if wa_coef < 0.0 or wb_coef < 0.0 or (wa_coef + wb_coef) <= 0.0:
        raise ValueError(f"Invalid cross-coadd weights: weight_a={wa_coef}, weight_b={wb_coef}")

    def _valid(d: Mapping[str, np.ndarray]) -> np.ndarray:
        return (
            (d["flags"] == 0)
            & np.isfinite(d["w"])
            & (d["w"] > 0.0)
            & np.isfinite(d["e1"])
            & np.isfinite(d["e2"])
            & np.isfinite(d["Rw11"])
            & np.isfinite(d["Rw22"])
        )

    ok_a = _valid(gs_a_from_b)
    ok_b = _valid(gs_b_from_a)
    wa = np.where(ok_a, wa_coef * gs_a_from_b["w"], 0.0)
    wb = np.where(ok_b, wb_coef * gs_b_from_a["w"], 0.0)
    w_tot = wa + wb

    we1 = wa * np.where(ok_a, gs_a_from_b["e1"], 0.0) + wb * np.where(ok_b, gs_b_from_a["e1"], 0.0)
    we2 = wa * np.where(ok_a, gs_a_from_b["e2"], 0.0) + wb * np.where(ok_b, gs_b_from_a["e2"], 0.0)
    rw11 = np.where(ok_a, wa_coef * gs_a_from_b["Rw11"], 0.0) + np.where(ok_b, wb_coef * gs_b_from_a["Rw11"], 0.0)
    rw22 = np.where(ok_a, wa_coef * gs_a_from_b["Rw22"], 0.0) + np.where(ok_b, wb_coef * gs_b_from_a["Rw22"], 0.0)

    has_any = w_tot > 0.0
    e1 = np.where(has_any, we1 / np.where(has_any, w_tot, 1.0), np.nan)
    e2 = np.where(has_any, we2 / np.where(has_any, w_tot, 1.0), np.nan)
    flags = np.where(has_any, 0, 1).astype(np.int32)
    return {
        "e1": e1,
        "e2": e2,
        "w": w_tot,
        "Rw11": rw11,
        "Rw22": rw22,
        "flags": flags,
    }


def simulate_external_band_centroid(
    gal_im_ext: np.ndarray,
    sigma_sky_r: float,
    gain_r: float,
    *,
    snr_ratio: float,
    astrom_sigma_px: float,
    init_center: tuple[float, float],
    rng: np.random.Generator,
    detect_snr_thresh: float = 6.5,
) -> CentroidResult:
    """Simulate an independent-band (`u/g/i/z` or Euclid VIS) decoupled centroid.

    Draws an independent sky+shot noise realization scaled by `1 / snr_ratio`
    relative to the MegaCam `r`-band noise, measures an iterative round
    Gaussian-windowed centroid, and adds an independent isotropic 2D Gaussian
    astrometric/color-gradient registration jitter with per-axis RMS
    `astrom_sigma_px`.
    """
    sr = float(snr_ratio)
    if sr <= 0.0:
        raise ValueError(f"snr_ratio must be > 0, got {sr}")
    sig_ext = max(float(sigma_sky_r), 1e-12) / sr
    gn_ext = max(float(gain_r), 1.0) * (sr * sr)
    gal = np.asarray(gal_im_ext, dtype=np.float64)

    sky_ext = rng.normal(0.0, sig_ext, size=gal.shape)
    shot_ext = rng.normal(0.0, 1.0, size=gal.shape) * np.sqrt(np.maximum(gal, 0.0) / gn_ext)
    comb_ext = (gal + sky_ext + shot_ext).astype(np.float32)

    cres = measure_windowed_centroid(
        comb_ext,
        sig_ext,
        init_center=init_center,
        mode="round",
        detect_snr_thresh=detect_snr_thresh,
    )
    ast = max(float(astrom_sigma_px), 0.0)
    if ast > 0.0:
        dy_ast = float(rng.normal(0.0, ast))
        dx_ast = float(rng.normal(0.0, ast))
    else:
        dy_ast, dx_ast = 0.0, 0.0

    cy = cres.cy + dy_ast
    cx = cres.cx + dx_ast
    cy0, cx0 = float(init_center[0]), float(init_center[1])
    return CentroidResult(
        cy=float(cy),
        cx=float(cx),
        dy=float(cy - cy0),
        dx=float(cx - cx0),
        snr_det=cres.snr_det,
        detected=cres.detected,
        converged=cres.converged,
    )
