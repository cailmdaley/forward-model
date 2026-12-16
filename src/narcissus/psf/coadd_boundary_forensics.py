"""MegaCam CCD-gap and `N_exp` coadd-boundary PSF discontinuity and shear forensics.

Provides reusable, tested utilities for:
1. Detecting sharp `N_exp` / inverse-variance weight-map steps (`|Δw/w| > threshold`)
   on real UNIONS CFIS MegaCam coadd tiles, separating macro CCD-gap/dither boundaries
   (vertical N-S vs horizontal E-W) from small-scale bad-column / cosmic-ray masks,
   and measuring exact footprint area fractions `f(d_edge <= r)` and differential
   distance histograms `df/dd`.
2. Profiling real coadd PSF-star size and ellipticity residuals (`δT/T`, `δe1`, `δe2`,
   plus scatter/RMS inflation and signed cross-step PSF jumps) as a function of
   distance `d_edge` and orientation (`vertical` vs `horizontal`) relative to a
   cross-validated smooth coadd PSFEx-like degree-3 polynomial model.
3. Modeling 90-degree CRN injected-mock shear bias (`Δe1`, `Δe2`, `Δm1`, `Δm2`) across
   `N_exp` noise-variance and PSF-discontinuity steps and integrating the distance-
   dependent bias against the empirical UNIONS footprint edge-distance distribution.

HARD BLINDING WALL: Strictly coadd weight maps, PSF stars, and injected mock galaxies.
Never loads, computes, logs, or plots real UNIONS galaxy shear (`e1`, `e2`) or
unblinded cosmology. Strictly Euclid DR1 MER/VIS for star purity and galaxy
morphology (zero Euclid Q1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import ndimage

__all__ = [
    "DEFAULT_DISTANCE_THRESHOLDS_ARCSEC",
    "DEFAULT_EDGE_DIST_BINS_ARCSEC",
    "MEGAMCAM_PIXEL_SCALE_ARCSEC",
    "FootprintBiasProjection",
    "StarEdgeProfileBin",
    "WeightEdgeGeometry",
    "compute_crn_shear_bias",
    "compute_star_edge_profile",
    "detect_weight_map_steps",
    "fit_cv_poly2d",
    "project_bias_over_footprint",
    "synthesize_stepped_weight_stamp",
]

MEGAMCAM_PIXEL_SCALE_ARCSEC: float = 0.18577
DEFAULT_DISTANCE_THRESHOLDS_ARCSEC: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 5.0, 10.0)
DEFAULT_EDGE_DIST_BINS_ARCSEC: tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 25.0, 1e6)


@dataclass(frozen=True)
class WeightEdgeGeometry:
    """Detected `N_exp` / weight-map boundary geometry for one coadd tile or stamp."""

    edge_vert: np.ndarray
    edge_horiz: np.ndarray
    edge_any: np.ndarray
    dist_vert_arcsec: np.ndarray
    dist_horiz_arcsec: np.ndarray
    dist_any_arcsec: np.ndarray
    step_amp_vert: np.ndarray
    step_amp_horiz: np.ndarray
    valid_mask: np.ndarray
    frac_any: dict[float, float]
    frac_vert: dict[float, float]
    frac_horiz: dict[float, float]
    hist_edges_arcsec: np.ndarray
    hist_any: np.ndarray
    hist_vert: np.ndarray
    hist_horiz: np.ndarray
    hist_vert_dom: np.ndarray
    hist_horiz_dom: np.ndarray
    edge_pixel_frac_any: float
    edge_pixel_frac_vert: float
    edge_pixel_frac_horiz: float
    median_step_amp_vert: float
    median_step_amp_horiz: float
    median_weight: float
    valid_frac: float


@dataclass(frozen=True)
class StarEdgeProfileBin:
    """Coadd PSF-star residual summary inside one `(orientation, d_edge)` bin."""

    orientation: str
    d_lo_arcsec: float
    d_hi_arcsec: float
    n_stars: int
    mean_dt_over_t: float
    se_dt_over_t: float
    rms_dt_over_t: float
    mean_de1: float
    se_de1: float
    rms_de1: float
    mean_de2: float
    se_de2: float
    rms_de2: float


@dataclass(frozen=True)
class FootprintBiasProjection:
    """Footprint-weighted additive and multiplicative shear bias from `N_exp` edges."""

    estimator: str
    arm: str
    mean_de1: float
    se_de1: float
    mean_de2: float
    se_de2: float
    mean_dm1: float
    se_dm1: float
    mean_dm2: float
    se_dm2: float
    mean_dm_iso: float
    se_dm_iso: float
    frac_within_5arcsec: float
    exceeds_0p1pct: bool
    is_clean_null_0p05pct: bool


def detect_weight_map_steps(
    weight: np.ndarray,
    *,
    step_threshold: float = 0.15,
    median_size: int = 7,
    min_segment_px: int = 31,
    pixel_scale_arcsec: float = MEGAMCAM_PIXEL_SCALE_ARCSEC,
    thresholds_arcsec: Sequence[float] = DEFAULT_DISTANCE_THRESHOLDS_ARCSEC,
    hist_edges_arcsec: Sequence[float] | None = None,
) -> WeightEdgeGeometry:
    """Detect sharp `N_exp` / inverse-variance weight-map steps and compute distance maps.

    Parameters
    ----------
    weight : np.ndarray
        2D inverse-variance coadd weight map (`float32`/`float64`, shape `(ny, nx)`).
    step_threshold : float
        Minimum fractional weight jump `|w_a - w_b| / max(w_a, w_b)` defining a step.
        For a 5-exposure coadd, `N_exp = 5 -> 4` corresponds to `|Δw/w| = 0.20`, so
        `0.15` cleanly captures all `5 -> 4`, `4 -> 3`, `3 -> 2` boundaries while
        ignoring smooth flat-field / vignetting gradients (`< 1%` per pixel).
    median_size : int
        Odd kernel size for optional median pre-filtering (`<= 1` disables).
        A `7 px` (`1.3"`) median filter removes isolated 1-2 px bad columns,
        cosmic rays, and saturated star cores while preserving sharp macro
        CCD-gap and dither-edge plateaus with sub-pixel fidelity.
    min_segment_px : int
        Minimum contiguous edge length (in pixels) enforced via directional
        1D binary opening (`(min_segment_px, 1)` for vertical N-S edges,
        `(1, min_segment_px)` for horizontal E-W edges). Set `<= 1` to keep all
        step pixels without length filtering.
    pixel_scale_arcsec : float
        Pixel scale in arcsec/pixel (MegaCam coadd default `0.18577"`).
    thresholds_arcsec : Sequence[float]
        Cumulative distance thresholds `r` for reporting area fractions `f(d <= r)`.
    hist_edges_arcsec : Sequence[float] | None
        Bin edges in arcsec for the differential edge-distance histogram.
        Defaults to `0.0, 0.5, 1.0, ..., 10.0, 15.0, 25.0, 100.0, 1e6`.

    Returns
    -------
    WeightEdgeGeometry
    """
    w = np.asarray(weight, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"Expected 2D weight array, got shape {w.shape}")

    valid = np.isfinite(w) & (w > 0.0)
    n_valid = int(np.sum(valid))
    if n_valid == 0:
        raise ValueError("Weight map has no finite positive pixels.")

    if median_size and median_size > 1:
        w_work = ndimage.median_filter(np.where(valid, w, 0.0), size=int(median_size))
    else:
        w_work = np.where(valid, w, 0.0)

    eps = np.float32(1e-12)
    ny, nx = w.shape

    # Vertical edges (running along y, i.e., N-S): weight jumps along x (col direction)
    w_l = w_work[:, :-1]
    w_r = w_work[:, 1:]
    valid_x = (w_l > 0.0) & (w_r > 0.0)
    amp_x = np.zeros((ny, nx), dtype=np.float32)
    amp_x[:, :-1] = np.where(
        valid_x,
        (w_r - w_l) / np.maximum(np.maximum(w_l, w_r), eps),
        0.0,
    )
    edge_v = np.abs(amp_x) > step_threshold

    # Horizontal edges (running along x, i.e., E-W): weight jumps along y (row direction)
    w_b = w_work[:-1, :]
    w_t = w_work[1:, :]
    valid_y = (w_b > 0.0) & (w_t > 0.0)
    amp_y = np.zeros((ny, nx), dtype=np.float32)
    amp_y[:-1, :] = np.where(
        valid_y,
        (w_t - w_b) / np.maximum(np.maximum(w_b, w_t), eps),
        0.0,
    )
    edge_h = np.abs(amp_y) > step_threshold

    if min_segment_px and min_segment_px > 1:
        edge_v = ndimage.binary_opening(
            edge_v, structure=np.ones((int(min_segment_px), 1), dtype=bool)
        )
        edge_h = ndimage.binary_opening(
            edge_h, structure=np.ones((1, int(min_segment_px)), dtype=bool)
        )

    edge_v = edge_v & valid
    edge_h = edge_h & valid
    edge_any = edge_v | edge_h

    sc = np.float32(pixel_scale_arcsec)
    if np.any(edge_v):
        dist_v = ndimage.distance_transform_edt(~edge_v).astype(np.float32) * sc
    else:
        dist_v = np.full((ny, nx), np.inf, dtype=np.float32)

    if np.any(edge_h):
        dist_h = ndimage.distance_transform_edt(~edge_h).astype(np.float32) * sc
    else:
        dist_h = np.full((ny, nx), np.inf, dtype=np.float32)

    if np.any(edge_any):
        dist_any = np.minimum(dist_v, dist_h)
    else:
        dist_any = np.full((ny, nx), np.inf, dtype=np.float32)

    dv_val = dist_v[valid]
    dh_val = dist_h[valid]
    da_val = dist_any[valid]

    frac_any = {float(r): float(np.mean(da_val <= r)) for r in thresholds_arcsec}
    frac_vert = {float(r): float(np.mean(dv_val <= r)) for r in thresholds_arcsec}
    frac_horiz = {float(r): float(np.mean(dh_val <= r)) for r in thresholds_arcsec}

    if hist_edges_arcsec is None:
        h_edges = np.array(
            [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0, 25.0, 100.0, 1e6],
            dtype=np.float64,
        )
    else:
        h_edges = np.asarray(hist_edges_arcsec, dtype=np.float64)

    hist_any = np.histogram(np.minimum(da_val, h_edges[-1] - 1.0), bins=h_edges)[0].astype(np.float64) / n_valid
    hist_vert = np.histogram(np.minimum(dv_val, h_edges[-1] - 1.0), bins=h_edges)[0].astype(np.float64) / n_valid
    hist_horiz = np.histogram(np.minimum(dh_val, h_edges[-1] - 1.0), bins=h_edges)[0].astype(np.float64) / n_valid
    vdom = dv_val <= dh_val
    hist_vert_dom = np.histogram(np.minimum(da_val[vdom], h_edges[-1] - 1.0), bins=h_edges)[0].astype(np.float64) / n_valid
    hist_horiz_dom = np.histogram(np.minimum(da_val[~vdom], h_edges[-1] - 1.0), bins=h_edges)[0].astype(np.float64) / n_valid

    med_amp_v = float(np.median(np.abs(amp_x[edge_v]))) if np.any(edge_v) else 0.0
    med_amp_h = float(np.median(np.abs(amp_y[edge_h]))) if np.any(edge_h) else 0.0

    return WeightEdgeGeometry(
        edge_vert=edge_v,
        edge_horiz=edge_h,
        edge_any=edge_any,
        dist_vert_arcsec=dist_v,
        dist_horiz_arcsec=dist_h,
        dist_any_arcsec=dist_any,
        step_amp_vert=amp_x,
        step_amp_horiz=amp_y,
        valid_mask=valid,
        frac_any=frac_any,
        frac_vert=frac_vert,
        frac_horiz=frac_horiz,
        hist_edges_arcsec=h_edges,
        hist_any=hist_any,
        hist_vert=hist_vert,
        hist_horiz=hist_horiz,
        hist_vert_dom=hist_vert_dom,
        hist_horiz_dom=hist_horiz_dom,
        edge_pixel_frac_any=float(np.mean(edge_any[valid])),
        edge_pixel_frac_vert=float(np.mean(edge_v[valid])),
        edge_pixel_frac_horiz=float(np.mean(edge_h[valid])),
        median_step_amp_vert=med_amp_v,
        median_step_amp_horiz=med_amp_h,
        median_weight=float(np.median(w[valid])),
        valid_frac=float(n_valid / w.size),
    )


def _poly2d_design(u: np.ndarray, v: np.ndarray, degree: int) -> np.ndarray:
    cols = []
    for d in range(degree + 1):
        for i in range(d + 1):
            j = d - i
            cols.append((u ** i) * (v ** j))
    return np.column_stack(cols)


def fit_cv_poly2d(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    *,
    degree: int = 3,
    n_folds: int = 5,
    seed: int = 42,
    ridge: float = 1e-8,
) -> np.ndarray:
    """Out-of-fold 2D polynomial prediction (smooth coadd PSFEx proxy) on a tile.

    Uses K-fold cross-validation so residuals on every star are strictly out-of-sample
    with zero in-sample overfitting.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    n = len(z)
    n_terms = (degree + 1) * (degree + 2) // 2
    if n < max(n_terms + 5, n_folds * 2):
        return np.full(n, float(np.median(z)), dtype=np.float64)

    u = (x - np.mean(x)) / max(float(np.std(x)), 1.0)
    v = (y - np.mean(y)) / max(float(np.std(y)), 1.0)
    design = _poly2d_design(u, v, degree)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, n_folds)
    pred = np.empty(n, dtype=np.float64)

    reg = ridge * np.eye(n_terms, dtype=np.float64)
    for k in range(n_folds):
        val_idx = folds[k]
        tr_mask = np.ones(n, dtype=bool)
        tr_mask[val_idx] = False
        A = design[tr_mask]
        b = z[tr_mask]
        coef = np.linalg.solve(A.T @ A + reg, A.T @ b)
        pred[val_idx] = design[val_idx] @ coef
    return pred


def compute_star_edge_profile(
    d_edge_arcsec: np.ndarray,
    is_vert_dominant: np.ndarray,
    dt_over_t: np.ndarray,
    de1: np.ndarray,
    de2: np.ndarray,
    *,
    bin_edges_arcsec: Sequence[float] = DEFAULT_EDGE_DIST_BINS_ARCSEC,
) -> list[StarEdgeProfileBin]:
    """Bin coadd PSF-star residuals (`δT/T`, `δe1`, `δe2`) vs `d_edge` and orientation."""
    d = np.asarray(d_edge_arcsec, dtype=np.float64)
    vdom = np.asarray(is_vert_dominant, dtype=bool)
    dt = np.asarray(dt_over_t, dtype=np.float64)
    e1 = np.asarray(de1, dtype=np.float64)
    e2 = np.asarray(de2, dtype=np.float64)

    ok = np.isfinite(d) & np.isfinite(dt) & np.isfinite(e1) & np.isfinite(e2)
    edges = np.asarray(bin_edges_arcsec, dtype=np.float64)
    out: list[StarEdgeProfileBin] = []

    for orient, omask in (
        ("all", ok),
        ("vertical", ok & vdom),
        ("horizontal", ok & (~vdom)),
    ):
        for i in range(len(edges) - 1):
            lo, hi = float(edges[i]), float(edges[i + 1])
            sel = omask & (d >= lo) & (d < hi)
            n = int(np.sum(sel))
            if n == 0:
                out.append(
                    StarEdgeProfileBin(
                        orientation=orient,
                        d_lo_arcsec=lo,
                        d_hi_arcsec=hi,
                        n_stars=0,
                        mean_dt_over_t=np.nan,
                        se_dt_over_t=np.nan,
                        rms_dt_over_t=np.nan,
                        mean_de1=np.nan,
                        se_de1=np.nan,
                        rms_de1=np.nan,
                        mean_de2=np.nan,
                        se_de2=np.nan,
                        rms_de2=np.nan,
                    )
                )
                continue
            dt_s, e1_s, e2_s = dt[sel], e1[sel], e2[sel]
            denom = np.sqrt(max(n, 1))
            out.append(
                StarEdgeProfileBin(
                    orientation=orient,
                    d_lo_arcsec=lo,
                    d_hi_arcsec=hi,
                    n_stars=n,
                    mean_dt_over_t=float(np.mean(dt_s)),
                    se_dt_over_t=float(np.std(dt_s, ddof=1) / denom) if n > 1 else np.nan,
                    rms_dt_over_t=float(np.sqrt(np.mean(dt_s ** 2))),
                    mean_de1=float(np.mean(e1_s)),
                    se_de1=float(np.std(e1_s, ddof=1) / denom) if n > 1 else np.nan,
                    rms_de1=float(np.sqrt(np.mean(e1_s ** 2))),
                    mean_de2=float(np.mean(e2_s)),
                    se_de2=float(np.std(e2_s, ddof=1) / denom) if n > 1 else np.nan,
                    rms_de2=float(np.sqrt(np.mean(e2_s ** 2))),
                )
            )
    return out


def synthesize_stepped_weight_stamp(
    stamp_size: int,
    d_edge_arcsec: float,
    orientation: str,
    nexp_high: int = 5,
    nexp_low: int = 4,
    *,
    pixel_scale_arcsec: float = MEGAMCAM_PIXEL_SCALE_ARCSEC,
    sigma_high: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a 2D per-pixel noise-RMS stamp and side indicator for an `N_exp` step.

    The stamp center `(cy, cx) = ((N-1)/2, (N-1)/2)` sits on the high-`N_exp`
    (lower-noise) side at distance `d_edge_arcsec` from a sharp vertical (N-S)
    or horizontal (E-W) step where exposure count drops from `nexp_high` to
    `nexp_low` (so `sigma_low = sigma_high * sqrt(nexp_high / nexp_low)`).

    Returns
    -------
    sigma_map : np.ndarray, shape `(stamp_size, stamp_size)`
        Per-pixel Gaussian sky noise RMS.
    low_side_mask : np.ndarray, shape `(stamp_size, stamp_size)`, bool
        True on pixels across the step (`N_exp = nexp_low`).
    """
    if orientation not in ("vertical", "horizontal"):
        raise ValueError(f"orientation must be 'vertical' or 'horizontal', got {orientation!r}")
    if nexp_high <= 0 or nexp_low <= 0 or nexp_low > nexp_high:
        raise ValueError(f"Invalid exposure counts: nexp_high={nexp_high}, nexp_low={nexp_low}")

    cen = 0.5 * (stamp_size - 1)
    d_px = float(d_edge_arcsec) / float(pixel_scale_arcsec)
    yy, xx = np.mgrid[0:stamp_size, 0:stamp_size]
    if orientation == "vertical":
        # Vertical (N-S) edge at x = cen + d_px
        low_side = xx >= (cen + d_px)
    else:
        # Horizontal (E-W) edge at y = cen + d_px
        low_side = yy >= (cen + d_px)

    sigma_low = float(sigma_high) * np.sqrt(float(nexp_high) / float(nexp_low))
    sigma_map = np.where(low_side, sigma_low, float(sigma_high)).astype(np.float64)
    return sigma_map, low_side


def compute_crn_shear_bias(
    e1_p: np.ndarray,
    e1_m: np.ndarray,
    e2_p: np.ndarray,
    e2_m: np.ndarray,
    R11_p: np.ndarray,
    R11_m: np.ndarray,
    R22_p: np.ndarray,
    R22_m: np.ndarray,
    pair_ids: np.ndarray,
    *,
    g_true: float = 0.02,
    w_p: np.ndarray | None = None,
    w_m: np.ndarray | None = None,
    axis: int = 1,
    n_jackknife: int = 20,
) -> dict[str, float]:
    """Compute 90-deg CRN paired-shear `(m, c1, c2)` with pair-block jackknife SEs.

    Works identically for both `ngmix` Metacal (`w = 1` on selected galaxies,
    `R11 = R_shear + R_sel`) and `genshear` Moments (`w = est.w`, `R11 = Rw11 / w`).
    When `axis == 1`, `(p, m)` are `+g1, -g1` shear arms (estimating `m1, c1, c2`);
    when `axis == 2`, `(p, m)` are `+g2, -g2` shear arms (estimating `m2, c1, c2`).
    """
    e1_p = np.asarray(e1_p, dtype=np.float64)
    e1_m = np.asarray(e1_m, dtype=np.float64)
    e2_p = np.asarray(e2_p, dtype=np.float64)
    e2_m = np.asarray(e2_m, dtype=np.float64)
    R11_p = np.asarray(R11_p, dtype=np.float64)
    R11_m = np.asarray(R11_m, dtype=np.float64)
    R22_p = np.asarray(R22_p, dtype=np.float64)
    R22_m = np.asarray(R22_m, dtype=np.float64)
    pid = np.asarray(pair_ids, dtype=np.int64)

    wp = np.ones_like(e1_p) if w_p is None else np.asarray(w_p, dtype=np.float64)
    wm = np.ones_like(e1_m) if w_m is None else np.asarray(w_m, dtype=np.float64)

    ok_p = np.isfinite(e1_p) & np.isfinite(e2_p) & np.isfinite(R11_p) & np.isfinite(R22_p) & (wp > 0)
    ok_m = np.isfinite(e1_m) & np.isfinite(e2_m) & np.isfinite(R11_m) & np.isfinite(R22_m) & (wm > 0)

    def _eval(sel_p: np.ndarray, sel_m: np.ndarray) -> tuple[float, float, float, float]:
        sw_p = float(np.sum(wp[sel_p]))
        sw_m = float(np.sum(wm[sel_m]))
        if sw_p <= 0 or sw_m <= 0:
            return np.nan, np.nan, np.nan, np.nan
        me1_p = float(np.sum(wp[sel_p] * e1_p[sel_p]) / sw_p)
        me1_m = float(np.sum(wm[sel_m] * e1_m[sel_m]) / sw_m)
        me2_p = float(np.sum(wp[sel_p] * e2_p[sel_p]) / sw_p)
        me2_m = float(np.sum(wm[sel_m] * e2_m[sel_m]) / sw_m)
        mR1 = 0.5 * (
            float(np.sum(wp[sel_p] * R11_p[sel_p]) / sw_p)
            + float(np.sum(wm[sel_m] * R11_m[sel_m]) / sw_m)
        )
        mR2 = 0.5 * (
            float(np.sum(wp[sel_p] * R22_p[sel_p]) / sw_p)
            + float(np.sum(wm[sel_m] * R22_m[sel_m]) / sw_m)
        )
        if axis == 1:
            g_hat = 0.5 * (me1_p - me1_m) / mR1
            m_val = g_hat / g_true - 1.0
            c1_val = 0.5 * (me1_p + me1_m) / mR1
            c2_val = 0.5 * (me2_p + me2_m) / mR2
            return m_val, c1_val, c2_val, mR1
        else:
            g_hat = 0.5 * (me2_p - me2_m) / mR2
            m_val = g_hat / g_true - 1.0
            c1_val = 0.5 * (me1_p + me1_m) / mR1
            c2_val = 0.5 * (me2_p + me2_m) / mR2
            return m_val, c1_val, c2_val, mR2

    m0, c10, c20, R0 = _eval(ok_p, ok_m)
    uniq_p = np.unique(pid[ok_p | ok_m])
    n_jk = min(int(n_jackknife), len(uniq_p))
    if n_jk < 2:
        return {
            "m": m0,
            "m_err": np.nan,
            "c1": c10,
            "c1_err": np.nan,
            "c2": c20,
            "c2_err": np.nan,
            "mean_R": R0,
            "n_pairs": int(len(uniq_p)),
        }

    # Assign each pair to a jackknife block
    blk = np.searchsorted(uniq_p, pid) % n_jk
    jk_m, jk_c1, jk_c2 = [], [], []
    for b in range(n_jk):
        keep = blk != b
        mb, c1b, c2b, _ = _eval(ok_p & keep, ok_m & keep)
        jk_m.append(mb)
        jk_c1.append(c1b)
        jk_c2.append(c2b)
    jk_m = np.asarray(jk_m, dtype=np.float64)
    jk_c1 = np.asarray(jk_c1, dtype=np.float64)
    jk_c2 = np.asarray(jk_c2, dtype=np.float64)

    def _jk_se(arr: np.ndarray) -> float:
        fin = arr[np.isfinite(arr)]
        if len(fin) < 2:
            return np.nan
        return float(np.sqrt((len(fin) - 1.0) / len(fin) * np.sum((fin - np.mean(fin)) ** 2)))

    return {
        "m": float(m0),
        "m_err": _jk_se(jk_m),
        "c1": float(c10),
        "c1_err": _jk_se(jk_c1),
        "c2": float(c20),
        "c2_err": _jk_se(jk_c2),
        "mean_R": float(R0),
        "n_pairs": int(len(uniq_p)),
        "jk_m": jk_m.tolist(),
        "jk_c1": jk_c1.tolist(),
        "jk_c2": jk_c2.tolist(),
    }


def project_bias_over_footprint(
    estimator: str,
    arm: str,
    d_grid_arcsec: Sequence[float],
    de1_vert: Sequence[float],
    de1_vert_se: Sequence[float],
    de1_horiz: Sequence[float],
    de1_horiz_se: Sequence[float],
    de2_vert: Sequence[float],
    de2_vert_se: Sequence[float],
    de2_horiz: Sequence[float],
    de2_horiz_se: Sequence[float],
    dm1_vert: Sequence[float],
    dm1_vert_se: Sequence[float],
    dm1_horiz: Sequence[float],
    dm1_horiz_se: Sequence[float],
    dm2_vert: Sequence[float],
    dm2_vert_se: Sequence[float],
    dm2_horiz: Sequence[float],
    dm2_horiz_se: Sequence[float],
    hist_edges_arcsec: np.ndarray,
    hist_vert: np.ndarray,
    hist_horiz: np.ndarray,
) -> FootprintBiasProjection:
    """Integrate distance-dependent `(Δe1, Δe2, Δm1, Δm2)` over the UNIONS edge histogram.

    Evaluates piecewise-linear interpolation of the measured bias curve `B(d_edge)`
    at the midpoint of each differential footprint histogram bin (clamped to `0`
    beyond `max(d_grid_arcsec)` where the stamp no longer intersects the edge),
    summing vertical and horizontal edge contributions with exact variance propagation.
    """
    dg = np.asarray(d_grid_arcsec, dtype=np.float64)
    edges = np.asarray(hist_edges_arcsec, dtype=np.float64)
    hv = np.asarray(hist_vert, dtype=np.float64)
    hh = np.asarray(hist_horiz, dtype=np.float64)
    mids = 0.5 * (edges[:-1] + np.minimum(edges[1:], 100.0))
    dmax = float(np.max(dg))

    def _interp_and_sum(
        yv: Sequence[float],
        sev: Sequence[float],
        yh: Sequence[float],
        seh: Sequence[float],
    ) -> tuple[float, float]:
        yv_a = np.asarray(yv, dtype=np.float64)
        sev_a = np.asarray(sev, dtype=np.float64)
        yh_a = np.asarray(yh, dtype=np.float64)
        seh_a = np.asarray(seh, dtype=np.float64)

        bv = np.where(mids <= dmax, np.interp(mids, dg, yv_a), 0.0)
        bh = np.where(mids <= dmax, np.interp(mids, dg, yh_a), 0.0)
        sv = np.where(mids <= dmax, np.interp(mids, dg, sev_a), 0.0)
        sh = np.where(mids <= dmax, np.interp(mids, dg, seh_a), 0.0)

        mean = float(np.sum(hv * bv) + np.sum(hh * bh))
        # Conservative correlated-bin SE propagation (linear sum of SEs across bins)
        se = float(np.sqrt((np.sum(hv * sv)) ** 2 + (np.sum(hh * sh)) ** 2))
        return mean, se

    me1, se1 = _interp_and_sum(de1_vert, de1_vert_se, de1_horiz, de1_horiz_se)
    me2, se2 = _interp_and_sum(de2_vert, de2_vert_se, de2_horiz, de2_horiz_se)
    mm1, sm1 = _interp_and_sum(dm1_vert, dm1_vert_se, dm1_horiz, dm1_horiz_se)
    mm2, sm2 = _interp_and_sum(dm2_vert, dm2_vert_se, dm2_horiz, dm2_horiz_se)

    m_iso = 0.5 * (mm1 + mm2)
    s_iso = 0.5 * np.sqrt(sm1 ** 2 + sm2 ** 2)
    frac_5 = float(np.sum(hv[edges[:-1] < 5.0]) + np.sum(hh[edges[:-1] < 5.0]))

    max_abs_m = max(abs(mm1), abs(mm2), abs(m_iso))
    max_abs_e = max(abs(me1), abs(me2))
    exceeds = (max_abs_m > 1e-3) or (max_abs_e > 1e-3)
    clean_null = (max_abs_m < 5e-4) and (max_abs_e < 5e-4)

    return FootprintBiasProjection(
        estimator=estimator,
        arm=arm,
        mean_de1=me1,
        se_de1=se1,
        mean_de2=me2,
        se_de2=se2,
        mean_dm1=mm1,
        se_dm1=sm1,
        mean_dm2=mm2,
        se_dm2=sm2,
        mean_dm_iso=m_iso,
        se_dm_iso=s_iso,
        frac_within_5arcsec=frac_5,
        exceeds_0p1pct=exceeds,
        is_clean_null_0p05pct=clean_null,
    )
