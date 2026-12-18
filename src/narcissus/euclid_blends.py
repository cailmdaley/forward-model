"""Euclid DR1 MER/VIS (0.16") x UNIONS (0.7") unrecognized-blend forensics & shear-bias forecast.

Strictly blind single-object, star-galaxy, and mock image-simulation utilities:
- Never computes galaxy-galaxy 2-point shear correlations (xi_pm, E_n, C_ell^EE) or cosmology.
- Provides exact spherical cross-matching and unrecognized-blend classification against
  high-resolution space-based truth (Euclid DR1 MER/VIS).
- Provides strictly blind single-object PSF leakage regression (alpha_blend vs alpha_iso)
  with tile/patch delete-one jackknife uncertainties.
- Provides Poisson sky baseline and small-scale angular clustering excess (1 + w(theta)).
- Provides 90-degree shape-noise-cancelled, Common-Random-Number (CRN) GalSim image
  simulations to forecast multiplicative shear bias Delta m_blend for same-z pairs,
  different-z projections, and galaxy-star unrecognized blends.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

__all__ = [
    "BlendCensusResult",
    "PsfLeakageEstimate",
    "BlendSimResult",
    "radec_to_unit_xyz",
    "chord_from_arcsec",
    "arcsec_from_chord",
    "classify_euclid_sources",
    "find_unrecognized_blends",
    "summarize_blend_stratum",
    "estimate_single_object_psf_leakage",
    "paired_psf_leakage_difference",
    "poisson_blend_expectation",
    "simulate_blend_shear_bias",
]

ARCSEC_PER_RAD = 180.0 * 3600.0 / np.pi


def radec_to_unit_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    """Convert (RA, Dec) in degrees to unit-sphere 3D Cartesian vectors."""
    ra = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64))
    cd = np.cos(dec)
    return np.column_stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)])


def chord_from_arcsec(arcsec: float) -> float:
    """Euclidean chord length on the unit sphere corresponding to an angle in arcsec."""
    return float(2.0 * np.sin(0.5 * np.radians(arcsec / 3600.0)))


def arcsec_from_chord(chord: float | np.floating | np.ndarray) -> float | np.floating | np.ndarray:
    """Exact great-circle separation in arcsec from unit-sphere Euclidean chord length."""
    c = np.clip(np.asarray(chord, dtype=np.float64) * 0.5, 0.0, 1.0)
    return 2.0 * np.degrees(np.arcsin(c)) * 3600.0


def classify_euclid_sources(
    point_like_prob: np.ndarray,
    extended_prob: np.ndarray,
    point_like_flag: np.ndarray,
    extended_flag: np.ndarray,
    spurious_flag: np.ndarray,
) -> np.ndarray:
    """Classify Euclid DR1 MER/VIS sources into truth morphology classes.

    Returns int8 array:
      -1 : spurious (spurious_flag != 0)
       0 : extended galaxy
       1 : point source (star)
       2 : ambiguous
    """
    plp = np.asarray(point_like_prob, dtype=np.float64)
    extp = np.asarray(extended_prob, dtype=np.float64)
    plf = np.nan_to_num(np.asarray(point_like_flag, dtype=np.float64), nan=0.0).astype(np.int32)
    extf = np.nan_to_num(np.asarray(extended_flag, dtype=np.float64), nan=0.0).astype(np.int32)
    spur = np.nan_to_num(np.asarray(spurious_flag, dtype=np.float64), nan=0.0).astype(np.int32)

    cls = np.full(len(plp), 2, dtype=np.int8)
    is_spur = spur != 0
    is_star = (~is_spur) & ((plf == 1) | (plp >= 0.8))
    is_gal = (~is_spur) & (~is_star) & ((extf == 1) | (plp <= 0.2) | (extp >= 0.8))
    cls[is_gal] = 0
    cls[is_star] = 1
    cls[is_spur] = -1
    return cls


@dataclass(frozen=True)
class BlendCensusResult:
    """Per-object unrecognized-blend census for ground-based detections vs space truth."""

    matched: np.ndarray
    primary_idx: np.ndarray
    primary_sep_arcsec: np.ndarray
    primary_flux: np.ndarray
    primary_cls: np.ndarray
    # Unrecognized blend counts (excluding companions separately detected in ground catalog)
    n_unrec_005: np.ndarray
    n_unrec_010: np.ndarray
    n_unrec_025: np.ndarray
    # Raw close-pair counts (all non-spurious truth companions in (sep_min, sep_max))
    n_raw_005: np.ndarray
    n_raw_010: np.ndarray
    n_raw_025: np.ndarray
    # Dominant unrecognized companion (highest flux ratio in (sep_min, sep_max))
    dom_unrec_sep_arcsec: np.ndarray
    dom_unrec_flux_ratio: np.ndarray
    dom_unrec_cls: np.ndarray
    total_unrec_flux_ratio: np.ndarray
    # Astrometric centroid pull along primary->companion vector [arcsec]
    centroid_pull_proj_arcsec: np.ndarray
    # Dominant raw companion (for clustering excess comparison vs Poisson)
    dom_raw_sep_arcsec: np.ndarray
    dom_raw_flux_ratio: np.ndarray
    dom_raw_cls: np.ndarray


def find_unrecognized_blends(
    ra_ground: np.ndarray,
    dec_ground: np.ndarray,
    ra_truth: np.ndarray,
    dec_truth: np.ndarray,
    flux_truth: np.ndarray,
    cls_truth: np.ndarray,
    *,
    ra_all_ground: np.ndarray | None = None,
    dec_all_ground: np.ndarray | None = None,
    primary_match_arcsec: float = 0.5,
    sep_min_arcsec: float = 0.2,
    sep_max_arcsec: float = 2.0,
    deblend_radius_arcsec: float = 0.7,
    self_match_arcsec: float = 0.3,
    k_max: int = 12,
    workers: int = -1,
) -> BlendCensusResult:
    """Cross-match ground detections to space-based truth and identify unrecognized blends.

    Parameters
    ----------
    ra_ground, dec_ground : ndarray
        Target ground-based weak-lensing detections [deg].
    ra_truth, dec_truth : ndarray
        High-resolution space-based truth detections [deg] (spurious sources should already
        be removed or marked ``cls_truth == -1``).
    flux_truth : ndarray
        Positive space-based total flux (same linear units for all truth objects).
    cls_truth : ndarray
        Truth class per object (``0=galaxy, 1=star, 2=ambig, -1=spurious``).
    ra_all_ground, dec_all_ground : ndarray or None
        Full ground-based detection catalogue (e.g. UNIONS ``comprehensive``) used to check
        whether a nearby truth companion was already separately deblended on the ground.
        If None, uses ``(ra_ground, dec_ground)`` itself.
    primary_match_arcsec : float
        Maximum separation to confirm a ground detection has a truth counterpart.
    sep_min_arcsec, sep_max_arcsec : float
        Separation window ``(sep_min, sep_max)`` from the primary truth object (and within
        ``sep_max`` of the ground centroid) for blend companions.
    deblend_radius_arcsec : float
        A truth companion is considered *recognized/deblended* if a *different* ground
        detection lies within this radius of the truth companion.
    self_match_arcsec : float
        Radius within which a full-catalog ground detection is identified as the same
        target ground detection.
    k_max : int
        Number of nearest truth neighbors queried in vectorized C++ KDTree pass.
    workers : int
        Parallel workers passed to ``cKDTree.query``.
    """
    ra_g = np.asarray(ra_ground, dtype=np.float64)
    dec_g = np.asarray(dec_ground, dtype=np.float64)
    n_g = len(ra_g)

    ra_t = np.asarray(ra_truth, dtype=np.float64)
    dec_t = np.asarray(dec_truth, dtype=np.float64)
    flux_t = np.asarray(flux_truth, dtype=np.float64)
    cls_t = np.asarray(cls_truth, dtype=np.int8)

    # Filter out spurious or non-positive-flux truth entries while preserving index mapping
    valid_t = (cls_t >= 0) & np.isfinite(flux_t) & (flux_t > 0.0) & np.isfinite(ra_t) & np.isfinite(dec_t)
    orig_t_idx = np.flatnonzero(valid_t)
    ra_tv = ra_t[valid_t]
    dec_tv = dec_t[valid_t]
    flux_tv = flux_t[valid_t]
    cls_tv = cls_t[valid_t]

    n_tv = len(ra_tv)
    xyz_g = radec_to_unit_xyz(ra_g, dec_g)
    xyz_t = radec_to_unit_xyz(ra_tv, dec_tv)
    tree_t = cKDTree(xyz_t)

    # Full ground catalog tree to distinguish recognized (deblended) vs unrecognized companions
    if ra_all_ground is not None and dec_all_ground is not None:
        xyz_all_g = radec_to_unit_xyz(ra_all_ground, dec_all_ground)
    else:
        xyz_all_g = xyz_g
    tree_all_g = cKDTree(xyz_all_g)

    k_use = min(int(k_max), n_tv)
    max_chord = chord_from_arcsec(sep_max_arcsec)
    dist_k, idx_k = tree_t.query(xyz_g, k=k_use, distance_upper_bound=max_chord, workers=workers)
    if k_use == 1:
        dist_k = dist_k[:, None]
        idx_k = idx_k[:, None]

    valid_hit = np.isfinite(dist_k) & (idx_k < n_tv)
    sep_g_arcsec = np.where(valid_hit, arcsec_from_chord(np.where(valid_hit, dist_k, 0.0)), np.inf)

    # Confirm primary match within primary_match_arcsec
    matched = sep_g_arcsec[:, 0] <= primary_match_arcsec

    # Among valid hits within max(primary_match_arcsec, 0.7"), pick the brightest as primary
    # so equal-flux mid-centroid binaries have f_2 / f_1 <= 1.0 cleanly.
    cand_primary = valid_hit & (sep_g_arcsec <= max(primary_match_arcsec, 0.7))
    safe_idx = np.where(valid_hit, idx_k, 0)
    cand_flux = np.where(cand_primary, flux_tv[safe_idx], -1.0)
    best_col = np.argmax(cand_flux, axis=1)
    row_arange = np.arange(n_g)

    # Fallback to nearest (col 0) if matched but somehow cand_flux was -1
    has_cand = cand_flux[row_arange, best_col] > 0.0
    prim_col = np.where(has_cand, best_col, 0)
    prim_tv_idx = np.where(matched, safe_idx[row_arange, prim_col], -1)
    prim_sep = np.where(matched, sep_g_arcsec[row_arange, prim_col], np.nan)
    prim_flux = np.where(matched, flux_tv[np.maximum(prim_tv_idx, 0)], np.nan)
    prim_cls = np.where(matched, cls_tv[np.maximum(prim_tv_idx, 0)], -1).astype(np.int8)
    prim_orig_idx = np.where(matched, orig_t_idx[np.maximum(prim_tv_idx, 0)], -1)

    # Compute separation from primary truth object to every candidate neighbor in idx_k
    prim_xyz = xyz_t[np.maximum(prim_tv_idx, 0)]  # (n_g, 3)
    cand_xyz = xyz_t[safe_idx]  # (n_g, k_use, 3)
    dxyz_pt = cand_xyz - prim_xyz[:, None, :]
    chord_pt = np.linalg.norm(dxyz_pt, axis=2)
    sep_pt = arcsec_from_chord(chord_pt)

    is_not_prim = np.arange(k_use)[None, :] != prim_col[:, None]
    is_comp_raw = (
        matched[:, None]
        & valid_hit
        & is_not_prim
        & (sep_pt > sep_min_arcsec)
        & (sep_pt < sep_max_arcsec)
    )

    # Check which candidate companions are separately detected in the full ground catalog.
    # Only query tree_all_g for the unique truth indices that actually appear as companions!
    comp_tv_indices = np.unique(safe_idx[is_comp_raw])
    unrec_mask = is_comp_raw.copy()

    if len(comp_tv_indices) > 0:
        deblend_chord = chord_from_arcsec(deblend_radius_arcsec)
        self_chord = chord_from_arcsec(self_match_arcsec)
        # Query up to 2 nearest full-ground detections for each unique companion truth object
        k_gcheck = min(2, len(xyz_all_g))
        dg_c, ig_c = tree_all_g.query(
            xyz_t[comp_tv_indices], k=k_gcheck, distance_upper_bound=deblend_chord, workers=workers
        )
        if k_gcheck == 1:
            dg_c = dg_c[:, None]
            ig_c = ig_c[:, None]

        # Map comp_tv_indices back to rows/cols of is_comp_raw
        # Build lookup table from tv_idx -> position in comp_tv_indices
        inv_map = np.full(n_tv, -1, dtype=np.int64)
        inv_map[comp_tv_indices] = np.arange(len(comp_tv_indices), dtype=np.int64)

        rows, cols = np.nonzero(is_comp_raw)
        c_pos = inv_map[safe_idx[rows, cols]]
        g_xyz_rows = xyz_g[rows]  # (n_pairs, 3)

        # A companion is recognized if ANY of its matched full-ground detections within
        # deblend_radius_arcsec is at distance > self_match_arcsec from target ground galaxy
        recognized = np.zeros(len(rows), dtype=bool)
        for j in range(k_gcheck):
            valid_j = np.isfinite(dg_c[c_pos, j]) & (ig_c[c_pos, j] < len(xyz_all_g))
            if not np.any(valid_j):
                continue
            other_xyz = xyz_all_g[np.where(valid_j, ig_c[c_pos, j], 0)]
            d_self = np.linalg.norm(other_xyz - g_xyz_rows, axis=1)
            recognized |= valid_j & (d_self > self_chord)

        unrec_mask[rows[recognized], cols[recognized]] = False

    # Flux ratios relative to primary
    flux_ratio = np.where(is_comp_raw, flux_tv[safe_idx] / np.where(matched, prim_flux, 1.0)[:, None], 0.0)
    comp_cls = np.where(is_comp_raw, cls_tv[safe_idx], -1).astype(np.int8)

    # Raw companion counts
    n_raw_005 = np.sum(is_comp_raw & (flux_ratio > 0.05), axis=1).astype(np.int16)
    n_raw_010 = np.sum(is_comp_raw & (flux_ratio > 0.10), axis=1).astype(np.int16)
    n_raw_025 = np.sum(is_comp_raw & (flux_ratio > 0.25), axis=1).astype(np.int16)

    # Unrecognized companion counts
    n_unrec_005 = np.sum(unrec_mask & (flux_ratio > 0.05), axis=1).astype(np.int16)
    n_unrec_010 = np.sum(unrec_mask & (flux_ratio > 0.10), axis=1).astype(np.int16)
    n_unrec_025 = np.sum(unrec_mask & (flux_ratio > 0.25), axis=1).astype(np.int16)

    # Dominant unrecognized companion (max flux_ratio)
    unrec_fr = np.where(unrec_mask, flux_ratio, -1.0)
    dom_u_col = np.argmax(unrec_fr, axis=1)
    has_unrec = unrec_fr[row_arange, dom_u_col] > 0.0

    dom_unrec_fr = np.where(has_unrec, unrec_fr[row_arange, dom_u_col], 0.0)
    dom_unrec_sep = np.where(has_unrec, sep_pt[row_arange, dom_u_col], np.nan)
    dom_unrec_cls = np.where(has_unrec, comp_cls[row_arange, dom_u_col], -1).astype(np.int8)
    total_unrec_fr = np.sum(np.where(unrec_mask, flux_ratio, 0.0), axis=1)

    # Dominant raw companion (max flux_ratio)
    raw_fr = np.where(is_comp_raw, flux_ratio, -1.0)
    dom_r_col = np.argmax(raw_fr, axis=1)
    has_raw = raw_fr[row_arange, dom_r_col] > 0.0
    dom_raw_fr = np.where(has_raw, raw_fr[row_arange, dom_r_col], 0.0)
    dom_raw_sep = np.where(has_raw, sep_pt[row_arange, dom_r_col], np.nan)
    dom_raw_cls = np.where(has_raw, comp_cls[row_arange, dom_r_col], -1).astype(np.int8)

    # Astrometric centroid pull projected along primary -> dominant unrecognized companion
    centroid_pull = np.full(n_g, np.nan, dtype=np.float64)
    if np.any(has_unrec):
        u_rows = np.flatnonzero(has_unrec)
        u_cols = dom_u_col[u_rows]
        v_gp = xyz_g[u_rows] - prim_xyz[u_rows]  # vector from primary truth to ground centroid
        v_cp = xyz_t[safe_idx[u_rows, u_cols]] - prim_xyz[u_rows]  # primary -> companion
        v_cp_norm = np.linalg.norm(v_cp, axis=1)
        ok_n = v_cp_norm > 0
        proj_rad = np.where(ok_n, np.sum(v_gp * v_cp, axis=1) / np.where(ok_n, v_cp_norm, 1.0), np.nan)
        centroid_pull[u_rows] = proj_rad * ARCSEC_PER_RAD

    return BlendCensusResult(
        matched=matched,
        primary_idx=prim_orig_idx,
        primary_sep_arcsec=prim_sep,
        primary_flux=prim_flux,
        primary_cls=prim_cls,
        n_unrec_005=n_unrec_005,
        n_unrec_010=n_unrec_010,
        n_unrec_025=n_unrec_025,
        n_raw_005=n_raw_005,
        n_raw_010=n_raw_010,
        n_raw_025=n_raw_025,
        dom_unrec_sep_arcsec=dom_unrec_sep,
        dom_unrec_flux_ratio=dom_unrec_fr,
        dom_unrec_cls=dom_unrec_cls,
        total_unrec_flux_ratio=total_unrec_fr,
        centroid_pull_proj_arcsec=centroid_pull,
        dom_raw_sep_arcsec=dom_raw_sep,
        dom_raw_flux_ratio=dom_raw_fr,
        dom_raw_cls=dom_raw_cls,
    )


def summarize_blend_stratum(
    mask: np.ndarray,
    weights: np.ndarray,
    census: BlendCensusResult,
) -> dict[str, Any]:
    """Compute unweighted and weighted unrecognized & raw blend fractions for a mask."""
    m = np.asarray(mask, dtype=bool) & census.matched
    n = int(np.sum(m))
    if n == 0:
        return {"n": 0}
    w = np.asarray(weights, dtype=np.float64)[m]
    wsum = float(np.sum(w))
    w_eff = float((wsum**2) / np.sum(w**2)) if wsum > 0 else 0.0

    def _frac_err(flag: np.ndarray) -> tuple[float, float, float]:
        f_unw = float(np.mean(flag))
        f_w = float(np.sum(w[flag]) / wsum) if wsum > 0 else np.nan
        err_w = float(np.sqrt(max(f_w * (1.0 - f_w), 0.0) / max(w_eff, 1.0))) if np.isfinite(f_w) else np.nan
        return f_unw, f_w, err_w

    u05 = census.n_unrec_005[m] > 0
    u10 = census.n_unrec_010[m] > 0
    u25 = census.n_unrec_025[m] > 0
    r05 = census.n_raw_005[m] > 0
    r10 = census.n_raw_010[m] > 0
    r25 = census.n_raw_025[m] > 0

    dom_cls = census.dom_unrec_cls[m]
    u05_gg = u05 & (dom_cls == 0)
    u05_gs = u05 & (dom_cls == 1)
    u10_gg = u10 & (dom_cls == 0)
    u10_gs = u10 & (dom_cls == 1)

    out: dict[str, Any] = {
        "n": n,
        "w_sum": wsum,
        "n_eff": w_eff,
    }
    for key, arr in [
        ("unrec_005", u05),
        ("unrec_010", u10),
        ("unrec_025", u25),
        ("raw_005", r05),
        ("raw_010", r10),
        ("raw_025", r25),
        ("unrec_005_galgal", u05_gg),
        ("unrec_005_galstar", u05_gs),
        ("unrec_010_galgal", u10_gg),
        ("unrec_010_galstar", u10_gs),
    ]:
        fu, fw, ew = _frac_err(arr)
        out[f"f_{key}_unw"] = fu
        out[f"f_{key}_w"] = fw
        out[f"f_{key}_w_err"] = ew

    pull = census.centroid_pull_proj_arcsec[m][u05]
    pull = pull[np.isfinite(pull)]
    out["med_centroid_pull_005_arcsec"] = float(np.median(pull)) if len(pull) else np.nan
    out["mean_centroid_pull_005_arcsec"] = float(np.mean(pull)) if len(pull) else np.nan
    return out


@dataclass(frozen=True)
class PsfLeakageEstimate:
    """Strictly blind single-object PSF leakage regression estimate."""

    n: int
    w_sum: float
    alpha1: float
    alpha2: float
    alpha: float
    alpha1_err: float
    alpha2_err: float
    alpha_err: float
    c1: float
    c2: float
    sigma_e_w: float
    sigma_e_unw: float
    n_patches: int


def _weighted_linreg_slope_intercept(
    x: np.ndarray, y: np.ndarray, w: np.ndarray
) -> tuple[float, float, float]:
    """Weighted linear regression y = alpha * x + c; returns (alpha, c, analytic_se_alpha)."""
    wsum = float(np.sum(w))
    if wsum <= 0.0 or len(x) < 3:
        return np.nan, np.nan, np.nan
    mx = float(np.sum(w * x) / wsum)
    my = float(np.sum(w * y) / wsum)
    dx = x - mx
    dy = y - my
    sxx = float(np.sum(w * dx * dx))
    if sxx <= 0.0:
        return np.nan, np.nan, np.nan
    alpha = float(np.sum(w * dx * dy) / sxx)
    c = my - alpha * mx
    resid = dy - alpha * dx
    # Sandwich variance estimator for weighted OLS
    se = float(np.sqrt(np.sum((w * dx * resid) ** 2)) / sxx)
    return alpha, c, se


def estimate_single_object_psf_leakage(
    e1: np.ndarray,
    e2: np.ndarray,
    e1_psf: np.ndarray,
    e2_psf: np.ndarray,
    weights: np.ndarray,
    patch_ids: np.ndarray | None = None,
) -> PsfLeakageEstimate:
    """Estimate single-object PSF leakage e_i = alpha_i e_{i,PSF} + c_i (STRICTLY BLIND).

    Uses delete-one-patch jackknife over ``patch_ids`` when at least 4 patches are present,
    falling back to the heteroscedasticity-robust sandwich standard error otherwise.
    Never computes any galaxy-galaxy 2-point correlation.
    """
    e1 = np.asarray(e1, dtype=np.float64)
    e2 = np.asarray(e2, dtype=np.float64)
    p1 = np.asarray(e1_psf, dtype=np.float64)
    p2 = np.asarray(e2_psf, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)

    ok = np.isfinite(e1) & np.isfinite(e2) & np.isfinite(p1) & np.isfinite(p2) & np.isfinite(w) & (w > 0)
    e1, e2, p1, p2, w = e1[ok], e2[ok], p1[ok], p2[ok], w[ok]
    n = len(e1)
    if n < 5:
        return PsfLeakageEstimate(
            n=n, w_sum=float(np.sum(w)), alpha1=np.nan, alpha2=np.nan, alpha=np.nan,
            alpha1_err=np.nan, alpha2_err=np.nan, alpha_err=np.nan,
            c1=np.nan, c2=np.nan, sigma_e_w=np.nan, sigma_e_unw=np.nan, n_patches=0,
        )

    a1, c1, se1 = _weighted_linreg_slope_intercept(p1, e1, w)
    a2, c2, se2 = _weighted_linreg_slope_intercept(p2, e2, w)
    alpha = 0.5 * (a1 + a2)
    alpha_err = 0.5 * np.hypot(se1, se2)

    wsum = float(np.sum(w))
    sig_e_w = float(np.sqrt(0.5 * np.sum(w * (e1**2 + e2**2)) / wsum))
    sig_e_unw = float(np.sqrt(0.5 * np.mean(e1**2 + e2**2)))

    n_patches = 0
    if patch_ids is not None:
        pids = np.asarray(patch_ids)[ok]
        uniq = np.unique(pids)
        if len(uniq) >= 4:
            n_patches = len(uniq)
            # Fast sufficient-statistics delete-one jackknife
            a1_jk = np.empty(n_patches, dtype=np.float64)
            a2_jk = np.empty(n_patches, dtype=np.float64)
            # Precompute totals
            sw_tot = np.sum(w)
            sp1_tot = np.sum(w * p1)
            se1_tot = np.sum(w * e1)
            sp1p1_tot = np.sum(w * p1 * p1)
            sp1e1_tot = np.sum(w * p1 * e1)
            sp2_tot = np.sum(w * p2)
            se2_tot = np.sum(w * e2)
            sp2p2_tot = np.sum(w * p2 * p2)
            sp2e2_tot = np.sum(w * p2 * e2)

            for k, u in enumerate(uniq):
                mk = pids == u
                sw = sw_tot - np.sum(w[mk])
                if sw <= 0:
                    a1_jk[k] = np.nan
                    a2_jk[k] = np.nan
                    continue
                mp1 = (sp1_tot - np.sum(w[mk] * p1[mk])) / sw
                me1 = (se1_tot - np.sum(w[mk] * e1[mk])) / sw
                sxx1 = (sp1p1_tot - np.sum(w[mk] * p1[mk] * p1[mk])) - sw * mp1 * mp1
                sxy1 = (sp1e1_tot - np.sum(w[mk] * p1[mk] * e1[mk])) - sw * mp1 * me1
                a1_jk[k] = sxy1 / sxx1 if sxx1 > 0 else np.nan

                mp2 = (sp2_tot - np.sum(w[mk] * p2[mk])) / sw
                me2 = (se2_tot - np.sum(w[mk] * e2[mk])) / sw
                sxx2 = (sp2p2_tot - np.sum(w[mk] * p2[mk] * p2[mk])) - sw * mp2 * mp2
                sxy2 = (sp2e2_tot - np.sum(w[mk] * p2[mk] * e2[mk])) - sw * mp2 * me2
                a2_jk[k] = sxy2 / sxx2 if sxx2 > 0 else np.nan

            valid_jk = np.isfinite(a1_jk) & np.isfinite(a2_jk)
            n_jk = int(np.sum(valid_jk))
            if n_jk >= 4:
                a1v = a1_jk[valid_jk]
                a2v = a2_jk[valid_jk]
                av = 0.5 * (a1v + a2v)
                fac = (n_jk - 1.0) / n_jk
                se1 = float(np.sqrt(fac * np.sum((a1v - np.mean(a1v)) ** 2)))
                se2 = float(np.sqrt(fac * np.sum((a2v - np.mean(a2v)) ** 2)))
                alpha_err = float(np.sqrt(fac * np.sum((av - np.mean(av)) ** 2)))

    return PsfLeakageEstimate(
        n=n,
        w_sum=wsum,
        alpha1=a1,
        alpha2=a2,
        alpha=alpha,
        alpha1_err=se1,
        alpha2_err=se2,
        alpha_err=alpha_err,
        c1=c1,
        c2=c2,
        sigma_e_w=sig_e_w,
        sigma_e_unw=sig_e_unw,
        n_patches=n_patches,
    )


def paired_psf_leakage_difference(
    e1: np.ndarray,
    e2: np.ndarray,
    e1_psf: np.ndarray,
    e2_psf: np.ndarray,
    weights: np.ndarray,
    mask_a: np.ndarray,
    mask_b: np.ndarray,
    patch_ids: np.ndarray,
) -> dict[str, float]:
    """Paired delete-one-patch jackknife for Delta alpha = alpha(mask_a) - alpha(mask_b)."""
    est_a = estimate_single_object_psf_leakage(
        e1[mask_a], e2[mask_a], e1_psf[mask_a], e2_psf[mask_a], weights[mask_a], patch_ids[mask_a]
    )
    est_b = estimate_single_object_psf_leakage(
        e1[mask_b], e2[mask_b], e1_psf[mask_b], e2_psf[mask_b], weights[mask_b], patch_ids[mask_b]
    )
    da = est_a.alpha - est_b.alpha

    uniq = np.unique(patch_ids[mask_a | mask_b])
    if len(uniq) < 4:
        return {
            "delta_alpha": float(da),
            "delta_alpha_err": float(np.hypot(est_a.alpha_err, est_b.alpha_err)),
            "z_score": float(da / np.hypot(est_a.alpha_err, est_b.alpha_err))
            if np.hypot(est_a.alpha_err, est_b.alpha_err) > 0
            else np.nan,
            "n_patches": int(len(uniq)),
        }

    diffs = []
    for u in uniq:
        keep = patch_ids != u
        ma = mask_a & keep
        mb = mask_b & keep
        ea = estimate_single_object_psf_leakage(e1[ma], e2[ma], e1_psf[ma], e2_psf[ma], weights[ma], None)
        eb = estimate_single_object_psf_leakage(e1[mb], e2[mb], e1_psf[mb], e2_psf[mb], weights[mb], None)
        if np.isfinite(ea.alpha) and np.isfinite(eb.alpha):
            diffs.append(ea.alpha - eb.alpha)
    diffs_arr = np.asarray(diffs, dtype=np.float64)
    n_jk = len(diffs_arr)
    if n_jk >= 4:
        err = float(np.sqrt(((n_jk - 1.0) / n_jk) * np.sum((diffs_arr - np.mean(diffs_arr)) ** 2)))
    else:
        err = float(np.hypot(est_a.alpha_err, est_b.alpha_err))
    return {
        "delta_alpha": float(da),
        "delta_alpha_err": err,
        "z_score": float(da / err) if err > 0 else np.nan,
        "n_patches": int(n_jk),
    }


def poisson_blend_expectation(
    primary_fluxes: np.ndarray,
    catalog_fluxes: np.ndarray,
    area_arcsec2: float,
    sep_min_arcsec: float = 0.2,
    sep_max_arcsec: float = 2.0,
    flux_ratio_thresholds: tuple[float, ...] = (0.05, 0.10, 0.25),
    primary_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Exact analytical Poisson expectation for close-pair fraction in an annulus.

    For each primary with flux ``f_1``, the expected number of uncorrelated Poisson neighbors
    with flux ``f_2 > r_thr * f_1`` inside ``(sep_min, sep_max)`` is
    ``lambda(f_1) = pi * (sep_max^2 - sep_min^2) * n(f > r_thr * f_1)``,
    giving ``P(>=1 neighbor) = 1 - exp(-lambda(f_1))``.
    """
    f1 = np.asarray(primary_fluxes, dtype=np.float64)
    fcat = np.sort(np.asarray(catalog_fluxes, dtype=np.float64))
    fcat = fcat[np.isfinite(fcat) & (fcat > 0.0)]
    ok = np.isfinite(f1) & (f1 > 0.0)
    f1 = f1[ok]
    if primary_weights is None:
        w = np.ones(len(f1), dtype=np.float64)
    else:
        w = np.asarray(primary_weights, dtype=np.float64)[ok]
    wsum = float(np.sum(w))
    annulus_area = float(np.pi * (sep_max_arcsec**2 - sep_min_arcsec**2))
    n_cat = len(fcat)

    out: dict[str, Any] = {
        "annulus_area_arcsec2": annulus_area,
        "catalog_density_per_arcsec2": float(n_cat / area_arcsec2),
    }
    for thr in flux_ratio_thresholds:
        idx = np.searchsorted(fcat, thr * f1, side="right")
        n_above = n_cat - idx
        lam = annulus_area * (n_above / area_arcsec2)
        p_blend = 1.0 - np.exp(-lam)
        tag = f"{int(round(thr * 100)):03d}"
        out[f"f_poisson_{tag}_unw"] = float(np.mean(p_blend))
        out[f"f_poisson_{tag}_w"] = float(np.sum(w * p_blend) / wsum) if wsum > 0 else np.nan
        out[f"mean_lambda_{tag}"] = float(np.mean(lam))
    return out


@dataclass(frozen=True)
class BlendSimResult:
    """Results from 90-degree CRN GalSim image simulation of unrecognized blends."""

    regime: str
    n_pairs_requested: int
    n_pairs_measured: int
    pass_rate: float
    m_blend: float
    m_blend_err: float
    m_iso: float
    m_iso_err: float
    delta_m: float
    delta_m_err: float
    mean_sigma_e_blend: float
    mean_sigma_e_iso: float
    mean_size_ratio_blend: float
    mean_size_ratio_iso: float
    alpha_psf_blend: float
    alpha_psf_iso: float


def _measure_hsm_reg_pair(
    img_arr: np.ndarray,
    psf_im: Any,
    scale: float,
    galsim_mod: Any,
) -> tuple[bool, float, float, float]:
    """Run GalSim HSM REGAUSS on a 2D postage stamp; returns (ok, e1, e2, T_ratio)."""
    im = galsim_mod.ImageF(img_arr.astype(np.float32), scale=scale)
    try:
        res = galsim_mod.hsm.EstimateShear(im, psf_im, shear_est="REGAUSS", strict=True)
    except Exception:
        return False, np.nan, np.nan, np.nan
    if res.error_message != "" or not np.isfinite(res.corrected_e1) or not np.isfinite(res.corrected_e2):
        return False, np.nan, np.nan, np.nan
    e1, e2 = float(res.corrected_e1), float(res.corrected_e2)
    if e1 * e1 + e2 * e2 > 1.44:
        return False, np.nan, np.nan, np.nan
    # Convert HSM distortion (e1, e2) to reduced shear (g1, g2): g = e / (1 + sqrt(1 - |e|^2))
    # For |e| < 1 use exact conversion; clip for extreme noise excursions
    e2_sq = e1 * e1 + e2 * e2
    if e2_sq < 0.9999:
        denom = 1.0 + np.sqrt(1.0 - e2_sq)
        g1, g2 = e1 / denom, e2 / denom
    else:
        return False, np.nan, np.nan, np.nan
    # Resolution factor R = 1 - T_PSF / T_obs => T_gal / T_PSF = R / (1 - R)
    R = float(res.resolution_factor)
    t_ratio = R / max(1.0 - R, 1e-4) if R > 0 else 0.0
    return True, g1, g2, t_ratio


def simulate_blend_shear_bias(
    sep_arcsec: np.ndarray,
    flux_ratio: np.ndarray,
    *,
    regime: str = "diff_z",
    hlr_primary_arcsec: np.ndarray | float = 0.35,
    hlr_secondary_arcsec: np.ndarray | float = 0.25,
    snr_primary: np.ndarray | float = 25.0,
    psf_fwhm_arcsec: float = 0.70,
    psf_beta: float = 3.5,
    psf_e1: float = 0.0,
    psf_e2: float = 0.0,
    pixel_scale_arcsec: float = 0.187,
    stamp_size: int = 48,
    shear_step: float = 0.02,
    size_ratio_min: float = 0.707,
    seed: int = 42,
) -> BlendSimResult:
    """Forecast multiplicative shear bias Delta m_blend via 90-deg ring + CRN GalSim sims.

    For each empirical blend pair ``(sep_arcsec[i], flux_ratio[i])``, simulates 4 stamps
    (intrinsic orientation 0° and 90° x applied shear ``+g`` and ``-g``) using identical
    noise realizations (CRN) for both the blended scene and an isolated control:

    - ``regime == "same_z"``: both primary and companion receive shear ``±g`` (physical pair).
    - ``regime == "diff_z"``: primary receives ``±g``, companion receives ``0`` (LOS projection).
    - ``regime == "gal_star"``: primary galaxy receives ``±g``, companion is an unsheared PSF star.
    """
    import galsim

    if regime not in {"same_z", "diff_z", "gal_star"}:
        raise ValueError(f"Unknown regime {regime!r}; expected 'same_z', 'diff_z', or 'gal_star'.")

    sep = np.asarray(sep_arcsec, dtype=np.float64)
    fr = np.asarray(flux_ratio, dtype=np.float64)
    n_pairs = len(sep)
    hlr1 = np.broadcast_to(np.asarray(hlr_primary_arcsec, dtype=np.float64), (n_pairs,))
    hlr2 = np.broadcast_to(np.asarray(hlr_secondary_arcsec, dtype=np.float64), (n_pairs,))
    snr1 = np.broadcast_to(np.asarray(snr_primary, dtype=np.float64), (n_pairs,))

    rng = np.random.default_rng(seed)

    psf = galsim.Moffat(beta=psf_beta, fwhm=psf_fwhm_arcsec)
    if psf_e1 != 0.0 or psf_e2 != 0.0:
        psf = psf.shear(g1=psf_e1, g2=psf_e2)
    psf_im = psf.drawImage(nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec)

    # Pre-draw intrinsic shapes and companion position angles
    e_mag1 = np.clip(rng.rayleigh(scale=0.22, size=n_pairs), 0.0, 0.70)
    phi1 = rng.uniform(0.0, np.pi, size=n_pairs)
    e_mag2 = np.clip(rng.rayleigh(scale=0.22, size=n_pairs), 0.0, 0.70)
    phi2 = rng.uniform(0.0, np.pi, size=n_pairs)
    pa_comp = rng.uniform(0.0, 2.0 * np.pi, size=n_pairs)

    dg_blend_list: list[float] = []
    dg_iso_list: list[float] = []
    sig_e_b_list: list[float] = []
    sig_e_i_list: list[float] = []
    tr_b_list: list[float] = []
    tr_i_list: list[float] = []
    mean_g1_b_list: list[float] = []
    mean_g1_i_list: list[float] = []

    for i in range(n_pairs):
        dx = float(sep[i] * np.cos(pa_comp[i]))
        dy = float(sep[i] * np.sin(pa_comp[i]))

        # Base un-sheared primary (at 0° and 90° for exact shape-noise cancellation)
        e1_0 = float(e_mag1[i] * np.cos(2.0 * phi1[i]))
        e2_0 = float(e_mag1[i] * np.sin(2.0 * phi1[i]))
        e1_2 = float(e_mag2[i] * np.cos(2.0 * phi2[i]))
        e2_2 = float(e_mag2[i] * np.sin(2.0 * phi2[i]))

        # Draw CRN noise realization for 0° and 90° stamps calibrated to snr1[i]
        # Calibrate noise sigma from the isolated primary stamp L2 norm: SNR = sqrt(sum I^2) / sigma_pix
        gal_ref = galsim.Exponential(half_light_radius=float(hlr1[i]), flux=1.0).shear(g1=e1_0, g2=e2_0)
        ref_arr = galsim.Convolve(gal_ref, psf).drawImage(
            nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec
        ).array
        noise_sigma = float(np.sqrt(np.sum(ref_arr**2)) / max(float(snr1[i]), 5.0))
        noise_0 = rng.normal(0.0, noise_sigma, size=(stamp_size, stamp_size))
        noise_90 = rng.normal(0.0, noise_sigma, size=(stamp_size, stamp_size))

        pair_ok = True
        g_b_vals = []
        g_i_vals = []
        tr_b_pair = []
        tr_i_pair = []
        e_b_pair = []
        e_i_pair = []

        for rot_sign, noise_arr in [(1.0, noise_0), (-1.0, noise_90)]:
            g1_prim_base = galsim.Exponential(half_light_radius=float(hlr1[i]), flux=1.0).shear(
                g1=rot_sign * e1_0, g2=rot_sign * e2_0
            )
            if regime == "gal_star":
                comp_base = galsim.DeltaFunction(flux=float(fr[i]))
            else:
                comp_base = galsim.Exponential(half_light_radius=float(hlr2[i]), flux=float(fr[i])).shear(
                    g1=rot_sign * e1_2, g2=rot_sign * e2_2
                )

            for g_app in (+shear_step, -shear_step):
                p_sheared = g1_prim_base.shear(g1=g_app, g2=0.0)
                if regime == "same_z":
                    # Shearing the sky shears both companion profile AND relative separation (dx, dy)
                    c_sheared = comp_base.shear(g1=g_app, g2=0.0).shift(
                        dx * (1.0 + g_app), dy * (1.0 - g_app)
                    )
                else:
                    # Uncoupled line-of-sight companion or foreground star: unsheared profile & position
                    c_sheared = comp_base.shift(dx, dy)

                im_iso = galsim.Convolve(p_sheared, psf).drawImage(
                    nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec
                ).array + noise_arr
                im_blend = galsim.Convolve(p_sheared + c_sheared, psf).drawImage(
                    nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec
                ).array + noise_arr

                ok_i, g1_i, g2_i, tr_i = _measure_hsm_reg_pair(im_iso, psf_im, pixel_scale_arcsec, galsim)
                ok_b, g1_b, g2_b, tr_b = _measure_hsm_reg_pair(im_blend, psf_im, pixel_scale_arcsec, galsim)

                if not (ok_i and ok_b) or (tr_i < size_ratio_min) or (tr_b < size_ratio_min):
                    pair_ok = False
                    break

                g_i_vals.append(g1_i)
                g_b_vals.append(g1_b)
                tr_i_pair.append(tr_i)
                tr_b_pair.append(tr_b)
                e_i_pair.append(0.5 * (g1_i**2 + g2_i**2))
                e_b_pair.append(0.5 * (g1_b**2 + g2_b**2))
            if not pair_ok:
                break

        if not pair_ok:
            continue

        # Order in g_*_vals: [rot0 +g, rot0 -g, rot90 +g, rot90 -g]
        resp_iso = 0.5 * ((g_i_vals[0] - g_i_vals[1]) + (g_i_vals[2] - g_i_vals[3])) / (2.0 * shear_step)
        resp_blend = 0.5 * ((g_b_vals[0] - g_b_vals[1]) + (g_b_vals[2] - g_b_vals[3])) / (2.0 * shear_step)
        dg_iso_list.append(resp_iso - 1.0)
        dg_blend_list.append(resp_blend - 1.0)
        sig_e_i_list.append(np.sqrt(np.mean(e_i_pair)))
        sig_e_b_list.append(np.sqrt(np.mean(e_b_pair)))
        tr_i_list.append(np.mean(tr_i_pair))
        tr_b_list.append(np.mean(tr_b_pair))
        mean_g1_i_list.append(np.mean(g_i_vals))
        mean_g1_b_list.append(np.mean(g_b_vals))

    n_meas = len(dg_blend_list)
    if n_meas < 2:
        return BlendSimResult(
            regime=regime, n_pairs_requested=n_pairs, n_pairs_measured=n_meas,
            pass_rate=n_meas / max(n_pairs, 1),
            m_blend=np.nan, m_blend_err=np.nan, m_iso=np.nan, m_iso_err=np.nan,
            delta_m=np.nan, delta_m_err=np.nan,
            mean_sigma_e_blend=np.nan, mean_sigma_e_iso=np.nan,
            mean_size_ratio_blend=np.nan, mean_size_ratio_iso=np.nan,
            alpha_psf_blend=np.nan, alpha_psf_iso=np.nan,
        )

    mb_arr = np.asarray(dg_blend_list, dtype=np.float64)
    mi_arr = np.asarray(dg_iso_list, dtype=np.float64)
    dm_arr = mb_arr - mi_arr

    alpha_b = float(np.mean(mean_g1_b_list) / psf_e1) if abs(psf_e1) > 1e-6 else np.nan
    alpha_i = float(np.mean(mean_g1_i_list) / psf_e1) if abs(psf_e1) > 1e-6 else np.nan

    return BlendSimResult(
        regime=regime,
        n_pairs_requested=n_pairs,
        n_pairs_measured=n_meas,
        pass_rate=float(n_meas / max(n_pairs, 1)),
        m_blend=float(np.mean(mb_arr)),
        m_blend_err=float(np.std(mb_arr, ddof=1) / np.sqrt(n_meas)),
        m_iso=float(np.mean(mi_arr)),
        m_iso_err=float(np.std(mi_arr, ddof=1) / np.sqrt(n_meas)),
        delta_m=float(np.mean(dm_arr)),
        delta_m_err=float(np.std(dm_arr, ddof=1) / np.sqrt(n_meas)),
        mean_sigma_e_blend=float(np.mean(sig_e_b_list)),
        mean_sigma_e_iso=float(np.mean(sig_e_i_list)),
        mean_size_ratio_blend=float(np.mean(tr_b_list)),
        mean_size_ratio_iso=float(np.mean(tr_i_list)),
        alpha_psf_blend=alpha_b,
        alpha_psf_iso=alpha_i,
    )
