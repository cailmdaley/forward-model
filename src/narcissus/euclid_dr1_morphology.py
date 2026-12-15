"""Euclid DR1 space-resolved morphology, physical vs projection blend pairs, and co-sheared shear response.

Strictly blind single-object morphology, photo-z pair census, and mock image-simulation utilities:
- Uses Euclid DR1 MER/VIS exclusively (never Euclid Q1).
- NEVER computes real-data galaxy-galaxy 2-point shear correlations (xi_pm, E_n, C_ell^EE) or cosmology.
- Converts Euclid DR1 VIS Sersic parameters (semi-major r_eff, axis ratio q, Sersic index n,
  flux radius, Kron radius) to narcissus.population conventions (circularised half-light radius,
  shear-type ellipticity |e| = (1-q)/(1+q), bulge/disk fractions).
- Classifies unrecognized blend pairs into physically associated same-z pairs
  (|z_1 - z_2| / (1 + z_1) < 0.05), intermediate pairs (0.05..0.15), and line-of-sight chance
  projections (> 0.15), including single-object pair-axis alignment (e_radial, e_cross null).
- Provides 90-degree shape-noise-cancelled, exact-CRN GalSim image simulators for:
  (1) co-sheared physical pairs (R_co) vs differentially-sheared chance projections (R_1, R_2,
      independent shears) and DR1-weighted population Delta m_blend(z_bin);
  (2) morphology-driven shear bias Delta m_morph comparing Euclid DR1 space-resolved Sersic
      and realistic two-component bulge+disk (+irregular knot) profiles against single-Sersic
      narcissus.population mocks under both HSM REGAUSS and HSM KSB estimators.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from .euclid_blends import (
    arcsec_from_chord,
    chord_from_arcsec,
    radec_to_unit_xyz,
)

__all__ = [
    "DR1MorphologyArrays",
    "PairMatchResult",
    "CoshearBlendResponseResult",
    "MorphologyBiasResult",
    "dr1_sersic_to_intrinsic_morphology",
    "summarize_morphology_stratum",
    "match_unrecognized_blend_pairs",
    "classify_photoz_blend_pairs",
    "sersic_n_to_bulge_fraction",
    "simulate_coshear_blend_response",
    "combine_dr1_blend_bias",
    "simulate_morphology_shear_bias",
]


@dataclass(frozen=True)
class DR1MorphologyArrays:
    """Euclid DR1 VIS space-resolved morphology converted to narcissus.population conventions."""

    hlr_circ_arcsec: np.ndarray
    hlr_flux_arcsec: np.ndarray
    e_abs: np.ndarray
    sersic_n: np.ndarray
    concentration: np.ndarray
    valid: np.ndarray


def dr1_sersic_to_intrinsic_morphology(
    sersic_vis_radius_arcsec: np.ndarray,
    sersic_vis_axis_ratio: np.ndarray,
    sersic_vis_index: np.ndarray,
    flux_radius_pix: np.ndarray | None = None,
    kron_radius_pix: np.ndarray | None = None,
    *,
    vis_pixel_scale_arcsec: float = 0.10,
    hlr_min_arcsec: float = 0.02,
    hlr_max_arcsec: float = 10.0,
    q_min: float = 0.05,
) -> DR1MorphologyArrays:
    """Convert Euclid DR1 VIS Sersic fit parameters to narcissus.population conventions.

    Euclid MER SourceXtractor++ reports semi-major half-light radius ``mo_sersic_sersic_vis_radius``
    in arcsec and axis ratio ``q = b/a`` (``mo_sersic_sersic_vis_axis_ratio``). We circularise
    the half-light radius as ``r_50,circ = r_maj * sqrt(q)`` and compute shear-type ellipticity
    ``|e| = (1 - q) / (1 + q)`` to match ``narcissus.population``.
    """
    r_maj = np.asarray(sersic_vis_radius_arcsec, dtype=np.float64)
    q = np.asarray(sersic_vis_axis_ratio, dtype=np.float64)
    n_ser = np.asarray(sersic_vis_index, dtype=np.float64)
    n_obj = len(r_maj)

    valid_q = np.isfinite(q) & (q > q_min) & (q <= 1.0)
    valid_r = np.isfinite(r_maj) & (r_maj > hlr_min_arcsec) & (r_maj < hlr_max_arcsec)
    valid_n = np.isfinite(n_ser) & (n_ser >= 0.29) & (n_ser <= 8.05)
    valid = valid_q & valid_r & valid_n

    hlr_circ = np.full(n_obj, np.nan, dtype=np.float64)
    e_abs = np.full(n_obj, np.nan, dtype=np.float64)
    hlr_circ[valid] = r_maj[valid] * np.sqrt(q[valid])
    e_abs[valid] = (1.0 - q[valid]) / (1.0 + q[valid])

    if flux_radius_pix is not None:
        rf = np.asarray(flux_radius_pix, dtype=np.float64)
        hlr_flux = np.where(np.isfinite(rf) & (rf > 0.0), rf * vis_pixel_scale_arcsec, np.nan)
    else:
        hlr_flux = np.full(n_obj, np.nan, dtype=np.float64)

    if flux_radius_pix is not None and kron_radius_pix is not None:
        rf = np.asarray(flux_radius_pix, dtype=np.float64)
        rk = np.asarray(kron_radius_pix, dtype=np.float64)
        ok_c = np.isfinite(rf) & (rf > 0.1) & np.isfinite(rk) & (rk > 0.1)
        conc = np.where(ok_c, rk / np.where(ok_c, rf, 1.0), np.nan)
    else:
        conc = np.full(n_obj, np.nan, dtype=np.float64)

    return DR1MorphologyArrays(
        hlr_circ_arcsec=hlr_circ,
        hlr_flux_arcsec=hlr_flux,
        e_abs=e_abs,
        sersic_n=np.where(valid, n_ser, np.nan),
        concentration=conc,
        valid=valid,
    )


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, quantiles: list[float]) -> list[float]:
    """Compute weighted quantiles on finite positive-weight samples."""
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(ok):
        return [float("nan")] * len(quantiles)
    v = values[ok]
    w = weights[ok]
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cdf = np.cumsum(w)
    cdf = (cdf - 0.5 * w) / cdf[-1]
    return [float(np.interp(q, cdf, v)) for q in quantiles]


def summarize_morphology_stratum(
    mask: np.ndarray,
    hlr_circ: np.ndarray,
    e_abs: np.ndarray,
    sersic_n: np.ndarray,
    weights: np.ndarray | None = None,
    concentration: np.ndarray | None = None,
) -> dict[str, Any]:
    """Summarize space-resolved intrinsic ellipticity, size, and Sersic index in a stratum."""
    m = np.asarray(mask, dtype=bool)
    h = np.asarray(hlr_circ, dtype=np.float64)
    e = np.asarray(e_abs, dtype=np.float64)
    n = np.asarray(sersic_n, dtype=np.float64)
    if weights is None:
        w = np.ones(len(m), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)

    ok = m & np.isfinite(h) & (h > 0.0) & np.isfinite(e) & np.isfinite(n) & np.isfinite(w) & (w > 0.0)
    n_ok = int(np.sum(ok))
    if n_ok < 10:
        return {"n": n_ok}

    hs = h[ok]
    es = e[ok]
    ns = n[ok]
    ws = w[ok]
    wsum = float(np.sum(ws))

    sigma_e_unw = float(np.sqrt(0.5 * np.mean(es**2)))
    sigma_e_w = float(np.sqrt(0.5 * np.sum(ws * es**2) / wsum))
    hlr_q = _weighted_quantile(hs, ws, [0.16, 0.25, 0.50, 0.75, 0.84])
    e_q = _weighted_quantile(es, ws, [0.25, 0.50, 0.75])
    n_q = _weighted_quantile(ns, ws, [0.16, 0.25, 0.50, 0.75, 0.84])

    log_h = np.log(hs)
    mean_log_h = float(np.sum(ws * log_h) / wsum)
    std_log_h = float(np.sqrt(np.sum(ws * (log_h - mean_log_h) ** 2) / wsum))

    out: dict[str, Any] = {
        "n": n_ok,
        "sigma_e_unw": sigma_e_unw,
        "sigma_e_w": sigma_e_w,
        "e_abs_p25_p50_p75": e_q,
        "e_abs_mean_w": float(np.sum(ws * es) / wsum),
        "hlr_circ_p16_p25_p50_p75_p84": hlr_q,
        "hlr_circ_med_w": hlr_q[2],
        "hlr_circ_mean_w": float(np.sum(ws * hs) / wsum),
        "log_hlr_scatter_w": std_log_h,
        "sersic_n_p16_p25_p50_p75_p84": n_q,
        "sersic_n_med_w": n_q[2],
        "sersic_n_mean_w": float(np.sum(ws * ns) / wsum),
        "f_disk_lt1p5_w": float(np.sum(ws[ns < 1.5]) / wsum),
        "f_composite_1p5_2p5_w": float(np.sum(ws[(ns >= 1.5) & (ns < 2.5)]) / wsum),
        "f_bulge_ge2p5_w": float(np.sum(ws[ns >= 2.5]) / wsum),
        "f_high_n_ge4p0_w": float(np.sum(ws[ns >= 4.0]) / wsum),
        "f_bound_low_le0p305": float(np.mean(ns <= 0.305)),
        "f_bound_high_ge7p95": float(np.mean(ns >= 7.95)),
    }
    if concentration is not None:
        c = np.asarray(concentration, dtype=np.float64)[ok]
        ok_c = np.isfinite(c) & (c > 0.0)
        if np.sum(ok_c) >= 10:
            cq = _weighted_quantile(c[ok_c], ws[ok_c], [0.25, 0.50, 0.75])
            out["concentration_p25_p50_p75"] = cq
            out["concentration_med_w"] = cq[1]
    return out


@dataclass(frozen=True)
class PairMatchResult:
    """Exact index-tracked unrecognized blend pairs for ground detections vs DR1 space truth."""

    matched: np.ndarray
    primary_idx: np.ndarray
    primary_sep_arcsec: np.ndarray
    primary_flux: np.ndarray
    primary_cls: np.ndarray
    n_unrec_005: np.ndarray
    n_unrec_010: np.ndarray
    n_unrec_025: np.ndarray
    dom_unrec_idx: np.ndarray
    dom_unrec_sep_arcsec: np.ndarray
    dom_unrec_flux_ratio: np.ndarray
    dom_unrec_cls: np.ndarray
    dom_unrec_pa_rad: np.ndarray


def match_unrecognized_blend_pairs(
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
    k_max: int = 10,
    workers: int = -1,
) -> PairMatchResult:
    """Cross-match ground detections to DR1 truth and return exact dominant companion indices and pair PAs."""
    ra_g = np.asarray(ra_ground, dtype=np.float64)
    dec_g = np.asarray(dec_ground, dtype=np.float64)
    n_g = len(ra_g)

    ra_t = np.asarray(ra_truth, dtype=np.float64)
    dec_t = np.asarray(dec_truth, dtype=np.float64)
    flux_t = np.asarray(flux_truth, dtype=np.float64)
    cls_t = np.asarray(cls_truth, dtype=np.int8)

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

    if ra_all_ground is not None and dec_all_ground is not None:
        xyz_all_g = radec_to_unit_xyz(ra_all_ground, dec_all_ground)
    else:
        xyz_all_g = xyz_g
    tree_all_g = cKDTree(xyz_all_g)
    n_all_g = len(xyz_all_g)

    chord_query = chord_from_arcsec(sep_max_arcsec + primary_match_arcsec)
    chord_deblend = chord_from_arcsec(deblend_radius_arcsec)
    chord_self = chord_from_arcsec(self_match_arcsec)

    k_eff = min(k_max, max(n_tv, 1))
    dists_c, idx_c = tree_t.query(xyz_g, k=k_eff, distance_upper_bound=chord_query, workers=workers)
    if k_eff == 1:
        dists_c = dists_c[:, None]
        idx_c = idx_c[:, None]

    seps_g = np.where(idx_c < n_tv, arcsec_from_chord(dists_c), np.inf)

    # Identify primary: brightest truth source within primary_match_arcsec
    in_prim = (idx_c < n_tv) & (seps_g <= primary_match_arcsec)
    safe_idx = np.where(idx_c < n_tv, idx_c, 0)
    cand_flux = np.where(in_prim, flux_tv[safe_idx], -1.0)
    best_k = np.argmax(cand_flux, axis=1)
    best_flux = cand_flux[np.arange(n_g), best_k]
    matched = best_flux > 0.0

    prim_local_idx = np.where(matched, safe_idx[np.arange(n_g), best_k], -1)
    primary_idx = np.where(matched, orig_t_idx[np.maximum(prim_local_idx, 0)], -1)
    primary_sep = np.where(matched, seps_g[np.arange(n_g), best_k], np.nan)
    primary_flux = np.where(matched, best_flux, np.nan)
    primary_cls = np.where(matched, cls_tv[np.maximum(prim_local_idx, 0)], -1).astype(np.int8)

    n_unrec_005 = np.zeros(n_g, dtype=np.int16)
    n_unrec_010 = np.zeros(n_g, dtype=np.int16)
    n_unrec_025 = np.zeros(n_g, dtype=np.int16)
    dom_unrec_idx = np.full(n_g, -1, dtype=np.int64)
    dom_unrec_sep = np.full(n_g, np.nan, dtype=np.float64)
    dom_unrec_fr = np.full(n_g, np.nan, dtype=np.float64)
    dom_unrec_cls = np.full(n_g, -1, dtype=np.int8)
    dom_unrec_pa = np.full(n_g, np.nan, dtype=np.float64)

    # Vectorized separation from primary truth object for all candidate neighbors
    m_rows = np.flatnonzero(matched)
    if len(m_rows) == 0:
        return PairMatchResult(
            matched=matched,
            primary_idx=primary_idx,
            primary_sep_arcsec=primary_sep,
            primary_flux=primary_flux,
            primary_cls=primary_cls,
            n_unrec_005=n_unrec_005,
            n_unrec_010=n_unrec_010,
            n_unrec_025=n_unrec_025,
            dom_unrec_idx=dom_unrec_idx,
            dom_unrec_sep_arcsec=dom_unrec_sep,
            dom_unrec_flux_ratio=dom_unrec_fr,
            dom_unrec_cls=dom_unrec_cls,
            dom_unrec_pa_rad=dom_unrec_pa,
        )

    xyz_p = xyz_t[prim_local_idx[m_rows]]  # (M, 3)
    idx_m = idx_c[m_rows]  # (M, K)
    valid_nb = (idx_m < n_tv) & (idx_m != prim_local_idx[m_rows, None])
    safe_nb = np.where(valid_nb, idx_m, 0)
    xyz_nb = xyz_t[safe_nb]  # (M, K, 3)
    chord_p_nb = np.linalg.norm(xyz_nb - xyz_p[:, None, :], axis=2)
    sep_p_nb = np.where(valid_nb, arcsec_from_chord(chord_p_nb), np.inf)
    fr_nb = np.where(valid_nb, flux_tv[safe_nb] / primary_flux[m_rows, None], -1.0)

    in_window = valid_nb & (sep_p_nb > sep_min_arcsec) & (sep_p_nb < sep_max_arcsec) & (fr_nb > 0.05)

    # Check which candidate companions are already separately deblended in full ground catalog
    cand_m, cand_k = np.nonzero(in_window)
    if len(cand_m) > 0:
        cand_t_local = safe_nb[cand_m, cand_k]
        cand_g_row = m_rows[cand_m]
        xyz_cand_t = xyz_t[cand_t_local]
        # Find up to 2 nearest ground detections to each candidate companion
        k_deb = min(2, max(n_all_g, 1))
        d_deb, i_deb = tree_all_g.query(xyz_cand_t, k=k_deb, distance_upper_bound=chord_deblend, workers=workers)
        if k_deb == 1:
            d_deb = d_deb[:, None]
            i_deb = i_deb[:, None]

        # A ground detection at i_deb is a *different* object if it is > self_match_arcsec from target ground obj
        is_deblended = np.zeros(len(cand_m), dtype=bool)
        for j in range(k_deb):
            ok_j = i_deb[:, j] < n_all_g
            if not np.any(ok_j):
                continue
            safe_j = np.where(ok_j, i_deb[:, j], 0)
            d_to_target = np.linalg.norm(xyz_all_g[safe_j] - xyz_g[cand_g_row], axis=1)
            is_deblended |= ok_j & (d_to_target > chord_self)

        unrec_mask = ~is_deblended
        u_m = cand_m[unrec_mask]
        u_k = cand_k[unrec_mask]
        u_g = m_rows[u_m]
        u_t_local = safe_nb[u_m, u_k]
        u_fr = fr_nb[u_m, u_k]
        u_sep = sep_p_nb[u_m, u_k]

        np.add.at(n_unrec_005, u_g, 1)
        np.add.at(n_unrec_010, u_g[u_fr > 0.10], 1)
        np.add.at(n_unrec_025, u_g[u_fr > 0.25], 1)

        # Sort by ascending flux ratio so later writes keep the dominant (highest flux ratio) companion
        order = np.argsort(u_fr)
        u_g_s = u_g[order]
        u_t_s = u_t_local[order]
        u_fr_s = u_fr[order]
        u_sep_s = u_sep[order]

        dom_unrec_idx[u_g_s] = orig_t_idx[u_t_s]
        dom_unrec_sep[u_g_s] = u_sep_s
        dom_unrec_fr[u_g_s] = u_fr_s
        dom_unrec_cls[u_g_s] = cls_tv[u_t_s]

        # Compute exact sky position angle phi_pair = atan2(dDec, dRA cos Dec) in [-pi, pi]
        has_dom = dom_unrec_idx >= 0
        p_i = primary_idx[has_dom]
        c_i = dom_unrec_idx[has_dom]
        dra = ((ra_t[c_i] - ra_t[p_i] + 180.0) % 360.0) - 180.0
        dx = dra * np.cos(np.radians(dec_t[p_i]))
        dy = dec_t[c_i] - dec_t[p_i]
        dom_unrec_pa[has_dom] = np.arctan2(dy, dx)

    return PairMatchResult(
        matched=matched,
        primary_idx=primary_idx,
        primary_sep_arcsec=primary_sep,
        primary_flux=primary_flux,
        primary_cls=primary_cls,
        n_unrec_005=n_unrec_005,
        n_unrec_010=n_unrec_010,
        n_unrec_025=n_unrec_025,
        dom_unrec_idx=dom_unrec_idx,
        dom_unrec_sep_arcsec=dom_unrec_sep,
        dom_unrec_flux_ratio=dom_unrec_fr,
        dom_unrec_cls=dom_unrec_cls,
        dom_unrec_pa_rad=dom_unrec_pa,
    )


def classify_photoz_blend_pairs(
    z_primary: np.ndarray,
    z_companion: np.ndarray,
    sep_arcsec: np.ndarray,
    flux_ratio: np.ndarray,
    pa_rad: np.ndarray,
    e1_ground: np.ndarray,
    e2_ground: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    dz_phys_max: float = 0.05,
    dz_proj_min: float = 0.15,
) -> dict[str, Any]:
    """Classify unrecognized galaxy-galaxy blends into physical same-z vs chance projections.

    Computes fractions, separation & flux-ratio quantiles, and single-object ground ellipticity
    alignment along the DR1 pair axis:
        e_radial = e1 * cos(2 * pa) + e2 * sin(2 * pa)
        e_cross  = -e1 * sin(2 * pa) + e2 * cos(2 * pa)   (parity null test)

    Strictly single-object (ZERO galaxy-galaxy 2pt shear correlations).
    """
    z1 = np.asarray(z_primary, dtype=np.float64)
    z2 = np.asarray(z_companion, dtype=np.float64)
    sep = np.asarray(sep_arcsec, dtype=np.float64)
    fr = np.asarray(flux_ratio, dtype=np.float64)
    pa = np.asarray(pa_rad, dtype=np.float64)
    e1 = np.asarray(e1_ground, dtype=np.float64)
    e2 = np.asarray(e2_ground, dtype=np.float64)
    w = np.ones(len(z1), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)

    ok = (
        np.isfinite(z1)
        & np.isfinite(z2)
        & (z1 > 0.01)
        & (z2 > 0.01)
        & np.isfinite(sep)
        & np.isfinite(fr)
        & np.isfinite(pa)
        & np.isfinite(e1)
        & np.isfinite(e2)
        & np.isfinite(w)
        & (w > 0.0)
    )
    if not np.any(ok):
        return {"n_pairs": 0}

    z1, z2, sep, fr, pa, e1, e2, w = (
        z1[ok],
        z2[ok],
        sep[ok],
        fr[ok],
        pa[ok],
        e1[ok],
        e2[ok],
        w[ok],
    )
    dz_rel = np.abs(z1 - z2) / (1.0 + z1)
    c2 = np.cos(2.0 * pa)
    s2 = np.sin(2.0 * pa)
    e_rad = e1 * c2 + e2 * s2
    e_cross = -e1 * s2 + e2 * c2

    wsum_all = float(np.sum(w))
    m_phys = dz_rel < dz_phys_max
    m_mid = (dz_rel >= dz_phys_max) & (dz_rel <= dz_proj_min)
    m_proj = dz_rel > dz_proj_min

    def _summarize_sub(sub: np.ndarray) -> dict[str, Any]:
        ns = int(np.sum(sub))
        if ns < 5:
            return {"n": ns, "frac_w": float(np.sum(w[sub]) / wsum_all) if ns > 0 else 0.0}
        ws = w[sub]
        wsum = float(np.sum(ws))
        neff = float((wsum**2) / np.sum(ws**2))
        er = e_rad[sub]
        ex = e_cross[sub]
        er_mean = float(np.sum(ws * er) / wsum)
        ex_mean = float(np.sum(ws * ex) / wsum)
        er_err = float(np.sqrt(np.sum(ws * (er - er_mean) ** 2) / wsum / max(neff, 1.0)))
        ex_err = float(np.sqrt(np.sum(ws * (ex - ex_mean) ** 2) / wsum / max(neff, 1.0)))
        return {
            "n": ns,
            "frac_unw": float(ns / len(z1)),
            "frac_w": float(wsum / wsum_all),
            "sep_p25_p50_p75": _weighted_quantile(sep[sub], ws, [0.25, 0.50, 0.75]),
            "sep_mean_w": float(np.sum(ws * sep[sub]) / wsum),
            "flux_ratio_p25_p50_p75": _weighted_quantile(fr[sub], ws, [0.25, 0.50, 0.75]),
            "flux_ratio_mean_w": float(np.sum(ws * fr[sub]) / wsum),
            "dz_rel_med_w": _weighted_quantile(dz_rel[sub], ws, [0.50])[0],
            "e_radial_mean_w": er_mean,
            "e_radial_err": er_err,
            "e_cross_mean_w": ex_mean,
            "e_cross_err": ex_err,
            "e_radial_abs_mean_w": float(np.sum(ws * np.abs(er)) / wsum),
        }

    return {
        "n_pairs": int(len(z1)),
        "dz_phys_max": float(dz_phys_max),
        "dz_proj_min": float(dz_proj_min),
        "f_phys_w": float(np.sum(w[m_phys]) / wsum_all),
        "f_mid_w": float(np.sum(w[m_mid]) / wsum_all),
        "f_proj_w": float(np.sum(w[m_proj]) / wsum_all),
        "all": _summarize_sub(np.ones(len(z1), dtype=bool)),
        "phys": _summarize_sub(m_phys),
        "mid": _summarize_sub(m_mid),
        "proj": _summarize_sub(m_proj),
    }


def sersic_n_to_bulge_fraction(sersic_n: np.ndarray) -> np.ndarray:
    """Smooth monotone map from single-Sersic index n in [0.3, 8] to bulge-to-total fraction B/T.

    Anchored at standard morphological benchmarks:
    - n <= 1.0 -> B/T = 0.0 (pure exponential disk)
    - n = 2.0  -> B/T = 0.50 (Sb/Sa composite)
    - n >= 4.0 -> B/T = 1.0 (DeVaucouleurs bulge)
    """
    n = np.asarray(sersic_n, dtype=np.float64)
    # Linear in log(n) between n=1 (B/T=0) and n=4 (B/T=1), clipped to [0, 1]
    bt = np.log(np.clip(n, 1.0, 4.0)) / np.log(4.0)
    return np.clip(bt, 0.0, 1.0)


def _measure_hsm_shear(
    img_arr: np.ndarray,
    psf_im: Any,
    scale: float,
    galsim_mod: Any,
    *,
    shear_est: str = "REGAUSS",
) -> tuple[bool, float, float, float]:
    """Run GalSim HSM shear estimation (REGAUSS or KSB); returns (ok, g1, g2, T_ratio)."""
    im = galsim_mod.ImageF(img_arr.astype(np.float32), scale=scale)
    try:
        res = galsim_mod.hsm.EstimateShear(im, psf_im, shear_est=shear_est, strict=True)
    except Exception:
        return False, np.nan, np.nan, np.nan
    if res.error_message != "":
        return False, np.nan, np.nan, np.nan

    if shear_est.upper() == "KSB":
        g1, g2 = float(res.corrected_g1), float(res.corrected_g2)
        if not (np.isfinite(g1) and np.isfinite(g2)) or (g1 * g1 + g2 * g2 > 1.0):
            return False, np.nan, np.nan, np.nan
    else:
        e1, e2 = float(res.corrected_e1), float(res.corrected_e2)
        if not (np.isfinite(e1) and np.isfinite(e2)):
            return False, np.nan, np.nan, np.nan
        e2_sq = e1 * e1 + e2 * e2
        if e2_sq >= 0.9999:
            return False, np.nan, np.nan, np.nan
        denom = 1.0 + np.sqrt(1.0 - e2_sq)
        g1, g2 = e1 / denom, e2 / denom

    R = float(res.resolution_factor)
    t_ratio = R / max(1.0 - R, 1e-4) if R > 0 else 0.0
    return True, g1, g2, t_ratio


def _make_galaxy_profile(
    galsim_mod: Any,
    *,
    hlr_arcsec: float,
    flux: float,
    sersic_n: float = 1.0,
    model: str = "sersic",
    rng: np.random.Generator | None = None,
) -> Any:
    """Construct a GalSim surface brightness profile for sersic, exponential, or bulge+disk(+knots)."""
    hlr = float(np.clip(hlr_arcsec, 0.05, 3.0))
    flx = float(max(flux, 1e-6))
    if model == "exponential":
        return galsim_mod.Exponential(half_light_radius=hlr, flux=flx)
    if model == "sersic":
        n_clip = float(np.clip(sersic_n, 0.5, 4.5))
        if abs(n_clip - 1.0) < 0.03:
            return galsim_mod.Exponential(half_light_radius=hlr, flux=flx)
        if abs(n_clip - 4.0) < 0.03:
            return galsim_mod.DeVaucouleurs(half_light_radius=hlr, flux=flx)
        return galsim_mod.Sersic(n=n_clip, half_light_radius=hlr, flux=flx)
    if model in ("bulge_disk", "bulge_disk_knots"):
        bt = float(sersic_n_to_bulge_fraction(np.array([sersic_n]))[0])
        # Match composite half-light radius closely to hlr: r_bulge ~ 0.65 hlr, r_disk ~ 1.18 hlr
        bulge = galsim_mod.DeVaucouleurs(half_light_radius=max(0.05, 0.65 * hlr), flux=flx * bt)
        disk_flux = flx * (1.0 - bt)
        if model == "bulge_disk_knots" and disk_flux > 0.0 and rng is not None:
            knot_frac = 0.12 * (1.0 - bt)
            disk = galsim_mod.Exponential(half_light_radius=1.18 * hlr, flux=disk_flux * (1.0 - knot_frac))
            n_knots = 6
            knots = galsim_mod.RandomKnots(
                npoints=n_knots,
                half_light_radius=1.18 * hlr,
                flux=disk_flux * knot_frac,
                rng=galsim_mod.BaseDeviate(int(rng.integers(1, 2**31 - 1))),
            )
            disk_comp = disk + knots
        else:
            disk_comp = galsim_mod.Exponential(half_light_radius=1.18 * hlr, flux=disk_flux)
        if bt <= 1e-3:
            return disk_comp
        if bt >= 0.999:
            return bulge
        return bulge + disk_comp
    raise ValueError(f"Unknown galaxy model {model!r}.")


@dataclass(frozen=True)
class CoshearBlendResponseResult:
    """Joint CRN shear-response decomposition for co-sheared physical pairs vs chance projections."""

    n_pairs_requested: int
    n_pairs_measured: int
    pass_rate: float
    # Isolated control response
    R_iso: float
    R_iso_err: float
    # Co-sheared physical pair (both galaxies + separation vector receive identical shear g)
    R_coshear: float
    R_coshear_err: float
    delta_m_coshear: float
    delta_m_coshear_err: float
    # Chance projection: primary-only shear response R_1 = d<e_obs>/dg_1
    R_primary: float
    R_primary_err: float
    delta_m_primary: float
    delta_m_primary_err: float
    # Chance projection: companion-only shear response R_2 = d<e_obs>/dg_2
    R_companion: float
    R_companion_err: float
    # Shear-response-weighted total (R_1 + R_2) - R_iso (without separation-vector shear)
    R_resp_weighted: float
    delta_m_resp_weighted: float
    delta_m_resp_weighted_err: float
    # Inferred separation-vector shear contribution R_pos = R_coshear - (R_1 + R_2)
    R_pos_inferred: float
    # Explicit independent-shear Monte Carlo check (g_1 = +/-g, g_2 ~ N(0, sigma_gamma^2))
    R_independent: float
    R_independent_err: float
    delta_m_independent: float
    delta_m_independent_err: float
    # Galaxy-star unrecognized blend control
    delta_m_gal_star: float
    delta_m_gal_star_err: float


def simulate_coshear_blend_response(
    sep_arcsec: np.ndarray,
    flux_ratio: np.ndarray,
    *,
    hlr_primary_arcsec: np.ndarray | float = 0.35,
    hlr_secondary_arcsec: np.ndarray | float = 0.28,
    sersic_n_primary: np.ndarray | float = 1.0,
    sersic_n_secondary: np.ndarray | float = 1.0,
    e_mag_primary: np.ndarray | None = None,
    e_mag_secondary: np.ndarray | None = None,
    snr_primary: np.ndarray | float = 25.0,
    galaxy_model: str = "sersic",
    shear_est: str = "REGAUSS",
    psf_fwhm_arcsec: float = 0.70,
    psf_beta: float = 3.5,
    pixel_scale_arcsec: float = 0.187,
    stamp_size: int = 48,
    shear_step: float = 0.02,
    sigma_gamma_indep: float = 0.025,
    size_ratio_min: float = 0.707,
    seed: int = 42,
) -> CoshearBlendResponseResult:
    """Exact 90-degree CRN GalSim simulator decomposing co-sheared vs chance-projection blend response.

    For each blend pair, evaluates on identical CRN noise realizations and 0°/90° rotated intrinsics:
      1. Isolated primary control (R_iso)
      2. Co-sheared physical pair: both members AND (dx, dy) sheared by identical g (R_coshear)
      3. Chance projection primary response: primary sheared by g, companion unsheared (R_primary)
      4. Chance projection companion response: primary unsheared, companion sheared by g (R_companion)
      5. Independent-shear projection: primary sheared by +/-g, companion sheared by g_2 ~ N(0, sigma_gamma^2)
      6. Galaxy-star control: primary sheared by +/-g, companion is unsheared point source
    """
    import galsim

    sep = np.asarray(sep_arcsec, dtype=np.float64)
    fr = np.asarray(flux_ratio, dtype=np.float64)
    n_pairs = len(sep)
    hlr1 = np.broadcast_to(np.asarray(hlr_primary_arcsec, dtype=np.float64), (n_pairs,))
    hlr2 = np.broadcast_to(np.asarray(hlr_secondary_arcsec, dtype=np.float64), (n_pairs,))
    n1 = np.broadcast_to(np.asarray(sersic_n_primary, dtype=np.float64), (n_pairs,))
    n2 = np.broadcast_to(np.asarray(sersic_n_secondary, dtype=np.float64), (n_pairs,))
    snr1 = np.broadcast_to(np.asarray(snr_primary, dtype=np.float64), (n_pairs,))

    rng = np.random.default_rng(seed)
    psf = galsim.Moffat(beta=psf_beta, fwhm=psf_fwhm_arcsec)
    psf_im = psf.drawImage(nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec)

    em1 = (
        np.clip(rng.rayleigh(scale=0.22, size=n_pairs), 0.0, 0.70)
        if e_mag_primary is None
        else np.clip(np.asarray(e_mag_primary, dtype=np.float64), 0.0, 0.70)
    )
    em2 = (
        np.clip(rng.rayleigh(scale=0.22, size=n_pairs), 0.0, 0.70)
        if e_mag_secondary is None
        else np.clip(np.asarray(e_mag_secondary, dtype=np.float64), 0.0, 0.70)
    )
    phi1 = rng.uniform(0.0, np.pi, size=n_pairs)
    phi2 = rng.uniform(0.0, np.pi, size=n_pairs)
    pa_comp = rng.uniform(0.0, 2.0 * np.pi, size=n_pairs)
    g2_indep_1 = rng.normal(0.0, sigma_gamma_indep, size=n_pairs)
    g2_indep_2 = rng.normal(0.0, sigma_gamma_indep, size=n_pairs)

    r_iso_l: list[float] = []
    r_co_l: list[float] = []
    r_p_l: list[float] = []
    r_c_l: list[float] = []
    r_ind_l: list[float] = []
    r_gs_l: list[float] = []

    for i in range(n_pairs):
        dx = float(sep[i] * np.cos(pa_comp[i]))
        dy = float(sep[i] * np.sin(pa_comp[i]))
        e1_0 = float(em1[i] * np.cos(2.0 * phi1[i]))
        e2_0 = float(em1[i] * np.sin(2.0 * phi1[i]))
        e1_2 = float(em2[i] * np.cos(2.0 * phi2[i]))
        e2_2 = float(em2[i] * np.sin(2.0 * phi2[i]))

        p_base0 = _make_galaxy_profile(galsim, hlr_arcsec=float(hlr1[i]), flux=1.0, sersic_n=float(n1[i]), model=galaxy_model, rng=rng)
        c_base0 = _make_galaxy_profile(galsim, hlr_arcsec=float(hlr2[i]), flux=float(fr[i]), sersic_n=float(n2[i]), model=galaxy_model, rng=rng)
        s_base0 = galsim.DeltaFunction(flux=float(fr[i]))

        ref_arr = galsim.Convolve(p_base0.shear(g1=e1_0, g2=e2_0), psf).drawImage(
            nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec
        ).array
        noise_sigma = float(np.sqrt(np.sum(ref_arr**2)) / max(float(snr1[i]), 5.0))
        noise_0 = rng.normal(0.0, noise_sigma, size=(stamp_size, stamp_size))
        noise_90 = rng.normal(0.0, noise_sigma, size=(stamp_size, stamp_size))

        pair_ok = True
        vals: dict[str, list[float]] = {k: [] for k in ("iso", "co", "prim", "comp", "ind", "gs")}

        for rot_sign, noise_arr in [(1.0, noise_0), (-1.0, noise_90)]:
            p_rot = p_base0.shear(g1=rot_sign * e1_0, g2=rot_sign * e2_0)
            c_rot = c_base0.shear(g1=rot_sign * e1_2, g2=rot_sign * e2_2)

            for g_app in (+shear_step, -shear_step):
                p_sh = p_rot.shear(g1=g_app, g2=0.0)
                c_unsh = c_rot.shift(dx, dy)
                c_co = c_rot.shear(g1=g_app, g2=0.0).shift(dx * (1.0 + g_app), dy * (1.0 - g_app))
                c_sh_only = c_rot.shear(g1=g_app, g2=0.0).shift(dx, dy)
                c_ind = c_rot.shear(g1=float(g2_indep_1[i]), g2=float(g2_indep_2[i])).shift(dx, dy)
                s_unsh = s_base0.shift(dx, dy)

                scenes = {
                    "iso": p_sh,
                    "co": p_sh + c_co,
                    "prim": p_sh + c_unsh,
                    "comp": p_rot + c_sh_only,
                    "ind": p_sh + c_ind,
                    "gs": p_sh + s_unsh,
                }
                for key, obj in scenes.items():
                    arr = galsim.Convolve(obj, psf).drawImage(
                        nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec
                    ).array + noise_arr
                    ok, g1_m, _g2_m, tr = _measure_hsm_shear(arr, psf_im, pixel_scale_arcsec, galsim, shear_est=shear_est)
                    if not ok or tr < size_ratio_min:
                        pair_ok = False
                        break
                    vals[key].append(g1_m)
                if not pair_ok:
                    break
            if not pair_ok:
                break

        if not pair_ok:
            continue

        def _resp(v: list[float]) -> float:
            return 0.5 * ((v[0] - v[1]) + (v[2] - v[3])) / (2.0 * shear_step)

        r_iso_l.append(_resp(vals["iso"]))
        r_co_l.append(_resp(vals["co"]))
        r_p_l.append(_resp(vals["prim"]))
        r_c_l.append(_resp(vals["comp"]))
        r_ind_l.append(_resp(vals["ind"]))
        r_gs_l.append(_resp(vals["gs"]))

    n_meas = len(r_iso_l)
    if n_meas < 2:
        nan = float("nan")
        return CoshearBlendResponseResult(
            n_pairs_requested=n_pairs,
            n_pairs_measured=n_meas,
            pass_rate=n_meas / max(n_pairs, 1),
            R_iso=nan, R_iso_err=nan,
            R_coshear=nan, R_coshear_err=nan, delta_m_coshear=nan, delta_m_coshear_err=nan,
            R_primary=nan, R_primary_err=nan, delta_m_primary=nan, delta_m_primary_err=nan,
            R_companion=nan, R_companion_err=nan,
            R_resp_weighted=nan, delta_m_resp_weighted=nan, delta_m_resp_weighted_err=nan,
            R_pos_inferred=nan,
            R_independent=nan, R_independent_err=nan, delta_m_independent=nan, delta_m_independent_err=nan,
            delta_m_gal_star=nan, delta_m_gal_star_err=nan,
        )

    def _mean_se(x: np.ndarray) -> tuple[float, float]:
        return float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(len(x)))

    ri = np.asarray(r_iso_l)
    rco = np.asarray(r_co_l)
    rp = np.asarray(r_p_l)
    rc = np.asarray(r_c_l)
    rind = np.asarray(r_ind_l)
    rgs = np.asarray(r_gs_l)

    r_iso_m, r_iso_e = _mean_se(ri)
    r_co_m, r_co_e = _mean_se(rco)
    dm_co_m, dm_co_e = _mean_se(rco - ri)
    r_p_m, r_p_e = _mean_se(rp)
    dm_p_m, dm_p_e = _mean_se(rp - ri)
    r_c_m, r_c_e = _mean_se(rc)
    r_rw = rp + rc
    dm_rw_m, dm_rw_e = _mean_se(r_rw - ri)
    r_ind_m, r_ind_e = _mean_se(rind)
    dm_ind_m, dm_ind_e = _mean_se(rind - ri)
    dm_gs_m, dm_gs_e = _mean_se(rgs - ri)

    return CoshearBlendResponseResult(
        n_pairs_requested=n_pairs,
        n_pairs_measured=n_meas,
        pass_rate=float(n_meas / max(n_pairs, 1)),
        R_iso=r_iso_m,
        R_iso_err=r_iso_e,
        R_coshear=r_co_m,
        R_coshear_err=r_co_e,
        delta_m_coshear=dm_co_m,
        delta_m_coshear_err=dm_co_e,
        R_primary=r_p_m,
        R_primary_err=r_p_e,
        delta_m_primary=dm_p_m,
        delta_m_primary_err=dm_p_e,
        R_companion=r_c_m,
        R_companion_err=r_c_e,
        R_resp_weighted=float(np.mean(r_rw)),
        delta_m_resp_weighted=dm_rw_m,
        delta_m_resp_weighted_err=dm_rw_e,
        R_pos_inferred=float(np.mean(rco - r_rw)),
        R_independent=r_ind_m,
        R_independent_err=r_ind_e,
        delta_m_independent=dm_ind_m,
        delta_m_independent_err=dm_ind_e,
        delta_m_gal_star=dm_gs_m,
        delta_m_gal_star_err=dm_gs_e,
    )


def combine_dr1_blend_bias(
    f_unrec_gg: float,
    f_unrec_gs: float,
    f_phys: float,
    f_mid: float,
    f_proj: float,
    dm_coshear: float,
    dm_primary: float,
    dm_resp_weighted: float,
    dm_gal_star: float,
    *,
    dm_coshear_err: float = 0.0,
    dm_primary_err: float = 0.0,
    dm_resp_weighted_err: float = 0.0,
    dm_gal_star_err: float = 0.0,
    mid_phys_weight: float = 0.5,
) -> dict[str, float]:
    """Propagate DR1 physical vs projection pair fractions to population-level Delta m_blend."""
    f_norm = max(f_phys + f_mid + f_proj, 1e-12)
    fp = f_phys / f_norm
    fm = f_mid / f_norm
    fj = f_proj / f_norm

    f_eff_phys = fp + mid_phys_weight * fm
    f_eff_proj = 1.0 - f_eff_phys

    dm_naive_proj = f_unrec_gg * dm_primary + f_unrec_gs * dm_gal_star
    dm_naive_proj_err = float(np.hypot(f_unrec_gg * dm_primary_err, f_unrec_gs * dm_gal_star_err))

    dm_all_coshear = f_unrec_gg * dm_coshear + f_unrec_gs * dm_gal_star
    dm_all_coshear_err = float(np.hypot(f_unrec_gg * dm_coshear_err, f_unrec_gs * dm_gal_star_err))

    # DR1-weighted primary-shear-attributed Delta m_blend
    dm_dr1_primary = f_unrec_gg * (f_eff_phys * dm_coshear + f_eff_proj * dm_primary) + f_unrec_gs * dm_gal_star
    dm_dr1_primary_err = float(
        np.sqrt(
            (f_unrec_gg * f_eff_phys * dm_coshear_err) ** 2
            + (f_unrec_gg * f_eff_proj * dm_primary_err) ** 2
            + (f_unrec_gs * dm_gal_star_err) ** 2
        )
    )

    # DR1-weighted shear-response-weighted Delta m_blend (when companion shear is tracked via n_eff(z))
    dm_dr1_resp_weighted = (
        f_unrec_gg * (f_eff_phys * dm_coshear + f_eff_proj * dm_resp_weighted) + f_unrec_gs * dm_gal_star
    )
    dm_dr1_resp_weighted_err = float(
        np.sqrt(
            (f_unrec_gg * f_eff_phys * dm_coshear_err) ** 2
            + (f_unrec_gg * f_eff_proj * dm_resp_weighted_err) ** 2
            + (f_unrec_gs * dm_gal_star_err) ** 2
        )
    )

    # Strict bracket on intermediate photo-z pairs: mid all proj (conservative) vs mid all phys
    dm_dr1_mid_as_proj = f_unrec_gg * (fp * dm_coshear + (1.0 - fp) * dm_primary) + f_unrec_gs * dm_gal_star
    dm_dr1_mid_as_phys = f_unrec_gg * ((fp + fm) * dm_coshear + fj * dm_primary) + f_unrec_gs * dm_gal_star

    mitigation_frac = 1.0 - (dm_dr1_primary / dm_naive_proj) if abs(dm_naive_proj) > 1e-12 else 0.0

    return {
        "f_unrec_gg": float(f_unrec_gg),
        "f_unrec_gs": float(f_unrec_gs),
        "f_eff_phys": float(f_eff_phys),
        "f_eff_proj": float(f_eff_proj),
        "dm_naive_proj": float(dm_naive_proj),
        "dm_naive_proj_err": dm_naive_proj_err,
        "dm_all_coshear": float(dm_all_coshear),
        "dm_all_coshear_err": dm_all_coshear_err,
        "dm_dr1_primary": float(dm_dr1_primary),
        "dm_dr1_primary_err": dm_dr1_primary_err,
        "dm_dr1_resp_weighted": float(dm_dr1_resp_weighted),
        "dm_dr1_resp_weighted_err": dm_dr1_resp_weighted_err,
        "dm_dr1_mid_as_proj": float(dm_dr1_mid_as_proj),
        "dm_dr1_mid_as_phys": float(dm_dr1_mid_as_phys),
        "coshear_mitigation_fraction": float(mitigation_frac),
    }


@dataclass(frozen=True)
class MorphologyBiasResult:
    """CRN morphology-driven shear bias Delta m_morph across galaxy profile models."""

    shear_est: str
    n_requested: int
    n_measured: int
    pass_rate: float
    m_exponential: float
    m_exponential_err: float
    m_narcissus_sersic: float
    m_narcissus_sersic_err: float
    m_dr1_sersic: float
    m_dr1_sersic_err: float
    m_dr1_bulge_disk: float
    m_dr1_bulge_disk_err: float
    m_dr1_bulge_disk_knots: float
    m_dr1_bulge_disk_knots_err: float
    dm_dr1_sersic_vs_narcissus: float
    dm_dr1_sersic_vs_narcissus_err: float
    dm_dr1_bd_vs_narcissus: float
    dm_dr1_bd_vs_narcissus_err: float
    dm_dr1_bdk_vs_narcissus: float
    dm_dr1_bdk_vs_narcissus_err: float
    dm_dr1_bd_vs_exp: float
    dm_dr1_bd_vs_exp_err: float


def simulate_morphology_shear_bias(
    hlr_narcissus: np.ndarray,
    sersic_n_narcissus: np.ndarray,
    e_mag_narcissus: np.ndarray,
    hlr_dr1: np.ndarray,
    sersic_n_dr1: np.ndarray,
    e_mag_dr1: np.ndarray,
    *,
    snr: np.ndarray | float = 25.0,
    shear_est: str = "REGAUSS",
    psf_fwhm_arcsec: float = 0.70,
    psf_beta: float = 3.5,
    pixel_scale_arcsec: float = 0.187,
    stamp_size: int = 48,
    shear_step: float = 0.02,
    size_ratio_min: float = 0.707,
    seed: int = 123,
) -> MorphologyBiasResult:
    """Exact 90-degree CRN GalSim test of Delta m_morph from Euclid DR1 vs narcissus.population morphology."""
    import galsim

    n_gal = min(len(hlr_narcissus), len(hlr_dr1))
    h_narc = np.asarray(hlr_narcissus[:n_gal], dtype=np.float64)
    n_narc = np.asarray(sersic_n_narcissus[:n_gal], dtype=np.float64)
    e_narc = np.clip(np.asarray(e_mag_narcissus[:n_gal], dtype=np.float64), 0.0, 0.70)
    h_dr1 = np.asarray(hlr_dr1[:n_gal], dtype=np.float64)
    n_dr1 = np.asarray(sersic_n_dr1[:n_gal], dtype=np.float64)
    e_dr1 = np.clip(np.asarray(e_mag_dr1[:n_gal], dtype=np.float64), 0.0, 0.70)
    snr_arr = np.broadcast_to(np.asarray(snr, dtype=np.float64), (n_gal,))

    rng = np.random.default_rng(seed)
    psf = galsim.Moffat(beta=psf_beta, fwhm=psf_fwhm_arcsec)
    psf_im = psf.drawImage(nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec)
    phi = rng.uniform(0.0, np.pi, size=n_gal)

    keys = ("exp", "narc_ser", "dr1_ser", "dr1_bd", "dr1_bdk")
    m_lists: dict[str, list[float]] = {k: [] for k in keys}

    for i in range(n_gal):
        c2 = float(np.cos(2.0 * phi[i]))
        s2 = float(np.sin(2.0 * phi[i]))
        e1_n, e2_n = float(e_narc[i] * c2), float(e_narc[i] * s2)
        e1_d, e2_d = float(e_dr1[i] * c2), float(e_dr1[i] * s2)

        profs = {
            "exp": (_make_galaxy_profile(galsim, hlr_arcsec=float(h_dr1[i]), flux=1.0, sersic_n=1.0, model="exponential"), e1_d, e2_d),
            "narc_ser": (_make_galaxy_profile(galsim, hlr_arcsec=float(h_narc[i]), flux=1.0, sersic_n=float(n_narc[i]), model="sersic"), e1_n, e2_n),
            "dr1_ser": (_make_galaxy_profile(galsim, hlr_arcsec=float(h_dr1[i]), flux=1.0, sersic_n=float(n_dr1[i]), model="sersic"), e1_d, e2_d),
            "dr1_bd": (_make_galaxy_profile(galsim, hlr_arcsec=float(h_dr1[i]), flux=1.0, sersic_n=float(n_dr1[i]), model="bulge_disk"), e1_d, e2_d),
            "dr1_bdk": (_make_galaxy_profile(galsim, hlr_arcsec=float(h_dr1[i]), flux=1.0, sersic_n=float(n_dr1[i]), model="bulge_disk_knots", rng=rng), e1_d, e2_d),
        }

        # Calibrate shared unit-variance CRN noise realizations
        z_noise_0 = rng.normal(0.0, 1.0, size=(stamp_size, stamp_size))
        z_noise_90 = rng.normal(0.0, 1.0, size=(stamp_size, stamp_size))

        gal_ok = True
        g_vals: dict[str, list[float]] = {k: [] for k in keys}

        for k, (prof, e1_0, e2_0) in profs.items():
            ref_arr = galsim.Convolve(prof.shear(g1=e1_0, g2=e2_0), psf).drawImage(
                nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec
            ).array
            noise_sigma = float(np.sqrt(np.sum(ref_arr**2)) / max(float(snr_arr[i]), 5.0))
            for rot_sign, z_arr in [(1.0, z_noise_0), (-1.0, z_noise_90)]:
                p_rot = prof.shear(g1=rot_sign * e1_0, g2=rot_sign * e2_0)
                noise_arr = noise_sigma * z_arr
                for g_app in (+shear_step, -shear_step):
                    arr = galsim.Convolve(p_rot.shear(g1=g_app, g2=0.0), psf).drawImage(
                        nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec
                    ).array + noise_arr
                    ok, g1_m, _g2_m, tr = _measure_hsm_shear(arr, psf_im, pixel_scale_arcsec, galsim, shear_est=shear_est)
                    if not ok or tr < size_ratio_min:
                        gal_ok = False
                        break
                    g_vals[k].append(g1_m)
                if not gal_ok:
                    break
            if not gal_ok:
                break

        if not gal_ok:
            continue

        for k in keys:
            v = g_vals[k]
            resp = 0.5 * ((v[0] - v[1]) + (v[2] - v[3])) / (2.0 * shear_step)
            m_lists[k].append(resp - 1.0)

    n_meas = len(m_lists["exp"])
    if n_meas < 2:
        nan = float("nan")
        return MorphologyBiasResult(
            shear_est=shear_est, n_requested=n_gal, n_measured=n_meas, pass_rate=n_meas / max(n_gal, 1),
            m_exponential=nan, m_exponential_err=nan,
            m_narcissus_sersic=nan, m_narcissus_sersic_err=nan,
            m_dr1_sersic=nan, m_dr1_sersic_err=nan,
            m_dr1_bulge_disk=nan, m_dr1_bulge_disk_err=nan,
            m_dr1_bulge_disk_knots=nan, m_dr1_bulge_disk_knots_err=nan,
            dm_dr1_sersic_vs_narcissus=nan, dm_dr1_sersic_vs_narcissus_err=nan,
            dm_dr1_bd_vs_narcissus=nan, dm_dr1_bd_vs_narcissus_err=nan,
            dm_dr1_bdk_vs_narcissus=nan, dm_dr1_bdk_vs_narcissus_err=nan,
            dm_dr1_bd_vs_exp=nan, dm_dr1_bd_vs_exp_err=nan,
        )

    arrs = {k: np.asarray(m_lists[k], dtype=np.float64) for k in keys}

    def _ms(a: np.ndarray) -> tuple[float, float]:
        return float(np.mean(a)), float(np.std(a, ddof=1) / np.sqrt(len(a)))

    m_exp, m_exp_e = _ms(arrs["exp"])
    m_ns, m_ns_e = _ms(arrs["narc_ser"])
    m_ds, m_ds_e = _ms(arrs["dr1_ser"])
    m_bd, m_bd_e = _ms(arrs["dr1_bd"])
    m_bdk, m_bdk_e = _ms(arrs["dr1_bdk"])

    dm_ds_n, dm_ds_n_e = _ms(arrs["dr1_ser"] - arrs["narc_ser"])
    dm_bd_n, dm_bd_n_e = _ms(arrs["dr1_bd"] - arrs["narc_ser"])
    dm_bdk_n, dm_bdk_n_e = _ms(arrs["dr1_bdk"] - arrs["narc_ser"])
    dm_bd_e, dm_bd_e_e = _ms(arrs["dr1_bd"] - arrs["exp"])

    return MorphologyBiasResult(
        shear_est=shear_est,
        n_requested=n_gal,
        n_measured=n_meas,
        pass_rate=float(n_meas / max(n_gal, 1)),
        m_exponential=m_exp,
        m_exponential_err=m_exp_e,
        m_narcissus_sersic=m_ns,
        m_narcissus_sersic_err=m_ns_e,
        m_dr1_sersic=m_ds,
        m_dr1_sersic_err=m_ds_e,
        m_dr1_bulge_disk=m_bd,
        m_dr1_bulge_disk_err=m_bd_e,
        m_dr1_bulge_disk_knots=m_bdk,
        m_dr1_bulge_disk_knots_err=m_bdk_e,
        dm_dr1_sersic_vs_narcissus=dm_ds_n,
        dm_dr1_sersic_vs_narcissus_err=dm_ds_n_e,
        dm_dr1_bd_vs_narcissus=dm_bd_n,
        dm_dr1_bd_vs_narcissus_err=dm_bd_n_e,
        dm_dr1_bdk_vs_narcissus=dm_bdk_n,
        dm_dr1_bdk_vs_narcissus_err=dm_bdk_n_e,
        dm_dr1_bd_vs_exp=dm_bd_e,
        dm_dr1_bd_vs_exp_err=dm_bd_e_e,
    )
