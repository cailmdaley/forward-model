"""Curiosity Delta Burst 27: Euclid DR1 edge-on disk / high-ellipticity tails,
non-Gaussian shape noise, and outlier-clipping selection bias for UNIONS v2.2+
decoupled genshear (gs_0.4_smooth) vs ngmix Metacalibration
(mcal_0.707).

Strictly blind Euclid DR1 MER/VIS morphology + synthetic/injected Balrog mock
forensics:
- ZERO real UNIONS galaxy shear (e1, e2, g1, g2).
- ZERO Euclid Q1 data or references.
- Pure NumPy/SciPy implementation so it runs identically in both the
  narcissus (under live jaxtyping + beartype) and genshear
  environments.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np

__all__ = [
    "UNIONS_AREA_DEG2",
    "UNIONS_M_BUDGET",
    "UNIONS_C_BUDGET",
    "ARCMIN2_PER_SR",
    "dr1_sersic_to_ellipticity_and_size",
    "weighted_quantiles",
    "summarize_dr1_ellipticity_tail",
    "weighted_shape_noise_and_kurtosis",
    "compute_paired_crn_tail_metrics",
    "evaluate_clipping_and_weight_sweep",
    "compute_unions_fisher_s8_fom_and_bias",
    "shape_noise_kurtosis_covariance_impact",
]

UNIONS_AREA_DEG2: float = 4800.0
UNIONS_M_BUDGET: float = 3.0e-3
UNIONS_C_BUDGET: float = 3.0e-4
ARCMIN2_PER_SR: float = (180.0 / math.pi * 60.0) ** 2


def dr1_sersic_to_ellipticity_and_size(
    sersic_vis_radius_arcsec: np.ndarray,
    sersic_vis_axis_ratio: np.ndarray,
    sersic_vis_index: np.ndarray,
    *,
    hlr_min_arcsec: float = 0.02,
    hlr_max_arcsec: float = 10.0,
    q_min: float = 0.03,
) -> dict[str, np.ndarray]:
    """Convert Euclid DR1 VIS SourceXtractor++ Sersic fits to circularised
    half-light radius r_e = r_maj * sqrt(q) and shear-type ellipticity
    |e| = (1 - q) / (1 + q).
    """
    r_maj = np.asarray(sersic_vis_radius_arcsec, dtype=np.float64)
    q = np.asarray(sersic_vis_axis_ratio, dtype=np.float64)
    n_ser = np.asarray(sersic_vis_index, dtype=np.float64)

    valid = (
        np.isfinite(q)
        & (q > q_min)
        & (q <= 1.0)
        & np.isfinite(r_maj)
        & (r_maj > hlr_min_arcsec)
        & (r_maj < hlr_max_arcsec)
        & np.isfinite(n_ser)
        & (n_ser >= 0.25)
        & (n_ser <= 8.05)
    )
    q_safe = np.where(valid, q, 1.0)
    r_safe = np.where(valid, r_maj, np.nan)
    e_abs = np.where(valid, (1.0 - q_safe) / (1.0 + q_safe), np.nan)
    hlr_circ = np.where(valid, r_safe * np.sqrt(q_safe), np.nan)
    return {
        "e_abs": e_abs,
        "hlr_circ_arcsec": hlr_circ,
        "sersic_n": np.where(valid, n_ser, np.nan),
        "axis_ratio": np.where(valid, q, np.nan),
        "valid": valid,
    }


def weighted_quantiles(
    values: np.ndarray,
    weights: np.ndarray,
    qs: Sequence[float],
) -> np.ndarray:
    """Compute weighted quantiles over finite positive-weight entries."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not np.any(ok):
        return np.full(len(qs), np.nan, dtype=np.float64)
    v = v[ok]
    w = w[ok]
    order = np.argsort(v, kind="mergesort")
    v = v[order]
    w = w[order]
    cdf = (np.cumsum(w) - 0.5 * w) / float(np.sum(w))
    return np.interp(np.asarray(qs, dtype=np.float64), cdf, v)


def summarize_dr1_ellipticity_tail(
    e_abs: np.ndarray,
    sersic_n: np.ndarray,
    hlr_circ_arcsec: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    mer_ellipticity: np.ndarray | None = None,
) -> dict[str, Any]:
    """Summarize the Euclid DR1 intrinsic ellipticity, Sersic index, size,
    excess kurtosis, and high-|e| edge-on disk / irregular tail census.

    For random position angles phi ~ U[0, pi), each ellipticity component
    e_1 = |e| cos(2 phi) satisfies:
      - sigma_e,int = sqrt(<|e|^2> / 2)
      - kurtosis_excess(e_1) = 1.5 * <|e|^4> / <|e|^2>^2 - 3
    (exact zero for a 2D Gaussian / Rayleigh |e|).
    """
    ea = np.asarray(e_abs, dtype=np.float64)
    ns = np.asarray(sersic_n, dtype=np.float64)
    re = np.asarray(hlr_circ_arcsec, dtype=np.float64)
    w = np.ones_like(ea, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)

    ok = np.isfinite(ea) & np.isfinite(ns) & np.isfinite(re) & np.isfinite(w) & (w > 0.0)
    n_ok = int(np.sum(ok))
    if n_ok == 0:
        return {"n": 0, "n_eff": 0.0}

    ea, ns, re, w = ea[ok], ns[ok], re[ok], w[ok]
    wsum = float(np.sum(w))
    w2sum = float(np.sum(w * w))
    n_eff = (wsum * wsum) / max(w2sum, 1e-18)

    e2_mean = float(np.sum(w * ea * ea) / wsum)
    e4_mean = float(np.sum(w * (ea**4)) / wsum)
    sigma_e_int = math.sqrt(0.5 * e2_mean)
    kurt_ex_int = (1.5 * e4_mean / max(e2_mean * e2_mean, 1e-18)) - 3.0

    q_e = weighted_quantiles(ea, w, (0.16, 0.50, 0.84, 0.90, 0.95, 0.99))
    q_n = weighted_quantiles(ns, w, (0.16, 0.50, 0.84, 0.95))
    q_r = weighted_quantiles(re, w, (0.16, 0.50, 0.84, 0.95))

    def _wfrac(mask: np.ndarray) -> float:
        return float(np.sum(w[mask]) / wsum)

    m_edge_on = (ns < 1.5) & (ea > 0.7)
    m_extreme_edge_on = (ns < 1.5) & (ea > 0.8)
    m_high_e_bulge = (ns >= 1.5) & (ea > 0.7)
    m_round_bulge = (ns >= 2.5) & (ea < 0.3)
    m_disk_all = ns < 1.5
    m_low_n_irr = ns < 0.75

    out: dict[str, Any] = {
        "n": n_ok,
        "n_eff": float(n_eff),
        "e_abs_mean": float(np.sum(w * ea) / wsum),
        "e_abs_p16": float(q_e[0]),
        "e_abs_median": float(q_e[1]),
        "e_abs_p84": float(q_e[2]),
        "e_abs_p90": float(q_e[3]),
        "e_abs_p95": float(q_e[4]),
        "e_abs_p99": float(q_e[5]),
        "sigma_e_intrinsic": float(sigma_e_int),
        "kurtosis_excess_intrinsic": float(kurt_ex_int),
        "sersic_n_median": float(q_n[1]),
        "sersic_n_p16": float(q_n[0]),
        "sersic_n_p84": float(q_n[2]),
        "hlr_arcsec_median": float(q_r[1]),
        "hlr_arcsec_p16": float(q_r[0]),
        "hlr_arcsec_p84": float(q_r[2]),
        "f_e_gt_0p5": _wfrac(ea > 0.5),
        "f_e_gt_0p6": _wfrac(ea > 0.6),
        "f_e_gt_0p7": _wfrac(ea > 0.7),
        "f_e_gt_0p8": _wfrac(ea > 0.8),
        "f_disk_n_lt_1p5": _wfrac(m_disk_all),
        "f_edge_on_disk": _wfrac(m_edge_on),
        "f_extreme_edge_on_disk": _wfrac(m_extreme_edge_on),
        "f_high_e_bulge": _wfrac(m_high_e_bulge),
        "f_round_bulge": _wfrac(m_round_bulge),
        "f_low_n_irregular": _wfrac(m_low_n_irr),
        "edge_on_disk_median_hlr": float(weighted_quantiles(re[m_edge_on], w[m_edge_on], (0.5,))[0])
        if np.any(m_edge_on)
        else float("nan"),
        "edge_on_disk_median_n": float(weighted_quantiles(ns[m_edge_on], w[m_edge_on], (0.5,))[0])
        if np.any(m_edge_on)
        else float("nan"),
        "edge_on_disk_median_e": float(weighted_quantiles(ea[m_edge_on], w[m_edge_on], (0.5,))[0])
        if np.any(m_edge_on)
        else float("nan"),
        "round_bulge_median_hlr": float(weighted_quantiles(re[m_round_bulge], w[m_round_bulge], (0.5,))[0])
        if np.any(m_round_bulge)
        else float("nan"),
        "round_bulge_median_n": float(weighted_quantiles(ns[m_round_bulge], w[m_round_bulge], (0.5,))[0])
        if np.any(m_round_bulge)
        else float("nan"),
        "round_bulge_median_e": float(weighted_quantiles(ea[m_round_bulge], w[m_round_bulge], (0.5,))[0])
        if np.any(m_round_bulge)
        else float("nan"),
    }

    if mer_ellipticity is not None:
        me = np.asarray(mer_ellipticity, dtype=np.float64)[ok]
        ok_me = np.isfinite(me) & (me >= 0.0) & (me < 1.0)
        if np.any(ok_me):
            # Euclid MER m_ellipticity = 1 - b/a -> shear-type g = (1-q)/(1+q) = m_e / (2 - m_e)
            e_mer_g = np.where(ok_me, me / np.maximum(2.0 - me, 1e-6), np.nan)
            diff_me = np.abs(e_mer_g - ea)
            out["f_irregular_mer_mismatch"] = float(
                np.sum(w[ok_me & (diff_me > 0.15)]) / np.sum(w[ok_me])
            )
            out["median_abs_mer_sersic_de"] = float(
                weighted_quantiles(diff_me[ok_me], w[ok_me], (0.5,))[0]
            )
    return out


def weighted_shape_noise_and_kurtosis(
    e1: np.ndarray,
    e2: np.ndarray,
    weights: np.ndarray,
    *,
    r_total: float = 1.0,
) -> dict[str, float]:
    """Compute weighted per-component shape noise sigma_e, effective shear
    noise sigma_g_eff = sigma_e / R_total, excess kurtosis kappa_ex,
    observed high-|e| tail fractions, and Kish weighting efficiency.
    """
    x1 = np.asarray(e1, dtype=np.float64)
    x2 = np.asarray(e2, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    ok = np.isfinite(x1) & np.isfinite(x2) & np.isfinite(w) & (w > 0.0)
    n_ok = int(np.sum(ok))
    if n_ok < 4:
        return {
            "n": float(n_ok),
            "sigma_e": float("nan"),
            "sigma_g_eff": float("nan"),
            "kurtosis_e1": float("nan"),
            "kurtosis_e2": float("nan"),
            "kurtosis_mean": float("nan"),
            "e_obs_p95": float("nan"),
            "e_obs_p99": float("nan"),
            "frac_e_obs_gt_0p8": float("nan"),
            "frac_e_obs_gt_0p9": float("nan"),
            "frac_e_obs_gt_1p0": float("nan"),
            "kish_efficiency": float("nan"),
        }
    x1, x2, w = x1[ok], x2[ok], w[ok]
    wsum = float(np.sum(w))
    w2sum = float(np.sum(w * w))
    m1 = float(np.sum(w * x1) / wsum)
    m2 = float(np.sum(w * x2) / wsum)
    d1 = x1 - m1
    d2 = x2 - m2
    v1 = float(np.sum(w * d1 * d1) / wsum)
    v2 = float(np.sum(w * d2 * d2) / wsum)
    k1 = float(np.sum(w * (d1**4)) / wsum) / max(v1 * v1, 1e-18) - 3.0
    k2 = float(np.sum(w * (d2**4)) / wsum) / max(v2 * v2, 1e-18) - 3.0
    sig_e = math.sqrt(0.5 * (v1 + v2))
    r_safe = max(float(r_total), 1e-6)
    e_abs = np.hypot(x1, x2)
    qs = weighted_quantiles(e_abs, w, (0.95, 0.99))
    return {
        "n": float(n_ok),
        "sigma_e": float(sig_e),
        "sigma_g_eff": float(sig_e / r_safe),
        "kurtosis_e1": float(k1),
        "kurtosis_e2": float(k2),
        "kurtosis_mean": float(0.5 * (k1 + k2)),
        "e_obs_p95": float(qs[0]),
        "e_obs_p99": float(qs[1]),
        "frac_e_obs_gt_0p8": float(np.sum(w[e_abs > 0.8]) / wsum),
        "frac_e_obs_gt_0p9": float(np.sum(w[e_abs > 0.9]) / wsum),
        "frac_e_obs_gt_1p0": float(np.sum(w[e_abs > 1.0]) / wsum),
        "kish_efficiency": float((wsum * wsum) / max(w2sum * float(n_ok), 1e-18)),
    }


def compute_paired_crn_tail_metrics(
    *,
    e1_ns: np.ndarray,
    e2_ns: np.ndarray,
    e1_1p: np.ndarray,
    e1_1m: np.ndarray,
    r_shear_ns: np.ndarray,
    sel_ns: np.ndarray,
    sel_1p: np.ndarray,
    sel_1m: np.ndarray,
    w_ns: np.ndarray,
    w_1p: np.ndarray,
    w_1m: np.ndarray,
    r_total_internal_ns: np.ndarray | None = None,
    g_step: float = 0.02,
    n_parent: int | None = None,
    parent_density_arcmin2: float = 1.65,
) -> dict[str, float | int]:
    """Compute exact shear calibration, response variance, selection response,
    shape noise, and excess kurtosis from paired 90-deg CRN (ns, 1p, 1m)
    Balrog arms.

    Notes
    -----
    - r_shear_ns is the per-object shear response d e / d gamma (e.g.
      0.5 * (est.R[:,0,0] + est.R[:,1,1]) for genshear or
      0.5 * (R11 + R22) for ngmix.metacal).
    - R_sel is the exact sheared-arm selection + weight response
      (<e1_ns>_{sel_1p, w_1p} - <e1_ns>_{sel_1m, w_1m}) / (2 * g_step).
    - If r_total_internal_ns is provided (e.g. genshear's internal
      0.5 * (est.Rw[:,0,0] + est.Rw[:,1,1]) / est.w), we also report
      R_sel_internal = <r_total_internal_ns> - R_shear and
      m_internal_only (calibration using internal response alone without
      any external sheared-arm R_sel).
    """
    def _wmean(arr: np.ndarray, mask: np.ndarray, w: np.ndarray) -> float:
        m = np.asarray(mask, dtype=bool) & np.isfinite(arr) & np.isfinite(w) & (w > 0.0)
        if not np.any(m):
            return 0.0
        return float(np.sum(w[m] * arr[m]) / np.sum(w[m]))

    m_ns = (
        np.asarray(sel_ns, dtype=bool)
        & np.isfinite(e1_ns)
        & np.isfinite(e2_ns)
        & np.isfinite(r_shear_ns)
        & np.isfinite(w_ns)
        & (w_ns > 0.0)
    )
    m_1p = np.asarray(sel_1p, dtype=bool) & np.isfinite(e1_1p) & np.isfinite(w_1p) & (w_1p > 0.0)
    m_1m = np.asarray(sel_1m, dtype=bool) & np.isfinite(e1_1m) & np.isfinite(w_1m) & (w_1m > 0.0)

    r_shear = _wmean(r_shear_ns, m_ns, w_ns)
    if np.any(m_ns):
        w_sel = w_ns[m_ns]
        wsum = float(np.sum(w_sel))
        r_diff = r_shear_ns[m_ns] - r_shear
        r_shear_std = math.sqrt(float(np.sum(w_sel * r_diff * r_diff) / wsum))
    else:
        r_shear_std = float("nan")

    m_1p_sel = m_1p & np.isfinite(e1_ns)
    m_1m_sel = m_1m & np.isfinite(e1_ns)
    r_sel = (_wmean(e1_ns, m_1p_sel, w_1p) - _wmean(e1_ns, m_1m_sel, w_1m)) / (2.0 * g_step)
    r_total = max(r_shear + r_sel, 1e-6)

    num_diff = _wmean(e1_1p, m_1p, w_1p) - _wmean(e1_1m, m_1m, w_1m)
    m_bias = num_diff / (2.0 * g_step * r_total) - 1.0
    m_no_rsel = num_diff / (2.0 * g_step * max(r_shear, 1e-6)) - 1.0
    c1 = _wmean(e1_ns, m_ns, w_ns) / r_total
    c2 = _wmean(e2_ns, m_ns, w_ns) / r_total

    if r_total_internal_ns is not None:
        r_int_tot = _wmean(r_total_internal_ns, m_ns, w_ns)
        r_sel_internal = r_int_tot - r_shear
        m_internal_only = num_diff / (2.0 * g_step * max(r_int_tot, 1e-6)) - 1.0
    else:
        r_int_tot = r_shear
        r_sel_internal = 0.0
        m_internal_only = m_no_rsel

    # Paired 90-deg CRN jackknife/SE for m, R_sel, and c1 (pairs at 2k, 2k+1)
    n_pairs = len(e1_ns) // 2
    m_err = float("nan")
    r_sel_err = float("nan")
    c1_err = float("nan")
    if n_pairs >= 8:
        # Group into 20 jackknife blocks of intact 90-deg pairs for exact
        # error bars on ratio estimators (m, R_sel, c1) including selection
        n_jk = min(20, n_pairs)
        pair_idx = np.arange(n_pairs)
        blocks = np.array_split(pair_idx, n_jk)
        m_jk = np.empty(n_jk, dtype=np.float64)
        rsel_jk = np.empty(n_jk, dtype=np.float64)
        c1_jk = np.empty(n_jk, dtype=np.float64)
        for b_i, blk in enumerate(blocks):
            keep_pair = np.ones(n_pairs, dtype=bool)
            keep_pair[blk] = False
            keep = np.repeat(keep_pair, 2)
            if len(keep) < len(e1_ns):
                keep = np.concatenate([keep, np.zeros(len(e1_ns) - len(keep), dtype=bool)])
            rg_k = _wmean(r_shear_ns, m_ns & keep, w_ns)
            rs_k = (
                _wmean(e1_ns, m_1p_sel & keep, w_1p) - _wmean(e1_ns, m_1m_sel & keep, w_1m)
            ) / (2.0 * g_step)
            rt_k = max(rg_k + rs_k, 1e-6)
            nd_k = _wmean(e1_1p, m_1p & keep, w_1p) - _wmean(e1_1m, m_1m & keep, w_1m)
            m_jk[b_i] = nd_k / (2.0 * g_step * rt_k) - 1.0
            rsel_jk[b_i] = rs_k
            c1_jk[b_i] = _wmean(e1_ns, m_ns & keep, w_ns) / rt_k
        fac = (n_jk - 1.0) / float(n_jk)
        m_err = math.sqrt(fac * float(np.sum((m_jk - np.mean(m_jk)) ** 2)))
        r_sel_err = math.sqrt(fac * float(np.sum((rsel_jk - np.mean(rsel_jk)) ** 2)))
        c1_err = math.sqrt(fac * float(np.sum((c1_jk - np.mean(c1_jk)) ** 2)))

    n_tot = int(n_parent) if n_parent is not None else int(len(e1_ns))
    w_sel_ns = w_ns[m_ns]
    sum_w = float(np.sum(w_sel_ns))
    sum_w2 = float(np.sum(w_sel_ns * w_sel_ns))
    kish_n = (sum_w * sum_w / max(sum_w2, 1e-18)) if sum_w > 0.0 else 0.0
    n_eff = parent_density_arcmin2 * (kish_n / max(float(n_tot), 1.0))

    sn = weighted_shape_noise_and_kurtosis(
        e1_ns[m_ns], e2_ns[m_ns], w_ns[m_ns], r_total=r_total
    )

    return {
        "n_selected": int(np.sum(m_ns)),
        "sel_frac": float(np.mean(m_ns)),
        "R_shear": float(r_shear),
        "R_shear_std": float(r_shear_std),
        "R_sel": float(r_sel),
        "R_sel_err": float(r_sel_err),
        "R_sel_internal": float(r_sel_internal),
        "R_total": float(r_total),
        "R_total_internal": float(r_int_tot),
        "m": float(m_bias),
        "m_err": float(m_err),
        "m_no_rsel": float(m_no_rsel),
        "m_internal_only": float(m_internal_only),
        "c1": float(c1),
        "c1_err": float(c1_err),
        "c2": float(c2),
        "n_eff_arcmin2": float(n_eff),
        "sigma_e": float(sn["sigma_e"]),
        "sigma_g_eff": float(sn["sigma_g_eff"]),
        "kurtosis_e1": float(sn["kurtosis_e1"]),
        "kurtosis_e2": float(sn["kurtosis_e2"]),
        "kurtosis_mean": float(sn["kurtosis_mean"]),
        "e_obs_p95": float(sn["e_obs_p95"]),
        "e_obs_p99": float(sn["e_obs_p99"]),
        "frac_e_obs_gt_0p8": float(sn["frac_e_obs_gt_0p8"]),
        "frac_e_obs_gt_0p9": float(sn["frac_e_obs_gt_0p9"]),
        "frac_e_obs_gt_1p0": float(sn["frac_e_obs_gt_1p0"]),
        "kish_efficiency": float(sn["kish_efficiency"]),
    }


def evaluate_clipping_and_weight_sweep(
    *,
    e1_ns: np.ndarray,
    e2_ns: np.ndarray,
    e1_1p: np.ndarray,
    e2_1p: np.ndarray,
    e1_1m: np.ndarray,
    e2_1m: np.ndarray,
    r_shear_ns: np.ndarray,
    sel_ns: np.ndarray,
    sel_1p: np.ndarray,
    sel_1m: np.ndarray,
    w_ns: np.ndarray,
    w_1p: np.ndarray,
    w_1m: np.ndarray,
    r_total_internal_ns: np.ndarray | None = None,
    e_max_grid: Sequence[float] = (0.8, 0.9, 1.0, float("inf")),
    w_cap_quantiles: Sequence[float] = (0.95, 0.99, 0.995, 1.0),
    g_step: float = 0.02,
    parent_density_arcmin2: float = 1.65,
) -> dict[str, dict[str, Any]]:
    """Sweep post-hoc ellipticity clipping |e_obs| < e_max and upper-weight
    capping w <= w_q consistently across (ns, 1p, 1m) arms, contrasting
    naive clipping (ignoring R_sel_clip) against exact R_sel-corrected
    calibration.
    """
    e_abs_ns = np.hypot(e1_ns, e2_ns)
    e_abs_1p = np.hypot(e1_1p, e2_1p)
    e_abs_1m = np.hypot(e1_1m, e2_1m)

    e_sweep: dict[str, Any] = {}
    for emax in e_max_grid:
        label = "inf" if not math.isfinite(emax) else f"{emax:.1f}"
        if math.isfinite(emax):
            c_ns = sel_ns & (e_abs_ns < emax)
            c_1p = sel_1p & (e_abs_1p < emax)
            c_1m = sel_1m & (e_abs_1m < emax)
        else:
            c_ns, c_1p, c_1m = sel_ns, sel_1p, sel_1m
        e_sweep[label] = compute_paired_crn_tail_metrics(
            e1_ns=e1_ns,
            e2_ns=e2_ns,
            e1_1p=e1_1p,
            e1_1m=e1_1m,
            r_shear_ns=r_shear_ns,
            sel_ns=c_ns,
            sel_1p=c_1p,
            sel_1m=c_1m,
            w_ns=w_ns,
            w_1p=w_1p,
            w_1m=w_1m,
            r_total_internal_ns=r_total_internal_ns,
            g_step=g_step,
            parent_density_arcmin2=parent_density_arcmin2,
        )

    w_sweep: dict[str, Any] = {}
    ok_w = sel_ns & np.isfinite(w_ns) & (w_ns > 0.0)
    w_valid = w_ns[ok_w]
    for q in w_cap_quantiles:
        label = "uncapped" if q >= 1.0 else f"q{int(round(q * 1000)):03d}"
        if q < 1.0 and len(w_valid) > 10:
            w_cap = float(np.quantile(w_valid, q))
            wn = np.minimum(w_ns, w_cap)
            wp = np.minimum(w_1p, w_cap)
            wm = np.minimum(w_1m, w_cap)
        else:
            w_cap = float("inf")
            wn, wp, wm = w_ns, w_1p, w_1m
        met = compute_paired_crn_tail_metrics(
            e1_ns=e1_ns,
            e2_ns=e2_ns,
            e1_1p=e1_1p,
            e1_1m=e1_1m,
            r_shear_ns=r_shear_ns,
            sel_ns=sel_ns,
            sel_1p=sel_1p,
            sel_1m=sel_1m,
            w_ns=wn,
            w_1p=wp,
            w_1m=wm,
            r_total_internal_ns=r_total_internal_ns,
            g_step=g_step,
            parent_density_arcmin2=parent_density_arcmin2,
        )
        met["w_cap_value"] = float(w_cap) if math.isfinite(w_cap) else None
        w_sweep[label] = met

    return {"e_max_sweep": e_sweep, "w_cap_sweep": w_sweep}


def compute_unions_fisher_s8_fom_and_bias(
    n_eff: np.ndarray,
    sigma_e: np.ndarray,
    r_total: np.ndarray,
    *,
    delta_m: np.ndarray | None = None,
    z_means: tuple[float, ...] = (0.29, 0.44, 0.60, 0.85),
    sigma_m: tuple[float, ...] = (0.005, 0.005, 0.005, 0.006),
    sigma_dz: tuple[float, ...] = (0.015, 0.015, 0.018, 0.022),
    area_deg2: float = UNIONS_AREA_DEG2,
    ell_min: float = 30.0,
    ell_max: float = 2000.0,
    n_ell: int = 20,
) -> dict[str, float]:
    """UNIONS 4-bin cosmic-shear Fisher forecast for sigma(S_8),
    FoM(S_8, Omega_m), and exact linear Fisher parameter bias
    Delta S_8 / sigma(S_8) from any uncalibrated tomographic multiplicative
    bias vector delta_m = (m_S1, m_S2, m_S3, m_S4).
    """
    n_eff_arr = np.maximum(np.asarray(n_eff, dtype=np.float64), 1e-4)
    sig_e_arr = np.asarray(sigma_e, dtype=np.float64)
    r_tot_arr = np.maximum(np.asarray(r_total, dtype=np.float64), 1e-3)
    zm = np.asarray(z_means, dtype=np.float64)
    n_bins = len(n_eff_arr)

    f_sky = area_deg2 / 41252.96125
    edges = np.geomspace(ell_min, ell_max, n_ell + 1)
    ell = np.sqrt(edges[:-1] * edges[1:])
    d_ell = edges[1:] - edges[:-1]
    n_modes = (2.0 * ell + 1.0) * d_ell * f_sky

    noise = (sig_e_arr / r_tot_arr) ** 2 / (n_eff_arr * ARCMIN2_PER_SR)
    ii, jj = np.triu_indices(n_bins)

    theta0 = np.array([0.81, 0.30, 0.5] + [0.0] * (2 * n_bins), dtype=np.float64)

    def _cl_pairs(theta: np.ndarray) -> np.ndarray:
        s8, om, a_ia = theta[0], theta[1], theta[2]
        m_b = theta[3 : 3 + n_bins]
        dz_b = theta[3 + n_bins : 3 + 2 * n_bins]
        z_eff = np.maximum(zm + dz_b, 0.08)
        ell_pivot = 300.0 * (om / 0.30) ** 0.35
        shape = 2.4e-8 * (ell / ell_pivot) ** (-0.82) / (1.0 + (ell / (2.2 * ell_pivot)) ** 0.65)
        amp_b = (1.0 + m_b) * (z_eff / 0.55) ** 1.15
        ia_b = -0.04 * a_ia * (0.55 / z_eff) ** 0.6
        cl = np.empty((len(ii), n_ell), dtype=np.float64)
        s8_fac = (s8 / 0.81) ** 2 * (om / 0.30) ** 0.45
        for p_idx, (i, j) in enumerate(zip(ii, jj)):
            gg = s8_fac * amp_b[i] * amp_b[j] * shape
            gi = (s8 / 0.81) * (amp_b[i] * ia_b[j] + amp_b[j] * ia_b[i]) * 0.5 * shape
            cl[p_idx] = gg + gi
        return cl

    cl0 = _cl_pairs(theta0)
    c_mat = np.zeros((n_bins, n_bins, n_ell), dtype=np.float64)
    for p_idx, (i, j) in enumerate(zip(ii, jj)):
        c_mat[i, j] = cl0[p_idx]
        c_mat[j, i] = cl0[p_idx]
    for b in range(n_bins):
        c_mat[b, b] += noise[b]

    n_p = len(theta0)
    dcl = np.zeros((n_p, len(ii), n_ell), dtype=np.float64)
    eps = np.array([1e-4, 1e-4, 1e-3] + [1e-4] * (2 * n_bins), dtype=np.float64)
    for k in range(n_p):
        tp = theta0.copy()
        tm = theta0.copy()
        tp[k] += eps[k]
        tm[k] -= eps[k]
        dcl[k] = (_cl_pairs(tp) - _cl_pairs(tm)) / (2.0 * eps[k])

    fisher = np.zeros((n_p, n_p), dtype=np.float64)
    dcl_sys = None
    if delta_m is not None:
        th_sys = theta0.copy()
        th_sys[3 : 3 + n_bins] = np.asarray(delta_m, dtype=np.float64)
        dcl_sys = _cl_pairs(th_sys) - cl0

    b_vec = np.zeros(n_p, dtype=np.float64)
    for l_idx in range(n_ell):
        cinv = np.linalg.inv(c_mat[:, :, l_idx])
        dm = np.zeros((n_p, n_bins, n_bins), dtype=np.float64)
        for k in range(n_p):
            for p_idx, (i, j) in enumerate(zip(ii, jj)):
                dm[k, i, j] = dcl[k, p_idx, l_idx]
                dm[k, j, i] = dcl[k, p_idx, l_idx]
        cinv_dm = np.einsum("ij,kjl->kil", cinv, dm)
        fisher += 0.5 * n_modes[l_idx] * np.einsum("kij,lji->kl", cinv_dm, cinv_dm)
        if dcl_sys is not None:
            ds = np.zeros((n_bins, n_bins), dtype=np.float64)
            for p_idx, (i, j) in enumerate(zip(ii, jj)):
                ds[i, j] = dcl_sys[p_idx, l_idx]
                ds[j, i] = dcl_sys[p_idx, l_idx]
            cinv_ds = cinv @ ds
            b_vec += 0.5 * n_modes[l_idx] * np.einsum("kij,ji->k", cinv_dm, cinv_ds)

    prior_sig = np.array(
        [0.20, 0.10, 2.0] + list(sigma_m[:n_bins]) + list(sigma_dz[:n_bins]),
        dtype=np.float64,
    )
    fisher += np.diag(1.0 / (prior_sig**2))
    cov = np.linalg.inv(fisher)
    sig_s8 = math.sqrt(float(cov[0, 0]))
    sig_om = math.sqrt(float(cov[1, 1]))
    det_2d = max(float(np.linalg.det(cov[:2, :2])), 1e-30)

    if dcl_sys is not None:
        dtheta = cov @ b_vec
        ds8 = float(dtheta[0])
        dom = float(dtheta[1])
    else:
        ds8 = 0.0
        dom = 0.0

    return {
        "sigma_s8": float(sig_s8),
        "sigma_om": float(sig_om),
        "fom_s8_om": float(1.0 / math.sqrt(det_2d)),
        "delta_s8": float(ds8),
        "delta_s8_over_sigma": float(ds8 / max(sig_s8, 1e-12)),
        "delta_om": float(dom),
        "delta_om_over_sigma": float(dom / max(sig_om, 1e-12)),
    }


def shape_noise_kurtosis_covariance_impact(
    kurtosis_mean: float,
    n_eff_arcmin2: float,
    *,
    area_deg2: float = UNIONS_AREA_DEG2,
    pixel_area_arcmin2: float = 1.0,
) -> dict[str, float]:
    """Quantify the impact of non-Gaussian shape-noise excess kurtosis on:
      1. 2-point angular power-spectrum covariance (connected trispectrum term
         Delta Var(N_ell) / Var_G(N_ell) ~ kappa_ex / (2 * N_gal_survey)),
      2. Per-pixel weak-lensing map non-Gaussianity (kappa_pix = kappa_ex / N_pix)
         relevant to field-level / beyond-2pt statistics.
    """
    n_gal_survey = max(float(n_eff_arcmin2) * float(area_deg2) * 3600.0, 1.0)
    n_gal_pix = max(float(n_eff_arcmin2) * float(pixel_area_arcmin2), 1e-6)
    k = float(kurtosis_mean)
    return {
        "n_gal_survey": float(n_gal_survey),
        "n_gal_per_pixel": float(n_gal_pix),
        "cl_trispectrum_var_frac": float(k / (2.0 * n_gal_survey)),
        "map_pixel_excess_kurtosis": float(k / n_gal_pix),
    }
