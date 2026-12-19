"""Euclid DR1 red/bulge vs blue/disk differential shear calibration
(Delta m_red-blue) and IA-split / 3x2pt closure for UNIONS v2.2+.

Implements:
1. Euclid DR1 Wide North S1-S4 red/bulge vs blue/disk classification and
   tomographic morphology, color, chromatic-PSF, and 3"-blending census.
2. Paired 90-deg CRN Balrog differential shear-calibration estimators
   (m_red, m_blue, Delta m_red-blue, Delta c_red-blue, R_gamma, R_sel,
   sigma_e) with paired tile-jackknife errors and exact 3-way physical
   decomposition into (i) morphology/Sersic + edge-on |e| tail,
   (ii) MegaCam chromatic PSF (before vs after Burst 12 2-color
   correction), and (iii) crowding/blending environment.
3. Mock UNIONS red-vs-blue IA-split null test propagation (spurious
   Delta S_8 and fake blue-galaxy A_IA^blue) and 4,582.4 deg^2 5-bin
   frostz x 4-bin source 3x2pt NLA/TATT Fisher forecasts.

Strictly Euclid DR1-only and blinded (synthetic/Balrog shear and mock
Fisher forecasts only; zero real UNIONS galaxy shear).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

# UNIONS v2.2+ survey & calibration constants
UNIONS_3X2PT_AREA_DEG2: float = 4582.4
UNIONS_M_BUDGET: float = 0.003
UNIONS_S8_SIGMA_GATE: float = 0.25
ARCMIN2_PER_SR: float = (180.0 * 60.0 / math.pi) ** 2

# Default tomographic bin redshift centers for UNIONS S1-S4 and frostz L1-L5
DEFAULT_SOURCE_Z_MEANS: tuple[float, float, float, float] = (0.29, 0.44, 0.60, 0.85)
DEFAULT_LENS_Z_MEANS: tuple[float, float, float, float, float] = (0.16, 0.27, 0.39, 0.52, 0.68)

# Observed UNIONS (g - i) red-sequence valley thresholds across S1-S4
# (tracks 4000A-break red-sequence color evolution with redshift)
DEFAULT_GI_RED_THRESHOLDS: dict[str, float] = {
    "S1": 1.15,
    "S2": 1.35,
    "S3": 1.55,
    "S4": 1.75,
}
DEFAULT_REST_UR_THRESHOLD: float = 2.0
DEFAULT_BULGE_SERSIC_THRESHOLD: float = 2.0

# Empirical BFE-deconfounded MegaCam r-band chromatic PSF 2-color fits
# from Curiosity Delta Burst 12 (burst12_empirical_chrom_sims.json: emp_2col_tomo).
# dT/T_chrom = c0 + c1 * (g-r - gr_ref) + c2 * (r-i - ri_ref)
BURST12_EMP_2COL_TOMO: dict[str, dict[str, float]] = {
    "S1": {
        "gr_ref": 1.2592101097106934,
        "ri_ref": 0.4806244224309921,
        "c0": -0.0002872902241195042,
        "c1": -0.004705493795008907,
        "c2": -0.007263380931701043,
        "rms_after": 0.002369125376017971,
    },
    "S2": {
        "gr_ref": 1.2592101097106934,
        "ri_ref": 0.4806244224309921,
        "c0": -0.00226169174452127,
        "c1": -0.006423390270519009,
        "c2": -0.006739765465416833,
        "rms_after": 0.003025569763171552,
    },
    "S3": {
        "gr_ref": 1.2592101097106934,
        "ri_ref": 0.4806244224309921,
        "c0": -0.0069988297592979915,
        "c1": -0.007052853028685408,
        "c2": -0.014962326745649403,
        "rms_after": 0.003988051930507235,
    },
    "S4": {
        "gr_ref": 1.2592101097106934,
        "ri_ref": 0.4806244224309921,
        "c0": -0.006030381854836349,
        "c1": -0.009915935460160105,
        "c2": -0.005090606287682136,
        "rms_after": 0.003539921727137062,
    },
    "global": {
        "gr_ref": 1.2592101097106934,
        "ri_ref": 0.4806244224309921,
        "c0": -0.004370782676823348,
        "c1": -0.007375156983202119,
        "c2": -0.01082737447241343,
        "rms_after": 0.003807038424953688,
    },
}


def dr1_sersic_to_ellipticity_and_size(
    radius_major_arcsec: np.ndarray,
    axis_ratio: np.ndarray,
    sersic_index: np.ndarray,
) -> dict[str, np.ndarray]:
    """Convert Euclid DR1 VIS Sersic fit parameters into circularized HLR,
    intrinsic ellipticity |e| = (1 - q)/(1 + q), and validity mask.
    """
    r_maj = np.asarray(radius_major_arcsec, dtype=np.float64)
    q = np.asarray(axis_ratio, dtype=np.float64)
    n_s = np.asarray(sersic_index, dtype=np.float64)
    valid = (
        np.isfinite(r_maj)
        & np.isfinite(q)
        & np.isfinite(n_s)
        & (r_maj > 0.02)
        & (r_maj < 15.0)
        & (q > 0.02)
        & (q <= 1.0)
        & (n_s >= 0.3)
        & (n_s <= 8.0)
    )
    q_safe = np.clip(np.where(valid, q, 1.0), 0.02, 1.0)
    r_safe = np.where(valid, r_maj, np.nan)
    e_abs = np.where(valid, (1.0 - q_safe) / (1.0 + q_safe), np.nan)
    hlr_circ = np.where(valid, r_safe * np.sqrt(q_safe), np.nan)
    return {
        "e_abs": e_abs,
        "hlr_circ_arcsec": hlr_circ,
        "sersic_n": np.where(valid, n_s, np.nan),
        "valid": valid,
    }


def classify_red_vs_blue(
    *,
    g_minus_i: np.ndarray | None = None,
    rest_u_minus_r: np.ndarray | None = None,
    sersic_n: np.ndarray | None = None,
    gi_threshold: float = 1.40,
    rest_ur_threshold: float = DEFAULT_REST_UR_THRESHOLD,
    sersic_threshold: float = DEFAULT_BULGE_SERSIC_THRESHOLD,
) -> dict[str, np.ndarray]:
    """Classify galaxies into red vs blue (observed g-i and rest-frame u-r)
    and bulge vs disk (Euclid VIS Sersic index n_VIS).
    """
    out: dict[str, np.ndarray] = {}
    if g_minus_i is not None:
        gi = np.asarray(g_minus_i, dtype=np.float64)
        valid_gi = np.isfinite(gi) & (gi > -1.0) & (gi < 5.0)
        out["valid_gi"] = valid_gi
        out["is_red_gi"] = valid_gi & (gi >= float(gi_threshold))
        out["is_blue_gi"] = valid_gi & (gi < float(gi_threshold))
    if rest_u_minus_r is not None:
        ur = np.asarray(rest_u_minus_r, dtype=np.float64)
        valid_ur = np.isfinite(ur) & (ur > -1.0) & (ur < 6.0)
        out["valid_rest_ur"] = valid_ur
        out["is_red_rest"] = valid_ur & (ur >= float(rest_ur_threshold))
        out["is_blue_rest"] = valid_ur & (ur < float(rest_ur_threshold))
    if sersic_n is not None:
        ns = np.asarray(sersic_n, dtype=np.float64)
        valid_n = np.isfinite(ns) & (ns >= 0.3) & (ns <= 8.0)
        out["valid_morph"] = valid_n
        out["is_bulge"] = valid_n & (ns >= float(sersic_threshold))
        out["is_disk"] = valid_n & (ns < float(sersic_threshold))
    return out


def compute_chromatic_psf_dt_over_t(
    g_minus_r: np.ndarray,
    r_minus_i: np.ndarray,
    tomo_bin: str = "global",
    *,
    corrected: bool = False,
) -> np.ndarray:
    """Evaluate empirical BFE-deconfounded MegaCam r-band chromatic PSF size
    shift Delta T / T from Curiosity Delta Burst 12 (emp_2col_tomo).

    Redder galaxies have larger (g-r, r-i) and therefore smaller effective
    r-band PSF size (negative c1, c2 from alpha_emp = -0.4293).
    When corrected=True, returns the zero-mean Burst-12 2-color-corrected
    expectation (0.0 array; per-object stochastic SED residual has RMS
    given by BURST12_EMP_2COL_TOMO[bin]['rms_after']).
    """
    gr = np.asarray(g_minus_r, dtype=np.float64)
    ri = np.asarray(r_minus_i, dtype=np.float64)
    if corrected:
        return np.zeros_like(gr, dtype=np.float64)
    key = tomo_bin if tomo_bin in BURST12_EMP_2COL_TOMO else "global"
    p = BURST12_EMP_2COL_TOMO[key]
    return p["c0"] + p["c1"] * (gr - p["gr_ref"]) + p["c2"] * (ri - p["ri_ref"])


def _weighted_mean(values: np.ndarray, weights: np.ndarray, mask: np.ndarray) -> float:
    m = mask & np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(m):
        return float("nan")
    return float(np.sum(weights[m] * values[m]) / np.sum(weights[m]))


def _weighted_median(values: np.ndarray, weights: np.ndarray, mask: np.ndarray) -> float:
    m = mask & np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not np.any(m):
        return float("nan")
    v = values[m]
    w = weights[m]
    order = np.argsort(v)
    v_s = v[order]
    w_s = w[order]
    cdf = np.cumsum(w_s) / np.sum(w_s)
    return float(np.interp(0.5, cdf, v_s))


def _summarize_subpop(
    mask: np.ndarray,
    hlr_circ: np.ndarray,
    sersic_n: np.ndarray,
    e_abs: np.ndarray,
    blend_3arcsec: np.ndarray,
    g_minus_i: np.ndarray,
    g_minus_r: np.ndarray,
    r_minus_i: np.ndarray,
    dt_over_t_uncorr: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float | int]:
    m = np.asarray(mask, dtype=bool) & np.isfinite(weights) & (weights > 0.0)
    n_obj = int(np.sum(m))
    if n_obj == 0:
        return {"n": 0}
    e_ok = m & np.isfinite(e_abs)
    w_e = weights[e_ok]
    e_v = e_abs[e_ok]
    sig_e_int = (
        math.sqrt(0.5 * float(np.sum(w_e * e_v * e_v) / np.sum(w_e)))
        if np.any(e_ok)
        else float("nan")
    )
    edge_on = (sersic_n < 1.5) & (e_abs >= 0.7)
    return {
        "n": n_obj,
        "w_sum": float(np.sum(weights[m])),
        "hlr_mean_arcsec": _weighted_mean(hlr_circ, weights, m),
        "hlr_median_arcsec": _weighted_median(hlr_circ, weights, m),
        "sersic_n_mean": _weighted_mean(sersic_n, weights, m),
        "sersic_n_median": _weighted_median(sersic_n, weights, m),
        "e_abs_mean": _weighted_mean(e_abs, weights, m),
        "sigma_e_intrinsic": float(sig_e_int),
        "f_e_gt_0p7": _weighted_mean((e_abs >= 0.7).astype(np.float64), weights, e_ok),
        "f_edge_on_disk": _weighted_mean(edge_on.astype(np.float64), weights, m & np.isfinite(sersic_n) & np.isfinite(e_abs)),
        "blend_rate_3arcsec": _weighted_mean(blend_3arcsec.astype(np.float64), weights, m),
        "g_minus_i_mean": _weighted_mean(g_minus_i, weights, m),
        "g_minus_r_mean": _weighted_mean(g_minus_r, weights, m),
        "r_minus_i_mean": _weighted_mean(r_minus_i, weights, m),
        "dt_over_t_uncorr_mean": _weighted_mean(dt_over_t_uncorr, weights, m),
    }


def summarize_red_blue_census(
    *,
    hlr_circ: np.ndarray,
    sersic_n: np.ndarray,
    e_abs: np.ndarray,
    blend_3arcsec: np.ndarray,
    g_minus_i: np.ndarray,
    g_minus_r: np.ndarray,
    r_minus_i: np.ndarray,
    rest_u_minus_r: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    tomo_bin: str = "global",
    gi_threshold: float | None = None,
) -> dict[str, Any]:
    """Summarize red vs blue (observed g-i color split, rest-frame u-r split,
    and Euclid VIS Sersic bulge-vs-disk morphology split) for a tomographic bin.
    """
    n_tot = len(hlr_circ)
    w = np.ones(n_tot, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    thr = DEFAULT_GI_RED_THRESHOLDS.get(tomo_bin, 1.40) if gi_threshold is None else float(gi_threshold)

    cls = classify_red_vs_blue(
        g_minus_i=g_minus_i,
        rest_u_minus_r=rest_u_minus_r,
        sersic_n=sersic_n,
        gi_threshold=thr,
    )
    dt_uncorr = compute_chromatic_psf_dt_over_t(g_minus_r, r_minus_i, tomo_bin=tomo_bin, corrected=False)

    valid_gi = cls["valid_gi"]
    is_red_gi = cls["is_red_gi"]
    is_blue_gi = cls["is_blue_gi"]
    valid_m = cls["valid_morph"]
    is_bulge = cls["is_bulge"]
    is_disk = cls["is_disk"]

    f_red_gi = _weighted_mean(is_red_gi.astype(np.float64), w, valid_gi)
    f_bulge = _weighted_mean(is_bulge.astype(np.float64), w, valid_m)
    f_red_rest = (
        _weighted_mean(cls["is_red_rest"].astype(np.float64), w, cls["valid_rest_ur"])
        if rest_u_minus_r is not None
        else float("nan")
    )

    red_gi_s = _summarize_subpop(is_red_gi, hlr_circ, sersic_n, e_abs, blend_3arcsec, g_minus_i, g_minus_r, r_minus_i, dt_uncorr, w)
    blue_gi_s = _summarize_subpop(is_blue_gi, hlr_circ, sersic_n, e_abs, blend_3arcsec, g_minus_i, g_minus_r, r_minus_i, dt_uncorr, w)
    bulge_s = _summarize_subpop(is_bulge, hlr_circ, sersic_n, e_abs, blend_3arcsec, g_minus_i, g_minus_r, r_minus_i, dt_uncorr, w)
    disk_s = _summarize_subpop(is_disk, hlr_circ, sersic_n, e_abs, blend_3arcsec, g_minus_i, g_minus_r, r_minus_i, dt_uncorr, w)

    # Agreement between color split and morphology split
    both_valid = valid_gi & valid_m
    p_bulge_given_red = _weighted_mean(is_bulge.astype(np.float64), w, both_valid & is_red_gi)
    p_disk_given_blue = _weighted_mean(is_disk.astype(np.float64), w, both_valid & is_blue_gi)

    return {
        "tomo_bin": tomo_bin,
        "n_total": int(n_tot),
        "gi_threshold": float(thr),
        "f_red_gi": float(f_red_gi),
        "f_red_rest_ur": float(f_red_rest),
        "f_bulge_morph": float(f_bulge),
        "p_bulge_given_red": float(p_bulge_given_red),
        "p_disk_given_blue": float(p_disk_given_blue),
        "red_color": red_gi_s,
        "blue_color": blue_gi_s,
        "bulge_morph": bulge_s,
        "disk_morph": disk_s,
        "delta_red_minus_blue": {
            "delta_hlr_arcsec": float(red_gi_s.get("hlr_mean_arcsec", float("nan")) - blue_gi_s.get("hlr_mean_arcsec", float("nan"))),
            "delta_sersic_n": float(red_gi_s.get("sersic_n_mean", float("nan")) - blue_gi_s.get("sersic_n_mean", float("nan"))),
            "delta_sigma_e_int": float(red_gi_s.get("sigma_e_intrinsic", float("nan")) - blue_gi_s.get("sigma_e_intrinsic", float("nan"))),
            "delta_blend_rate_3arcsec": float(red_gi_s.get("blend_rate_3arcsec", float("nan")) - blue_gi_s.get("blend_rate_3arcsec", float("nan"))),
            "delta_g_minus_i": float(red_gi_s.get("g_minus_i_mean", float("nan")) - blue_gi_s.get("g_minus_i_mean", float("nan"))),
            "delta_dt_over_t_uncorr": float(red_gi_s.get("dt_over_t_uncorr_mean", float("nan")) - blue_gi_s.get("dt_over_t_uncorr_mean", float("nan"))),
        },
    }


# ---------------------------------------------------------------------------
# Paired 90-deg CRN Calibration & Tile-Jackknife Differential Estimators
# ---------------------------------------------------------------------------
def _eval_gs_subset(
    e1_ns: np.ndarray,
    e2_ns: np.ndarray,
    e1_1p: np.ndarray,
    e1_1m: np.ndarray,
    w_ns: np.ndarray,
    w_1p: np.ndarray,
    w_1m: np.ndarray,
    r_shear_ns: np.ndarray,
    rw_ns: np.ndarray,
    mask: np.ndarray,
    g_step: float,
) -> tuple[float, float, float, float, float]:
    """Evaluate (m, c1, R_gamma, R_sel, sigma_e) for genshear smooth-weight estimator."""
    ok_ns = mask & np.isfinite(e1_ns) & np.isfinite(e2_ns) & np.isfinite(w_ns) & np.isfinite(rw_ns) & (w_ns > 0.0)
    ok_1p = mask & np.isfinite(e1_1p) & np.isfinite(w_1p) & (w_1p > 0.0)
    ok_1m = mask & np.isfinite(e1_1m) & np.isfinite(w_1m) & (w_1m > 0.0)

    denom_rw = float(np.sum(rw_ns[ok_ns]))
    wsum_ns = float(np.sum(w_ns[ok_ns]))
    if denom_rw <= 1e-12 or wsum_ns <= 1e-12:
        return (float("nan"), float("nan"), float("nan"), float("nan"), float("nan"))

    num_1p = float(np.sum(w_1p[ok_1p] * e1_1p[ok_1p]))
    num_1m = float(np.sum(w_1m[ok_1m] * e1_1m[ok_1m]))
    num_ns = float(np.sum(w_ns[ok_ns] * e1_ns[ok_ns]))

    m_val = (num_1p - num_1m) / (2.0 * g_step * denom_rw) - 1.0
    c1_val = num_ns / denom_rw

    r_tot = denom_rw / wsum_ns
    ok_rs = ok_ns & np.isfinite(r_shear_ns)
    r_gam = float(np.sum(w_ns[ok_rs] * r_shear_ns[ok_rs]) / max(float(np.sum(w_ns[ok_rs])), 1e-12))
    r_sel = r_tot - r_gam

    e1_m = num_ns / wsum_ns
    e2_m = float(np.sum(w_ns[ok_ns] * e2_ns[ok_ns]) / wsum_ns)
    v1 = float(np.sum(w_ns[ok_ns] * (e1_ns[ok_ns] - e1_m) ** 2) / wsum_ns)
    v2 = float(np.sum(w_ns[ok_ns] * (e2_ns[ok_ns] - e2_m) ** 2) / wsum_ns)
    sig_e = math.sqrt(0.5 * (v1 + v2)) / max(r_tot, 1e-6)
    return (float(m_val), float(c1_val), float(r_gam), float(r_sel), float(sig_e))


def _eval_mcal_subset(
    e1_ns: np.ndarray,
    e2_ns: np.ndarray,
    e1_1p: np.ndarray,
    e1_1m: np.ndarray,
    sel_ns: np.ndarray,
    sel_1p: np.ndarray,
    sel_1m: np.ndarray,
    r_gamma_ns: np.ndarray,
    sel_mcal_1p: np.ndarray,
    sel_mcal_1m: np.ndarray,
    sel_mcal_2p: np.ndarray,
    sel_mcal_2m: np.ndarray,
    mask: np.ndarray,
    g_step: float,
    mcal_step: float = 0.01,
) -> tuple[float, float, float, float, float]:
    """Evaluate (m, c1, R_gamma, R_sel, sigma_e) for ngmix Metacalibration."""
    ok_ns = mask & sel_ns & np.isfinite(e1_ns) & np.isfinite(e2_ns) & np.isfinite(r_gamma_ns)
    ok_1p = mask & sel_1p & np.isfinite(e1_1p)
    ok_1m = mask & sel_1m & np.isfinite(e1_1m)
    if not (np.any(ok_ns) and np.any(ok_1p) and np.any(ok_1m)):
        return (float("nan"), float("nan"), float("nan"), float("nan"), float("nan"))

    r_gam = float(np.mean(r_gamma_ns[ok_ns]))

    def _mean_if(arr: np.ndarray, m_sel: np.ndarray) -> float:
        mm = mask & m_sel & np.isfinite(arr)
        return float(np.mean(arr[mm])) if np.any(mm) else 0.0

    rsel_1 = (_mean_if(e1_ns, sel_mcal_1p) - _mean_if(e1_ns, sel_mcal_1m)) / (2.0 * mcal_step)
    rsel_2 = (_mean_if(e2_ns, sel_mcal_2p) - _mean_if(e2_ns, sel_mcal_2m)) / (2.0 * mcal_step)
    r_sel = 0.5 * (rsel_1 + rsel_2)
    r_tot = r_gam + r_sel
    if abs(r_tot) <= 1e-6:
        return (float("nan"), float("nan"), float(r_gam), float(r_sel), float("nan"))

    g1_1p = float(np.mean(e1_1p[ok_1p]))
    g1_1m = float(np.mean(e1_1m[ok_1m]))
    g1_ns = float(np.mean(e1_ns[ok_ns]))
    m_val = (g1_1p - g1_1m) / (2.0 * g_step * r_tot) - 1.0
    c1_val = g1_ns / r_tot

    v1 = float(np.var(e1_ns[ok_ns]))
    v2 = float(np.var(e2_ns[ok_ns]))
    sig_e = math.sqrt(0.5 * (v1 + v2)) / max(abs(r_tot), 1e-6)
    return (float(m_val), float(c1_val), float(r_gam), float(r_sel), float(sig_e))


def _jackknife_se(values: np.ndarray) -> float:
    ok = np.isfinite(values)
    n = int(np.sum(ok))
    if n < 2:
        return float("nan")
    v = values[ok]
    mean = float(np.mean(v))
    return float(math.sqrt(((n - 1.0) / n) * float(np.sum((v - mean) ** 2))))


def compute_differential_red_blue_calibration(
    data: Mapping[str, np.ndarray],
    *,
    estimator: str = "gs_0.4_smooth",
    g_step: float = 0.02,
    mcal_step: float = 0.01,
) -> dict[str, Any]:
    """Compute exact (m_red, m_blue, Delta m_red-blue, Delta c_red-blue,
    R_gamma, R_sel, sigma_e) with paired tile-level jackknife uncertainties.

    Expected keys in `data`:
      - `is_red` (bool array), `tile_id` (int array)
      - `e1_ns`, `e2_ns`, `e1_1p`, `e1_1m`
      - For `gs_0.4_smooth`: `w_ns`, `w_1p`, `w_1m`, `r_shear_ns`, `rw_ns`
      - For `mcal_0.707`: `sel_ns`, `sel_1p`, `sel_1m`, `r_gamma_ns`,
        `sel_mcal_1p`, `sel_mcal_1m`, `sel_mcal_2p`, `sel_mcal_2m`
    """
    is_red = np.asarray(data["is_red"], dtype=bool)
    is_blue = ~is_red
    tile_id = np.asarray(data["tile_id"], dtype=np.int64)
    unique_tiles = np.unique(tile_id)
    n_tiles = len(unique_tiles)

    def _eval(mask: np.ndarray) -> tuple[float, float, float, float, float]:
        if estimator == "gs_0.4_smooth":
            return _eval_gs_subset(
                data["e1_ns"], data["e2_ns"], data["e1_1p"], data["e1_1m"],
                data["w_ns"], data["w_1p"], data["w_1m"],
                data["r_shear_ns"], data["rw_ns"], mask, g_step,
            )
        if estimator == "mcal_0.707":
            return _eval_mcal_subset(
                data["e1_ns"], data["e2_ns"], data["e1_1p"], data["e1_1m"],
                data["sel_ns"], data["sel_1p"], data["sel_1m"],
                data["r_gamma_ns"],
                data["sel_mcal_1p"], data["sel_mcal_1m"],
                data["sel_mcal_2p"], data["sel_mcal_2m"],
                mask, g_step, mcal_step,
            )
        raise ValueError(f"Unknown estimator: {estimator}")

    m_r, c_r, rg_r, rs_r, se_r = _eval(is_red)
    m_b, c_b, rg_b, rs_b, se_b = _eval(is_blue)
    m_all, c_all, rg_all, rs_all, se_all = _eval(np.ones_like(is_red, dtype=bool))

    jk_mr = np.empty(n_tiles, dtype=np.float64)
    jk_mb = np.empty(n_tiles, dtype=np.float64)
    jk_dm = np.empty(n_tiles, dtype=np.float64)
    jk_cr = np.empty(n_tiles, dtype=np.float64)
    jk_cb = np.empty(n_tiles, dtype=np.float64)
    jk_dc = np.empty(n_tiles, dtype=np.float64)
    jk_mall = np.empty(n_tiles, dtype=np.float64)

    for idx, t in enumerate(unique_tiles):
        keep = tile_id != t
        mr_i, cr_i, _, _, _ = _eval(is_red & keep)
        mb_i, cb_i, _, _, _ = _eval(is_blue & keep)
        ma_i, _, _, _, _ = _eval(keep)
        jk_mr[idx] = mr_i
        jk_mb[idx] = mb_i
        jk_dm[idx] = mr_i - mb_i
        jk_cr[idx] = cr_i
        jk_cb[idx] = cb_i
        jk_dc[idx] = cr_i - cb_i
        jk_mall[idx] = ma_i

    return {
        "estimator": estimator,
        "n_tiles": int(n_tiles),
        "n_red": int(np.sum(is_red)),
        "n_blue": int(np.sum(is_blue)),
        "m_red": float(m_r),
        "m_red_err": _jackknife_se(jk_mr),
        "c_red": float(c_r),
        "c_red_err": _jackknife_se(jk_cr),
        "R_gamma_red": float(rg_r),
        "R_sel_red": float(rs_r),
        "R_total_red": float(rg_r + rs_r),
        "sigma_e_red": float(se_r),
        "m_blue": float(m_b),
        "m_blue_err": _jackknife_se(jk_mb),
        "c_blue": float(c_b),
        "c_blue_err": _jackknife_se(jk_cb),
        "R_gamma_blue": float(rg_b),
        "R_sel_blue": float(rs_b),
        "R_total_blue": float(rg_b + rs_b),
        "sigma_e_blue": float(se_b),
        "m_all": float(m_all),
        "m_all_err": _jackknife_se(jk_mall),
        "c_all": float(c_all),
        "R_gamma_all": float(rg_all),
        "R_sel_all": float(rs_all),
        "sigma_e_all": float(se_all),
        "delta_m_red_blue": float(m_r - m_b),
        "delta_m_red_blue_err": _jackknife_se(jk_dm),
        "delta_c_red_blue": float(c_r - c_b),
        "delta_c_red_blue_err": _jackknife_se(jk_dc),
        "_jk_dm": jk_dm.tolist(),
    }


def decompose_delta_m_mechanisms(
    *,
    morph_only: Mapping[str, Any],
    morph_plus_chrom_uncorr: Mapping[str, Any],
    full_uncorr: Mapping[str, Any],
    full_2col_corr: Mapping[str, Any],
) -> dict[str, Any]:
    """Exact 3-way CRN physical decomposition of Delta m_red-blue with paired
    tile-jackknife error propagation:
      Delta m_total_uncorr = Delta m_morph + Delta m_chrom_uncorr + Delta m_blend
      Delta m_total_2col_corr = Delta m_morph + Delta m_chrom_2col_resid + Delta m_blend
    """
    dm_morph = float(morph_only["delta_m_red_blue"])
    dm_mc = float(morph_plus_chrom_uncorr["delta_m_red_blue"])
    dm_full_u = float(full_uncorr["delta_m_red_blue"])
    dm_full_c = float(full_2col_corr["delta_m_red_blue"])

    dm_chrom_u = dm_mc - dm_morph
    dm_blend = dm_full_u - dm_mc
    dm_chrom_c = dm_full_c - dm_morph - dm_blend

    jk_morph = np.asarray(morph_only["_jk_dm"], dtype=np.float64)
    jk_mc = np.asarray(morph_plus_chrom_uncorr["_jk_dm"], dtype=np.float64)
    jk_fu = np.asarray(full_uncorr["_jk_dm"], dtype=np.float64)
    jk_fc = np.asarray(full_2col_corr["_jk_dm"], dtype=np.float64)

    return {
        "delta_m_morph": float(dm_morph),
        "delta_m_morph_err": _jackknife_se(jk_morph),
        "delta_m_chrom_uncorr": float(dm_chrom_u),
        "delta_m_chrom_uncorr_err": _jackknife_se(jk_mc - jk_morph),
        "delta_m_chrom_2col_resid": float(dm_chrom_c),
        "delta_m_chrom_2col_resid_err": _jackknife_se(jk_fc - jk_morph - (jk_fu - jk_mc)),
        "delta_m_blend": float(dm_blend),
        "delta_m_blend_err": _jackknife_se(jk_fu - jk_mc),
        "delta_m_total_uncorr": float(dm_full_u),
        "delta_m_total_uncorr_err": _jackknife_se(jk_fu),
        "delta_m_total_2col_corr": float(dm_full_c),
        "delta_m_total_2col_corr_err": _jackknife_se(jk_fc),
        "chrom_mitigation_delta": float(dm_full_u - dm_full_c),
        "chrom_mitigation_err": _jackknife_se(jk_fu - jk_fc),
    }


# ---------------------------------------------------------------------------
# Stage 3: Mock Red-vs-Blue IA Split & 5-bin frostz 3x2pt NLA/TATT Fisher
# ---------------------------------------------------------------------------
def _c_ia_kernel(z: np.ndarray, a1: float, eta1: float, z0: float = 0.62) -> np.ndarray:
    """Standard NLA intrinsic-alignment kernel C_1(z) (normalized to UNIONS S1-S4)."""
    return -0.036 * a1 * ((1.0 + z) / (1.0 + z0)) ** eta1 / (0.65 + 0.35 * (1.0 + z))


def propagate_red_blue_ia_split_bias(
    delta_m_red_blue: Sequence[float],
    f_red: Sequence[float],
    *,
    n_eff_total: Sequence[float] = (1.30, 1.55, 1.65, 1.95),
    sigma_e_red: Sequence[float] = (0.24, 0.25, 0.26, 0.27),
    sigma_e_blue: Sequence[float] = (0.28, 0.29, 0.30, 0.31),
    z_means: Sequence[float] = DEFAULT_SOURCE_Z_MEANS,
    a_ia_red_true: float = 4.0,
    a_ia_blue_true: float = 0.0,
    area_deg2: float = UNIONS_3X2PT_AREA_DEG2,
    ell_min: float = 30.0,
    ell_max: float = 2000.0,
    n_ell: int = 20,
) -> dict[str, Any]:
    """Propagate uncalibrated Delta m_red-blue under a single bin-level scalar
    calibration m_b into a mock UNIONS red-vs-blue cosmic-shear IA-split test.

    When a single scalar m_b = f_red m_red + (1 - f_red) m_blue is applied:
      delta_m_red  = +(1 - f_red) * Delta m_red-blue
      delta_m_blue = -f_red * Delta m_red-blue
    """
    dm_rb = np.asarray(delta_m_red_blue, dtype=np.float64)
    fr = np.clip(np.asarray(f_red, dtype=np.float64), 0.05, 0.95)
    n_tot = np.asarray(n_eff_total, dtype=np.float64)
    se_r = np.asarray(sigma_e_red, dtype=np.float64)
    se_b = np.asarray(sigma_e_blue, dtype=np.float64)
    zm = np.asarray(z_means, dtype=np.float64)
    n_bins = len(zm)

    dm_red = (1.0 - fr) * dm_rb
    dm_blue = -fr * dm_rb

    f_sky = float(area_deg2) / 41252.96125
    edges = np.geomspace(ell_min, ell_max, n_ell + 1)
    ell = np.sqrt(edges[:-1] * edges[1:])
    d_ell = edges[1:] - edges[:-1]
    n_modes = (2.0 * ell + 1.0) * d_ell * f_sky
    ii, jj = np.triu_indices(n_bins)

    def _fit_subsample(
        n_eff_sub: np.ndarray,
        sig_e_sub: np.ndarray,
        a_ia_0: float,
        dm_sys: np.ndarray,
    ) -> dict[str, float]:
        noise = (sig_e_sub**2) / (np.maximum(n_eff_sub, 1e-4) * ARCMIN2_PER_SR)
        # Parameters: [S_8, Omega_m, A_IA, dz_1..dz_4]
        theta0 = np.array([0.81, 0.30, a_ia_0] + [0.0] * n_bins, dtype=np.float64)

        def _cl(th: np.ndarray, m_vec: np.ndarray) -> np.ndarray:
            s8, om, a_ia = th[0], th[1], th[2]
            dz = th[3 : 3 + n_bins]
            z_eff = np.maximum(zm + dz, 0.08)
            ell_piv = 300.0 * (om / 0.30) ** 0.35
            shape = 2.4e-8 * (ell / ell_piv) ** (-0.82) / (1.0 + (ell / (2.2 * ell_piv)) ** 0.65)
            amp = (1.0 + m_vec) * (z_eff / 0.55) ** 1.15
            c_ia = _c_ia_kernel(z_eff, a_ia, 0.0)
            s8_fac = (s8 / 0.81) ** 2 * (om / 0.30) ** 0.45
            out = np.empty((len(ii), n_ell), dtype=np.float64)
            for p_idx, (i, j) in enumerate(zip(ii, jj)):
                gg = s8_fac * amp[i] * amp[j] * shape
                gi = (s8 / 0.81) * (amp[i] * c_ia[j] + amp[j] * c_ia[i]) * 0.5 * shape
                ii_t = (1.0 + m_vec[i]) * (1.0 + m_vec[j]) * c_ia[i] * c_ia[j] * 0.35 * shape
                out[p_idx] = gg + gi + ii_t
            return out

        m0 = np.zeros(n_bins, dtype=np.float64)
        cl0 = _cl(theta0, m0)
        dcl_sys = _cl(theta0, dm_sys) - cl0

        c_mat = np.zeros((n_bins, n_bins, n_ell), dtype=np.float64)
        for p_idx, (i, j) in enumerate(zip(ii, jj)):
            c_mat[i, j] = cl0[p_idx]
            c_mat[j, i] = cl0[p_idx]
        for b in range(n_bins):
            c_mat[b, b] += noise[b]

        n_p = len(theta0)
        eps = np.array([1e-4, 1e-4, 1e-3] + [1e-4] * n_bins, dtype=np.float64)
        dcl = np.zeros((n_p, len(ii), n_ell), dtype=np.float64)
        for k in range(n_p):
            tp = theta0.copy()
            tm = theta0.copy()
            tp[k] += eps[k]
            tm[k] -= eps[k]
            dcl[k] = (_cl(tp, m0) - _cl(tm, m0)) / (2.0 * eps[k])

        fisher = np.zeros((n_p, n_p), dtype=np.float64)
        b_vec = np.zeros(n_p, dtype=np.float64)
        for l_idx in range(n_ell):
            cinv = np.linalg.inv(c_mat[:, :, l_idx])
            dm_arr = np.zeros((n_p, n_bins, n_bins), dtype=np.float64)
            ds = np.zeros((n_bins, n_bins), dtype=np.float64)
            for p_idx, (i, j) in enumerate(zip(ii, jj)):
                ds[i, j] = dcl_sys[p_idx, l_idx]
                ds[j, i] = dcl_sys[p_idx, l_idx]
                for k in range(n_p):
                    dm_arr[k, i, j] = dcl[k, p_idx, l_idx]
                    dm_arr[k, j, i] = dcl[k, p_idx, l_idx]
            cinv_dm = np.einsum("ij,kjl->kil", cinv, dm_arr)
            fisher += 0.5 * n_modes[l_idx] * np.einsum("kij,lji->kl", cinv_dm, cinv_dm)
            cinv_ds = cinv @ ds
            b_vec += 0.5 * n_modes[l_idx] * np.einsum("kij,ji->k", cinv_dm, cinv_ds)

        prior_sig = np.array([0.20, 0.10, 5.0] + [0.015, 0.015, 0.018, 0.022][:n_bins], dtype=np.float64)
        fisher += np.diag(1.0 / (prior_sig**2))
        cov = np.linalg.inv(fisher)
        dth = cov @ b_vec

        # Also evaluate fixed-cosmology (S8, Om fixed from full sample) IA-split bias:
        # this is the classic red-vs-blue IA-only test where cosmology is held fixed!
        f_ia_only = fisher[2:, 2:]
        cov_ia_only = np.linalg.inv(f_ia_only)
        dth_ia_only = cov_ia_only @ b_vec[2:]

        return {
            "sigma_s8": float(math.sqrt(cov[0, 0])),
            "delta_s8": float(dth[0]),
            "delta_s8_over_sigma": float(dth[0] / math.sqrt(cov[0, 0])),
            "sigma_a_ia": float(math.sqrt(cov[2, 2])),
            "delta_a_ia": float(dth[2]),
            "delta_a_ia_over_sigma": float(dth[2] / math.sqrt(cov[2, 2])),
            "sigma_a_ia_fixed_cosmo": float(math.sqrt(cov_ia_only[0, 0])),
            "delta_a_ia_fixed_cosmo": float(dth_ia_only[0]),
            "delta_a_ia_fixed_cosmo_over_sigma": float(dth_ia_only[0] / math.sqrt(cov_ia_only[0, 0])),
        }

    red_res = _fit_subsample(n_tot * fr, se_r, a_ia_red_true, dm_red)
    blue_res = _fit_subsample(n_tot * (1.0 - fr), se_b, a_ia_blue_true, dm_blue)

    # Red-vs-blue split null test (independent shape noise dominates, plus cosmic variance cancels ~50% in S8 diff)
    # Conservative: shape-noise-dominated quadrature with 0.65 CV cancellation factor on S8 diff
    sig_diff_s8 = math.sqrt(red_res["sigma_s8"] ** 2 + blue_res["sigma_s8"] ** 2) * 0.80
    delta_s8_rb = red_res["delta_s8"] - blue_res["delta_s8"]
    sig_diff_aia = math.sqrt(red_res["sigma_a_ia_fixed_cosmo"] ** 2 + blue_res["sigma_a_ia_fixed_cosmo"] ** 2)
    delta_aia_rb = red_res["delta_a_ia_fixed_cosmo"] - blue_res["delta_a_ia_fixed_cosmo"]

    return {
        "delta_m_red_residual": dm_red.tolist(),
        "delta_m_blue_residual": dm_blue.tolist(),
        "red_subsample": red_res,
        "blue_subsample": blue_res,
        "spurious_delta_s8_red_minus_blue": float(delta_s8_rb),
        "sigma_delta_s8_red_minus_blue": float(sig_diff_s8),
        "spurious_delta_s8_red_minus_blue_over_sigma": float(delta_s8_rb / max(sig_diff_s8, 1e-12)),
        "spurious_blue_a_ia_fixed_cosmo": float(blue_res["delta_a_ia_fixed_cosmo"]),
        "spurious_blue_a_ia_fixed_cosmo_over_sigma": float(blue_res["delta_a_ia_fixed_cosmo_over_sigma"]),
        "spurious_delta_a_ia_red_minus_blue": float(delta_aia_rb),
        "spurious_delta_a_ia_red_minus_blue_over_sigma": float(delta_aia_rb / max(sig_diff_aia, 1e-12)),
    }


def compute_3x2pt_nla_tatt_fisher_bias(
    delta_m_red_blue: Sequence[float],
    f_red: Sequence[float],
    *,
    delta_f_red_lens_env: float = 0.08,
    delta_f_red_balrog_mismatch: float = 0.03,
    n_eff_sources: Sequence[float] = (1.30, 1.55, 1.65, 1.95),
    sigma_e_sources: Sequence[float] = (0.27, 0.28, 0.29, 0.30),
    n_eff_lenses: Sequence[float] = (0.12, 0.22, 0.28, 0.32, 0.25),
    z_sources: Sequence[float] = DEFAULT_SOURCE_Z_MEANS,
    z_lenses: Sequence[float] = DEFAULT_LENS_Z_MEANS,
    area_deg2: float = UNIONS_3X2PT_AREA_DEG2,
    ell_min: float = 30.0,
    ell_max: float = 1500.0,
    n_ell: int = 18,
) -> dict[str, Any]:
    """Mock 4,582.4 deg^2 5-bin frostz (L1-L5) x 4-bin source (S1-S4) 3x2pt
    Fisher forecast under BOTH NLA and TATT intrinsic alignment models.

    Models two physical leakage channels of Delta m_red-blue into full-sample 3x2pt:
      1. Lens-environment morphology-density modulation in GGL (gG):
         near dense frostz lenses, the local red fraction shifts by
         delta_f_red_lens_env (weighted by lens-source overlap), inducing
         delta_m_GGL(L, S) = delta_f_red_lens_env * overlap(L, S) * Delta m_red-blue(S).
      2. Redshift-tilted Balrog/survey f_red mismatch in cosmic shear + GGL:
         delta_m_global(S) = delta_f_red_balrog_mismatch * (z_S - z_bar) / 0.3 * Delta m_red-blue(S).
    """
    dm_rb = np.asarray(delta_m_red_blue, dtype=np.float64)
    fr = np.asarray(f_red, dtype=np.float64)
    zs = np.asarray(z_sources, dtype=np.float64)
    zl = np.asarray(z_lenses, dtype=np.float64)
    ns_b = len(zs)
    nl_b = len(zl)
    n_fields = nl_b + ns_b  # [L1..L5, S1..S4]

    f_sky = float(area_deg2) / 41252.96125
    edges = np.geomspace(ell_min, ell_max, n_ell + 1)
    ell = np.sqrt(edges[:-1] * edges[1:])
    d_ell = edges[1:] - edges[:-1]
    n_modes = (2.0 * ell + 1.0) * d_ell * f_sky

    noise_l = 1.0 / (np.maximum(np.asarray(n_eff_lenses, dtype=np.float64), 1e-4) * ARCMIN2_PER_SR)
    noise_s = (np.asarray(sigma_e_sources, dtype=np.float64) ** 2) / (
        np.maximum(np.asarray(n_eff_sources, dtype=np.float64), 1e-4) * ARCMIN2_PER_SR
    )
    noise_all = np.concatenate([noise_l, noise_s])

    # Lens-source redshift overlap matrix (for boost / physical association morphology-density shift)
    overlap_ls = np.exp(-0.5 * ((zl[:, None] - zs[None, :]) / 0.15) ** 2)
    z_bar = float(np.mean(zs))
    dm_cs_tilt = float(delta_f_red_balrog_mismatch) * ((zs - z_bar) / 0.30) * dm_rb
    dm_ggl_env = float(delta_f_red_lens_env) * overlap_ls * dm_rb[None, :]

    def _run_model(ia_model: str) -> dict[str, Any]:
        # NLA: [S8, Om, A1, eta1, b1..b5, m1..m4, dz1..dz4] (17 params)
        # TATT: [S8, Om, A1, eta1, A2, eta2, b_TA, b1..b5, m1..m4, dz1..dz4] (20 params)
        if ia_model == "NLA":
            ia_names = ["A_1", "eta_1"]
            ia_fid = [0.7, 0.0]
            ia_priors = [3.0, 3.0]
        elif ia_model == "TATT":
            ia_names = ["A_1", "eta_1", "A_2", "eta_2", "b_TA"]
            ia_fid = [0.7, 0.0, -0.5, 0.0, 1.0]
            ia_priors = [3.0, 3.0, 3.0, 3.0, 2.0]
        else:
            raise ValueError(f"Unknown IA model: {ia_model}")

        n_ia = len(ia_fid)
        b_fid = [1.3, 1.5, 1.7, 1.9, 2.1][:nl_b]
        theta0 = np.array([0.81, 0.30] + ia_fid + b_fid + [0.0] * (2 * ns_b), dtype=np.float64)
        n_p = len(theta0)

        def _c_matrix(th: np.ndarray, dm_cs_ext: np.ndarray, dm_ggl_ext: np.ndarray) -> np.ndarray:
            s8, om = th[0], th[1]
            a1, eta1 = th[2], th[3]
            if ia_model == "TATT":
                a2, eta2, b_ta = th[4], th[5], th[6]
            else:
                a2, eta2, b_ta = 0.0, 0.0, 0.0
            b_g = th[2 + n_ia : 2 + n_ia + nl_b]
            m_s = th[2 + n_ia + nl_b : 2 + n_ia + nl_b + ns_b]
            dz_s = th[2 + n_ia + nl_b + ns_b :]
            z_s_eff = np.maximum(zs + dz_s, 0.08)

            ell_piv = 300.0 * (om / 0.30) ** 0.35
            shape_gg = 2.4e-8 * (ell / ell_piv) ** (-0.82) / (1.0 + (ell / (2.2 * ell_piv)) ** 0.65)
            shape_tt = shape_gg * (ell / 300.0) ** 0.30  # TATT tidal-torquing steeper small-scale shape
            s8_fac = (s8 / 0.81) ** 2 * (om / 0.30) ** 0.45

            c_ia1 = _c_ia_kernel(z_s_eff, a1, eta1)[:, None] * (1.0 + 0.12 * b_ta * (ell[None, :] / 300.0) ** 0.15)
            c_ia2 = _c_ia_kernel(z_s_eff, a2, eta2)[:, None] * 0.45 * np.ones_like(ell[None, :])

            cmat = np.zeros((n_fields, n_fields, n_ell), dtype=np.float64)
            # Galaxy clustering (gg): diagonal + small neighbor overlap
            for i in range(nl_b):
                k_fac = 1.6e-5 * (b_g[i] ** 2) * s8_fac * (0.4 / max(zl[i], 0.1)) ** 0.5
                cmat[i, i] = k_fac * (ell / 100.0) ** (-1.15) / (1.0 + (ell / 800.0) ** 0.5)

            # Cosmic shear (GG)
            amp_s = (1.0 + m_s + dm_cs_ext) * (z_s_eff / 0.55) ** 1.15
            for i in range(ns_b):
                for j in range(i, ns_b):
                    gg = s8_fac * amp_s[i] * amp_s[j] * shape_gg
                    gi = (s8 / 0.81) * 0.5 * (
                        amp_s[i] * (c_ia1[j] * shape_gg + c_ia2[j] * shape_tt)
                        + amp_s[j] * (c_ia1[i] * shape_gg + c_ia2[i] * shape_tt)
                    )
                    ii_t = (1.0 + m_s[i]) * (1.0 + m_s[j]) * (
                        0.35 * c_ia1[i] * c_ia1[j] * shape_gg + 0.20 * c_ia2[i] * c_ia2[j] * shape_tt
                    )
                    val = gg + gi + ii_t
                    cmat[nl_b + i, nl_b + j] = val
                    cmat[nl_b + j, nl_b + i] = val

            # Galaxy-galaxy lensing (gG) constructed with physical cross-correlation
            # coefficient r_gG <= 0.45 so C(ell) is strictly positive-definite at all ell.
            for li in range(nl_b):
                c_ll = cmat[li, li]
                for si in range(ns_b):
                    c_ss_base = s8_fac * (amp_s[si] ** 2) * shape_gg
                    geo = np.sqrt(np.maximum(c_ll * c_ss_base, 1e-30))
                    # Lensing efficiency for background sources (z_s > z_l)
                    eff = max(0.0, (z_s_eff[si] - zl[li]) / max(z_s_eff[si], 0.1))
                    m_eff = 1.0 + m_s[si] + dm_cs_ext[si] + dm_ggl_ext[li, si]
                    g_lens = 0.38 * eff * (m_eff / max(1.0 + m_s[si] + dm_cs_ext[si], 0.1)) * geo
                    # Physical lens-source IA contamination proportional to overlap
                    g_ia = (
                        0.30
                        * overlap_ls[li, si]
                        * m_eff
                        * geo
                        * (c_ia1[si] + 0.5 * c_ia2[si] * (ell / 300.0) ** 0.15)
                        / max((z_s_eff[si] / 0.55) ** 1.15, 0.2)
                    )
                    val = g_lens + g_ia
                    cmat[li, nl_b + si] = val
                    cmat[nl_b + si, li] = val

            return cmat

        z_cs = np.zeros(ns_b, dtype=np.float64)
        z_ggl = np.zeros((nl_b, ns_b), dtype=np.float64)
        c0 = _c_matrix(theta0, z_cs, z_ggl)
        c_obs = c0.copy()
        for f_i in range(n_fields):
            c_obs[f_i, f_i] += noise_all[f_i]

        eps = np.full(n_p, 1e-4, dtype=np.float64)
        eps[2 : 2 + n_ia] = 1e-3
        dc = np.zeros((n_p, n_fields, n_fields, n_ell), dtype=np.float64)
        for k in range(n_p):
            tp = theta0.copy()
            tm = theta0.copy()
            tp[k] += eps[k]
            tm[k] -= eps[k]
            dc[k] = (_c_matrix(tp, z_cs, z_ggl) - _c_matrix(tm, z_cs, z_ggl)) / (2.0 * eps[k])

        # Three systematic scenarios: (a) lens-env GGL only, (b) z-tilt only, (c) combined
        ds_env = _c_matrix(theta0, z_cs, dm_ggl_env) - c0
        ds_tilt = _c_matrix(theta0, dm_cs_tilt, z_ggl) - c0
        ds_both = _c_matrix(theta0, dm_cs_tilt, dm_ggl_env) - c0

        fisher = np.zeros((n_p, n_p), dtype=np.float64)
        b_env = np.zeros(n_p, dtype=np.float64)
        b_tilt = np.zeros(n_p, dtype=np.float64)
        b_both = np.zeros(n_p, dtype=np.float64)

        for l_idx in range(n_ell):
            cinv = np.linalg.inv(c_obs[:, :, l_idx])
            cinv_dc = np.einsum("ij,kjl->kil", cinv, dc[:, :, :, l_idx])
            fisher += 0.5 * n_modes[l_idx] * np.einsum("kij,lji->kl", cinv_dc, cinv_dc)
            b_env += 0.5 * n_modes[l_idx] * np.einsum("kij,ji->k", cinv_dc, cinv @ ds_env[:, :, l_idx])
            b_tilt += 0.5 * n_modes[l_idx] * np.einsum("kij,ji->k", cinv_dc, cinv @ ds_tilt[:, :, l_idx])
            b_both += 0.5 * n_modes[l_idx] * np.einsum("kij,ji->k", cinv_dc, cinv @ ds_both[:, :, l_idx])

        prior_sig = np.array(
            [0.20, 0.10]
            + ia_priors
            + [1.5] * nl_b
            + [0.005, 0.005, 0.005, 0.006][:ns_b]
            + [0.015, 0.015, 0.018, 0.022][:ns_b],
            dtype=np.float64,
        )
        fisher += np.diag(1.0 / (prior_sig**2))
        cov = np.linalg.inv(fisher)
        sig = np.sqrt(np.diag(cov))

        def _pack(b_v: np.ndarray) -> dict[str, float]:
            dth = cov @ b_v
            res = {
                "delta_s8": float(dth[0]),
                "delta_s8_over_sigma": float(dth[0] / sig[0]),
                "delta_om": float(dth[1]),
                "delta_om_over_sigma": float(dth[1] / sig[1]),
                "delta_a1": float(dth[2]),
                "delta_a1_over_sigma": float(dth[2] / sig[2]),
                "delta_eta1": float(dth[3]),
                "delta_eta1_over_sigma": float(dth[3] / sig[3]),
            }
            if ia_model == "TATT":
                res["delta_a2"] = float(dth[4])
                res["delta_a2_over_sigma"] = float(dth[4] / sig[4])
            return res

        return {
            "ia_model": ia_model,
            "sigma_s8": float(sig[0]),
            "sigma_om": float(sig[1]),
            "sigma_a1": float(sig[2]),
            "sigma_eta1": float(sig[3]),
            "sigma_a2": float(sig[4]) if ia_model == "TATT" else None,
            "lens_env_ggl_only": _pack(b_env),
            "z_tilt_only": _pack(b_tilt),
            "combined": _pack(b_both),
        }

    return {
        "area_deg2": float(area_deg2),
        "delta_f_red_lens_env": float(delta_f_red_lens_env),
        "delta_f_red_balrog_mismatch": float(delta_f_red_balrog_mismatch),
        "f_red_bins": fr.tolist(),
        "delta_m_red_blue_bins": dm_rb.tolist(),
        "NLA": _run_model("NLA"),
        "TATT": _run_model("TATT"),
    }
