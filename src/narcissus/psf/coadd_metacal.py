"""Coupled MegaCam non-static PSF + Euclid DR1 morphology coadd Metacal calibration utilities.

Provides exact 90-degree shape-noise-cancelled, jackknife-calibrated estimators for:
- Multiplicative shear bias `m` (`m_all`, `m_small`, `m_large`),
- Additive PSF ellipticity leakage `alpha_psf` and PSF-residual leakage `beta_dpsf`,
- Smooth Stein size-split residuals `delta_m_size = m_small - m_large` and `delta_e_size`,
- Exact 2x2 factorial interaction decomposition testing whether PSF interpolation error
  and galaxy morphology prior (Euclid DR1 vs narcissus baseline) interact linearly or
  non-linearly.

HARD BLINDING WALL: Strictly mock image simulation calibration utilities.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "CoaddMetacalSummary",
    "FactorialInteractionResult",
    "calibrate_coupled_coadd_metacal",
    "compute_psf_morphology_interaction",
    "moffat_fwhm_from_T",
]


@dataclass(frozen=True)
class CoaddMetacalSummary:
    """Paired 90-deg CRN Metacal calibration summary for one (stratum, morph, psf_method) cell."""

    m_all: float
    m_all_err: float
    c1_all: float
    c1_all_err: float
    c2_all: float
    c2_all_err: float
    alpha_psf: float
    alpha_psf_err: float
    beta_dpsf: float
    beta_dpsf_err: float
    m_small: float
    m_small_err: float
    m_large: float
    m_large_err: float
    delta_m_size: float
    delta_m_size_err: float
    delta_e_size: float
    delta_e_size_err: float
    mean_R11: float
    n_pairs_eff: int
    # Per-jackknife-block estimates for exact correlated difference/interaction propagation
    jk_m_all: tuple[float, ...] = ()
    jk_alpha_psf: tuple[float, ...] = ()
    jk_delta_m_size: tuple[float, ...] = ()
    jk_delta_e_size: tuple[float, ...] = ()


@dataclass(frozen=True)
class FactorialInteractionResult:
    """2x2 factorial interaction between PSF interpolation error and morphology prior."""

    delta_m_psf_base: float
    delta_m_psf_base_err: float
    delta_m_psf_dr1: float
    delta_m_psf_dr1_err: float
    delta_m_morph_exact: float
    delta_m_morph_exact_err: float
    delta_m_morph_method: float
    delta_m_morph_method_err: float
    delta_m_interaction: float
    delta_m_interaction_err: float
    z_m_interaction: float
    delta_alpha_interaction: float
    delta_alpha_interaction_err: float
    z_alpha_interaction: float
    delta_size_m_interaction: float
    delta_size_m_interaction_err: float
    z_size_m_interaction: float
    delta_size_e_interaction: float
    delta_size_e_interaction_err: float
    z_size_e_interaction: float


def moffat_fwhm_from_T(T_arcsec2: float, beta: float = 3.5) -> float:
    """Approximate Moffat FWHM [arcsec] from adaptive second moment `T = 2 sigma^2 [arcsec^2]`.

    For Moffat beta=3.5, `T_hsm / FWHM^2 ~ 0.432` (calibrated on GalSim `FindAdaptiveMom`
    at MegaCam 0.187"/px scale).
    """
    # Beta=3.5 -> 0.432; Gaussian (beta -> inf) -> 2 / (2.35482^2) = 0.3607
    ratio = 0.3607 + 0.0713 * (3.5 / max(float(beta), 2.0))
    return float(np.sqrt(max(float(T_arcsec2), 1e-4) / ratio))


def _jk_err(jk_vals: np.ndarray) -> float:
    ok = np.isfinite(jk_vals)
    n = int(np.sum(ok))
    if n < 2:
        return float("nan")
    v = jk_vals[ok]
    mean = float(np.mean(v))
    return float(np.sqrt(((n - 1) / n) * np.sum((v - mean) ** 2)))


def _pair_aggregate(
    gs_pos: dict[str, np.ndarray],
    gs_neg: dict[str, np.ndarray],
    pair_id: np.ndarray,
) -> dict[str, np.ndarray]:
    """Aggregate 90-degree pairs into pair-level numerators & denominators."""
    pid = np.asarray(pair_id, dtype=np.int64)
    uniq, inv = np.unique(pid, return_inverse=True)
    n_p = len(uniq)

    w_p = np.where((gs_pos["flags"] == 0) & np.isfinite(gs_pos["w"]) & np.isfinite(gs_pos["e1"]), gs_pos["w"], 0.0)
    w_m = np.where((gs_neg["flags"] == 0) & np.isfinite(gs_neg["w"]) & np.isfinite(gs_neg["e1"]), gs_neg["w"], 0.0)

    e1_p = np.where(w_p > 0, gs_pos["e1"], 0.0)
    e2_p = np.where(w_p > 0, gs_pos["e2"], 0.0)
    R11_p = np.where(w_p > 0, gs_pos["Rw11"], 0.0)
    R22_p = np.where(w_p > 0, gs_pos["Rw22"], 0.0)

    e1_m = np.where(w_m > 0, gs_neg["e1"], 0.0)
    e2_m = np.where(w_m > 0, gs_neg["e2"], 0.0)
    R11_m = np.where(w_m > 0, gs_neg["Rw11"], 0.0)
    R22_m = np.where(w_m > 0, gs_neg["Rw22"], 0.0)

    # Pair sums of weighted e1, e2, R11, R22, w
    we1_p = np.bincount(inv, weights=w_p * e1_p, minlength=n_p)
    we1_m = np.bincount(inv, weights=w_m * e1_m, minlength=n_p)
    we2_p = np.bincount(inv, weights=w_p * e2_p, minlength=n_p)
    we2_m = np.bincount(inv, weights=w_m * e2_m, minlength=n_p)
    r11_p = np.bincount(inv, weights=R11_p, minlength=n_p)
    r11_m = np.bincount(inv, weights=R11_m, minlength=n_p)
    r22_p = np.bincount(inv, weights=R22_p, minlength=n_p)
    r22_m = np.bincount(inv, weights=R22_m, minlength=n_p)
    ws_p = np.bincount(inv, weights=w_p, minlength=n_p)
    ws_m = np.bincount(inv, weights=w_m, minlength=n_p)

    return {
        "uniq_pid": uniq,
        "inv": inv,
        "we1_diff": 0.5 * (we1_p - we1_m),
        "we1_avg": 0.5 * (we1_p + we1_m),
        "we2_avg": 0.5 * (we2_p + we2_m),
        "r11_avg": 0.5 * (r11_p + r11_m),
        "r22_avg": 0.5 * (r22_p + r22_m),
        "w_avg": 0.5 * (ws_p + ws_m),
    }


def _regress_slope(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Weighted linear regression slope of y on x (with intercept)."""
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


def calibrate_coupled_coadd_metacal(
    gs_pos: dict[str, dict[str, np.ndarray]],
    gs_neg: dict[str, dict[str, np.ndarray]],
    pair_id: np.ndarray,
    *,
    e1_psf_true: np.ndarray,
    e2_psf_true: np.ndarray,
    de1_psf: np.ndarray,
    de2_psf: np.ndarray,
    g_true: float = 0.02,
    n_jackknife: int = 20,
) -> CoaddMetacalSummary:
    """Compute coupled Metacal `(m, c, alpha_psf, beta_dpsf, delta_m_size, delta_e_size)` with JK errors."""
    agg = {k: _pair_aggregate(gs_pos[k], gs_neg[k], pair_id) for k in ("all", "small", "large")}
    a_all = agg["all"]
    a_sm = agg["small"]
    a_lg = agg["large"]

    n_p = len(a_all["uniq_pid"])
    # Map per-galaxy PSF quantities to pair level (both 90-deg partners share the same sky PSF)
    pid = np.asarray(pair_id, dtype=np.int64)
    _, first_idx = np.unique(pid, return_index=True)
    ep1 = np.asarray(e1_psf_true, dtype=np.float64)[first_idx]
    ep2 = np.asarray(e2_psf_true, dtype=np.float64)[first_idx]
    dep1 = np.asarray(de1_psf, dtype=np.float64)[first_idx]
    dep2 = np.asarray(de2_psf, dtype=np.float64)[first_idx]

    def _eval_mask(mask: np.ndarray) -> tuple[float, float, float, float, float, float, float, float, float, float]:
        r11_all = float(np.sum(a_all["r11_avg"][mask]))
        r22_all = float(np.sum(a_all["r22_avg"][mask]))
        m_all = float(np.sum(a_all["we1_diff"][mask]) / (r11_all * g_true) - 1.0) if abs(r11_all) > 1e-12 else float("nan")
        c1_all = float(np.sum(a_all["we1_avg"][mask]) / r11_all) if abs(r11_all) > 1e-12 else float("nan")
        c2_all = float(np.sum(a_all["we2_avg"][mask]) / r22_all) if abs(r22_all) > 1e-12 else float("nan")

        r11_sm = float(np.sum(a_sm["r11_avg"][mask]))
        r11_lg = float(np.sum(a_lg["r11_avg"][mask]))
        m_sm = float(np.sum(a_sm["we1_diff"][mask]) / (r11_sm * g_true) - 1.0) if abs(r11_sm) > 1e-12 else float("nan")
        m_lg = float(np.sum(a_lg["we1_diff"][mask]) / (r11_lg * g_true) - 1.0) if abs(r11_lg) > 1e-12 else float("nan")
        dm_sz = float(m_sm - m_lg)
        e1_sm = float(np.sum(a_sm["we1_avg"][mask]) / r11_sm) if abs(r11_sm) > 1e-12 else float("nan")
        e1_lg = float(np.sum(a_lg["we1_avg"][mask]) / r11_lg) if abs(r11_lg) > 1e-12 else float("nan")
        de_sz = float(e1_sm - e1_lg)

        # Pair-level calibrated zero-shear residual g_res = we_avg / (mean_R * w_avg)
        w_m = a_all["w_avg"][mask]
        mean_r11_loc = float(r11_all / max(float(np.sum(w_m)), 1e-12))
        mean_r22_loc = float(r22_all / max(float(np.sum(w_m)), 1e-12))
        ok_w = w_m > 1e-12
        g1_res = np.where(ok_w, a_all["we1_avg"][mask] / np.where(ok_w, w_m * mean_r11_loc, 1.0), np.nan)
        g2_res = np.where(ok_w, a_all["we2_avg"][mask] / np.where(ok_w, w_m * mean_r22_loc, 1.0), np.nan)

        # Stack both components (g1 vs e1_psf, g2 vs e2_psf) for 2x tighter alpha & beta precision
        x_ep = np.concatenate([ep1[mask], ep2[mask]])
        x_dep = np.concatenate([dep1[mask], dep2[mask]])
        y_g = np.concatenate([g1_res, g2_res])
        w_g = np.concatenate([w_m, w_m])
        alpha = _regress_slope(x_ep, y_g, w_g)
        beta = _regress_slope(x_dep, y_g, w_g)
        return m_all, c1_all, c2_all, alpha, beta, m_sm, m_lg, dm_sz, de_sz, mean_r11_loc

    full_mask = np.ones(n_p, dtype=bool)
    m_all, c1_all, c2_all, alpha, beta, m_sm, m_lg, dm_sz, de_sz, mean_r11 = _eval_mask(full_mask)

    n_jk = max(2, min(int(n_jackknife), n_p))
    blocks = np.arange(n_p) % n_jk
    jk_arr = np.empty((n_jk, 9), dtype=np.float64)
    for b in range(n_jk):
        vals = _eval_mask(blocks != b)
        jk_arr[b] = vals[:9]

    n_eff = int(np.sum(a_all["w_avg"] > 0.0))
    return CoaddMetacalSummary(
        m_all=m_all,
        m_all_err=_jk_err(jk_arr[:, 0]),
        c1_all=c1_all,
        c1_all_err=_jk_err(jk_arr[:, 1]),
        c2_all=c2_all,
        c2_all_err=_jk_err(jk_arr[:, 2]),
        alpha_psf=alpha,
        alpha_psf_err=_jk_err(jk_arr[:, 3]),
        beta_dpsf=beta,
        beta_dpsf_err=_jk_err(jk_arr[:, 4]),
        m_small=m_sm,
        m_small_err=_jk_err(jk_arr[:, 5]),
        m_large=m_lg,
        m_large_err=_jk_err(jk_arr[:, 6]),
        delta_m_size=dm_sz,
        delta_m_size_err=_jk_err(jk_arr[:, 7]),
        delta_e_size=de_sz,
        delta_e_size_err=_jk_err(jk_arr[:, 8]),
        mean_R11=mean_r11,
        n_pairs_eff=n_eff,
        jk_m_all=tuple(float(v) for v in jk_arr[:, 0]),
        jk_alpha_psf=tuple(float(v) for v in jk_arr[:, 3]),
        jk_delta_m_size=tuple(float(v) for v in jk_arr[:, 7]),
        jk_delta_e_size=tuple(float(v) for v in jk_arr[:, 8]),
    )


def compute_psf_morphology_interaction(
    exact_base: CoaddMetacalSummary,
    method_base: CoaddMetacalSummary,
    exact_dr1: CoaddMetacalSummary,
    method_dr1: CoaddMetacalSummary,
) -> FactorialInteractionResult:
    """Compute exact 2x2 factorial main effects and non-linear interaction with correlated JK errors.

    Interaction definition:
      Δm_interaction = [m(method, DR1) - m(exact, DR1)] - [m(method, base) - m(exact, base)]
    Zero indicates purely linear/additive coupling between PSF error and morphology prior.
    """
    def _diff_err(a_jk: tuple[float, ...], b_jk: tuple[float, ...]) -> float:
        return _jk_err(np.asarray(a_jk, dtype=np.float64) - np.asarray(b_jk, dtype=np.float64))

    def _inter_err(
        eb: tuple[float, ...], mb: tuple[float, ...], ed: tuple[float, ...], md: tuple[float, ...]
    ) -> float:
        v = (np.asarray(md) - np.asarray(ed)) - (np.asarray(mb) - np.asarray(eb))
        return _jk_err(v)

    dm_psf_base = float(method_base.m_all - exact_base.m_all)
    dm_psf_base_err = _diff_err(method_base.jk_m_all, exact_base.jk_m_all)

    dm_psf_dr1 = float(method_dr1.m_all - exact_dr1.m_all)
    dm_psf_dr1_err = _diff_err(method_dr1.jk_m_all, exact_dr1.jk_m_all)

    dm_morph_exact = float(exact_dr1.m_all - exact_base.m_all)
    dm_morph_exact_err = _diff_err(exact_dr1.jk_m_all, exact_base.jk_m_all)

    dm_morph_method = float(method_dr1.m_all - method_base.m_all)
    dm_morph_method_err = _diff_err(method_dr1.jk_m_all, method_base.jk_m_all)

    dm_int = float(dm_psf_dr1 - dm_psf_base)
    dm_int_err = _inter_err(exact_base.jk_m_all, method_base.jk_m_all, exact_dr1.jk_m_all, method_dr1.jk_m_all)
    z_m = float(dm_int / dm_int_err) if np.isfinite(dm_int_err) and dm_int_err > 0 else float("nan")

    da_int = float((method_dr1.alpha_psf - exact_dr1.alpha_psf) - (method_base.alpha_psf - exact_base.alpha_psf))
    da_int_err = _inter_err(
        exact_base.jk_alpha_psf, method_base.jk_alpha_psf, exact_dr1.jk_alpha_psf, method_dr1.jk_alpha_psf
    )
    z_a = float(da_int / da_int_err) if np.isfinite(da_int_err) and da_int_err > 0 else float("nan")

    dsm_int = float(
        (method_dr1.delta_m_size - exact_dr1.delta_m_size) - (method_base.delta_m_size - exact_base.delta_m_size)
    )
    dsm_int_err = _inter_err(
        exact_base.jk_delta_m_size, method_base.jk_delta_m_size, exact_dr1.jk_delta_m_size, method_dr1.jk_delta_m_size
    )
    z_sm = float(dsm_int / dsm_int_err) if np.isfinite(dsm_int_err) and dsm_int_err > 0 else float("nan")

    dse_int = float(
        (method_dr1.delta_e_size - exact_dr1.delta_e_size) - (method_base.delta_e_size - exact_base.delta_e_size)
    )
    dse_int_err = _inter_err(
        exact_base.jk_delta_e_size, method_base.jk_delta_e_size, exact_dr1.jk_delta_e_size, method_dr1.jk_delta_e_size
    )
    z_se = float(dse_int / dse_int_err) if np.isfinite(dse_int_err) and dse_int_err > 0 else float("nan")

    return FactorialInteractionResult(
        delta_m_psf_base=dm_psf_base,
        delta_m_psf_base_err=dm_psf_base_err,
        delta_m_psf_dr1=dm_psf_dr1,
        delta_m_psf_dr1_err=dm_psf_dr1_err,
        delta_m_morph_exact=dm_morph_exact,
        delta_m_morph_exact_err=dm_morph_exact_err,
        delta_m_morph_method=dm_morph_method,
        delta_m_morph_method_err=dm_morph_method_err,
        delta_m_interaction=dm_int,
        delta_m_interaction_err=dm_int_err,
        z_m_interaction=z_m,
        delta_alpha_interaction=da_int,
        delta_alpha_interaction_err=da_int_err,
        z_alpha_interaction=z_a,
        delta_size_m_interaction=dsm_int,
        delta_size_m_interaction_err=dsm_int_err,
        z_size_m_interaction=z_sm,
        delta_size_e_interaction=dse_int,
        delta_size_e_interaction_err=dse_int_err,
        z_size_e_interaction=z_se,
    )
