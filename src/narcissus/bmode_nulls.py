"""Strictly blind B-mode COSEBIs, cross-shear (gamma_x), and tile-boundary null diagnostics.

HARD BLINDING WALL (by construction):
- This module NEVER returns, saves, logs, or exposes E-mode cosmic-shear statistics
  (xi_+, xi_-, E_n, Map^2, C_ell^EE) or real-lens tangential shear (gamma_t).
- All galaxy-galaxy shear auto-correlations are projected immediately inside
  `measure_blind_bmode_cosebis` onto pure B-mode COSEBIs B_n (Schneider, Eifler &
  Krause 2010) and pure B-mode aperture mass <M_x^2(theta)>, discarding xi_+/xi_-
  and Map^2 in memory before returning.
- All galaxy-lens cross-correlations in `measure_blind_cross_shear` return ONLY
  the 45-degree-rotated curl/cross-shear gamma_x = Im<gamma_t + i gamma_x>,
  discarding gamma_t immediately.
- Synthetic geometric boundaries (MegaCam coadd tile edges, tile corners, and
  survey footprint boundaries) are purely instrumental coordinates uncorrelated
  with large-scale structure, so `measure_tile_boundary_shear` measures both
  radial/tangential (gamma_t) and curl (gamma_x) shear around those synthetic
  boundaries to detect edge-masking or coadd-stitching systematics.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, getcontext
from typing import Any

import numpy as np
from scipy.special import j0, jv
from scipy.stats import chi2 as chi2_dist
from scipy.stats import norm


@dataclass(frozen=True)
class LogCosebiFilters:
    """Exact analytical log-COSEBI filter functions T_{+n}(theta), T_{-n}(theta)."""

    theta_min: float
    theta_max: float
    n_modes: int
    theta_grid: np.ndarray
    t_plus: np.ndarray  # shape (n_modes, len(theta_grid))
    t_minus: np.ndarray  # shape (n_modes, len(theta_grid))
    poly_coeffs: tuple[tuple[Decimal, ...], ...]


def _exp_poly_moments(alpha: Decimal, z_max: Decimal, max_deg: int) -> list[Decimal]:
    """Exact integrals I_k(alpha) = int_0^{z_max} exp(alpha * z) * z^k dz."""
    if alpha == 0:
        return [z_max ** (k + 1) / Decimal(k + 1) for k in range(max_deg + 1)]
    ez = (alpha * z_max).exp()
    moments: list[Decimal] = [(ez - Decimal(1)) / alpha]
    for k in range(1, max_deg + 1):
        val = ((z_max ** k) * ez - Decimal(k) * moments[-1]) / alpha
        moments.append(val)
    return moments


def _eval_t_minus_decimal(
    coeffs: list[Decimal], z_vals: list[Decimal]
) -> np.ndarray:
    """Evaluate Schneider+2010 Eq. 5/38 T_{-n}(z) in high-precision Decimal.

    T_{-n}(theta) = T_{+n}(theta)
                    + (4 / theta^2) * int_{theta_min}^{theta} d(vartheta) vartheta T_{+n}(vartheta)
                    - (12 / theta^4) * int_{theta_min}^{theta} d(vartheta) vartheta^3 T_{+n}(vartheta)

    In z = ln(theta / theta_min):
    T_{-n}(z) = T_{+n}(z)
                + 4 * exp(-2z) * int_0^z exp(2u) * T_{+n}(u) du
                - 12 * exp(-4z) * int_0^z exp(4u) * T_{+n}(u) du
    """
    deg = len(coeffs) - 1
    out = np.empty(len(z_vals), dtype=np.float64)
    two = Decimal(2)
    four = Decimal(4)
    twelve = Decimal(12)

    for idx, z in enumerate(z_vals):
        # Evaluate T_+(z)
        tp = Decimal(0)
        z_pow = Decimal(1)
        for c in coeffs:
            tp += c * z_pow
            z_pow *= z

        # Exact recurrence for J_j(alpha, z) = exp(-alpha*z) * int_0^z exp(alpha*u) * u^j du:
        # J_0(alpha, z) = (1 - exp(-alpha*z)) / alpha
        # J_j(alpha, z) = (z^j - j * J_{j-1}(alpha, z)) / alpha
        em2z = (-two * z).exp()
        j2 = (Decimal(1) - em2z) / two
        int2 = coeffs[0] * j2

        em4z = (-four * z).exp()
        j4 = (Decimal(1) - em4z) / four
        int4 = coeffs[0] * j4

        z_pow = Decimal(1)
        for j in range(1, deg + 1):
            z_pow *= z
            dj = Decimal(j)
            j2 = (z_pow - dj * j2) / two
            j4 = (z_pow - dj * j4) / four
            int2 += coeffs[j] * j2
            int4 += coeffs[j] * j4

        tm = tp + four * int2 - twelve * int4
        out[idx] = float(tm)
    return out


def compute_log_cosebi_filters(
    theta_min: float,
    theta_max: float,
    n_modes: int = 20,
    theta_grid: np.ndarray | None = None,
    prec: int = 100,
) -> LogCosebiFilters:
    """Construct exact Schneider, Eifler & Krause (2010) log-COSEBI filters.

    Uses arbitrary-precision Decimal arithmetic (`prec` digits) so modes up to
    n=20+ have zero catastrophic cancellation and exact E/B separation.

    Parameters
    ----------
    theta_min, theta_max : float
        Angular range in arcmin (must satisfy 0 < theta_min < theta_max).
    n_modes : int
        Number of COSEBI modes (n = 1 .. n_modes).
    theta_grid : np.ndarray, optional
        Angular evaluation grid in arcmin within [theta_min, theta_max].
        Defaults to 400 log-spaced centers.
    prec : int
        Decimal working precision (default 100 digits; sufficient up to n=25).
    """
    if theta_min <= 0 or theta_max <= theta_min:
        raise ValueError(f"Invalid angular range [{theta_min}, {theta_max}].")
    if n_modes < 1:
        raise ValueError("n_modes must be >= 1.")

    if theta_grid is None:
        edges = np.geomspace(theta_min, theta_max, 401)
        theta_grid = np.sqrt(edges[:-1] * edges[1:])
    else:
        theta_grid = np.asarray(theta_grid, dtype=np.float64)

    getcontext().prec = prec
    d_tmin = Decimal(str(float(theta_min)))
    d_tmax = Decimal(str(float(theta_max)))
    z_max = (d_tmax / d_tmin).ln()

    max_deg = n_modes + 1
    m0 = _exp_poly_moments(Decimal(0), z_max, 2 * max_deg)
    m2 = _exp_poly_moments(Decimal(2), z_max, max_deg)
    m4 = _exp_poly_moments(Decimal(4), z_max, max_deg)

    def inner_z(a: list[Decimal], b: list[Decimal]) -> Decimal:
        s = Decimal(0)
        for i, ca in enumerate(a):
            for j, cb in enumerate(b):
                s += ca * cb * m0[i + j]
        return s

    # Build basis of polynomials of degree k+1 (k=1..n_modes) in the 2-constraint nullspace:
    #   int_0^{z_max} e^{2z} p(z) dz = 0  and  int_0^{z_max} e^{4z} p(z) dz = 0
    # For each k >= 1, choose p_k(z) = a0 + a1*z + z^{k+1} satisfying both constraints.
    det = m2[0] * m4[1] - m2[1] * m4[0]
    raw_basis: list[list[Decimal]] = []
    for k in range(1, n_modes + 1):
        deg = k + 1
        rhs2 = -m2[deg]
        rhs4 = -m4[deg]
        a0 = (rhs2 * m4[1] - m2[1] * rhs4) / det
        a1 = (m2[0] * rhs4 - rhs2 * m4[0]) / det
        poly = [Decimal(0)] * (deg + 1)
        poly[0] = a0
        poly[1] = a1
        poly[deg] = Decimal(1)
        raw_basis.append(poly)

    # Modified Gram-Schmidt orthogonalization in L2([0, z_max], dz)
    ortho: list[list[Decimal]] = []
    for p in raw_basis:
        v = list(p)
        for q in ortho:
            proj = inner_z(v, q)
            for j in range(len(q)):
                v[j] -= proj * q[j]
        # Re-orthogonalize once for full precision stability
        for q in ortho:
            proj = inner_z(v, q)
            for j in range(len(q)):
                v[j] -= proj * q[j]
        norm_sq = inner_z(v, v)
        inv_norm = Decimal(1) / norm_sq.sqrt()
        # Standard sign convention: T_{+n}(0) > 0
        if v[0] < 0:
            inv_norm = -inv_norm
        v = [c * inv_norm for c in v]
        ortho.append(v)

    z_vals = [(Decimal(str(float(th))) / d_tmin).ln() for th in theta_grid]
    t_plus = np.empty((n_modes, len(theta_grid)), dtype=np.float64)
    t_minus = np.empty((n_modes, len(theta_grid)), dtype=np.float64)

    for n_idx, coeffs in enumerate(ortho):
        # Evaluate T_{+n}(z) in Decimal
        for g_idx, z in enumerate(z_vals):
            val = Decimal(0)
            zp = Decimal(1)
            for c in coeffs:
                val += c * zp
                zp *= z
            t_plus[n_idx, g_idx] = float(val)
        t_minus[n_idx] = _eval_t_minus_decimal(coeffs, z_vals)

    return LogCosebiFilters(
        theta_min=float(theta_min),
        theta_max=float(theta_max),
        n_modes=int(n_modes),
        theta_grid=theta_grid,
        t_plus=t_plus,
        t_minus=t_minus,
        poly_coeffs=tuple(tuple(c) for c in ortho),
    )


def cosebi_eb_leakage_check(
    filters: LogCosebiFilters,
    ell_grid: np.ndarray | None = None,
) -> dict[str, Any]:
    """Verify exact E/B separation: int dtheta theta [T_+ J_0(l*th) - T_- J_4(l*th)] == 0.

    Returns max relative E->B leakage across all modes and multipoles.
    """
    if ell_grid is None:
        ell_grid = np.geomspace(10.0, 20000.0, 80)
    else:
        ell_grid = np.asarray(ell_grid, dtype=np.float64)

    th_rad = np.deg2rad(filters.theta_grid / 60.0)
    # Exact log-midpoint quadrature weight dtheta * theta = theta^2 * d(ln theta)
    dln = float(np.log(filters.theta_max / filters.theta_min) / len(filters.theta_grid))
    w_quad = (th_rad ** 2) * dln

    x = np.outer(ell_grid, th_rad)  # (n_ell, n_theta)
    J0 = j0(x)
    J4 = jv(4, x)

    # W_{+n}(ell) = int dtheta theta T_{+n}(theta) J_0(ell*theta)
    # W_{-n}(ell) = int dtheta theta T_{-n}(theta) J_4(ell*theta)
    w_plus = (filters.t_plus * w_quad[None, :]) @ J0.T  # (n_modes, n_ell)
    w_minus = (filters.t_minus * w_quad[None, :]) @ J4.T
    denom = np.max(np.abs(w_plus), axis=1, keepdims=True)
    rel_leak = np.max(np.abs(w_plus - w_minus) / np.maximum(denom, 1e-30), axis=1)

    return {
        "max_rel_leakage_per_mode": rel_leak,
        "max_rel_leakage": float(np.max(rel_leak)),
        "ell_grid": ell_grid,
    }


def chi2_pte(vec: np.ndarray, cov: np.ndarray, ridge: float = 0.0) -> dict[str, float]:
    """Compute chi2, dof, PTE, and two-sided Gaussian significance sigma."""
    v = np.asarray(vec, dtype=np.float64)
    c = np.asarray(cov, dtype=np.float64).copy()
    dof = int(len(v))
    if dof == 0:
        return {"chi2": 0.0, "dof": 0, "chi2_red": 0.0, "pte": 1.0, "sigma": 0.0}
    if ridge > 0.0:
        c[np.diag_indices_from(c)] += ridge
    try:
        sol = np.linalg.solve(c, v)
    except np.linalg.LinAlgError:
        sol = np.linalg.lstsq(c, v, rcond=None)[0]
    chi2_val = float(max(v @ sol, 0.0))
    pte_val = float(chi2_dist.sf(chi2_val, dof))
    # One-sided equivalent Gaussian significance corresponding to PTE
    sigma_val = float(norm.isf(max(pte_val, 1e-300))) if pte_val < 0.5 else 0.0
    return {
        "chi2": chi2_val,
        "dof": dof,
        "chi2_red": chi2_val / dof,
        "pte": pte_val,
        "sigma": sigma_val,
    }


def bmode_cosebis_from_corr(
    theta_arcmin: np.ndarray,
    xip: np.ndarray,
    xim: np.ndarray,
    varxip: np.ndarray,
    varxim: np.ndarray,
    filters: LogCosebiFilters,
    dln_theta: float | np.ndarray | None = None,
) -> dict[str, Any]:
    """Project fine-binned correlation arrays onto pure B-mode COSEBIs B_n ONLY.

    BLINDING INVARIANT: Never computes or returns E_n, xi_+, or xi_-.

    Integration measure:
      B_n = 0.5 * int_{theta_min}^{theta_max} dtheta * theta * [T_+ * xi_+ - T_- * xi_-]
    where theta is in radians (standard COSEBIs convention, giving dimensionless B_n).
    """
    th_arcmin = np.asarray(theta_arcmin, dtype=np.float64)
    th_rad = np.deg2rad(th_arcmin / 60.0)
    if dln_theta is None:
        dln = np.gradient(np.log(th_rad))
    else:
        dln = np.asarray(dln_theta, dtype=np.float64)
    # Weight w_k = 0.5 * dtheta_k * theta_k = 0.5 * theta_k^2 * d(ln theta_k)
    w_int = 0.5 * (th_rad ** 2) * dln

    # Interpolate filters onto actual meanr if needed
    if len(th_arcmin) == len(filters.theta_grid) and np.allclose(
        th_arcmin, filters.theta_grid, rtol=1e-3, atol=1e-6
    ):
        tp = filters.t_plus
        tm = filters.t_minus
    else:
        tp = np.array(
            [np.interp(th_arcmin, filters.theta_grid, filters.t_plus[i]) for i in range(filters.n_modes)]
        )
        tm = np.array(
            [np.interp(th_arcmin, filters.theta_grid, filters.t_minus[i]) for i in range(filters.n_modes)]
        )

    # Pure B-mode projection ONLY (never compute E_n!)
    b_n = (tp * w_int[None, :]) @ xip - (tm * w_int[None, :]) @ xim

    # Exact shape-noise covariance Cov_SN(B_m, B_n):
    # Cov_SN(xi_+, xi_-) = 0 for uncorrelated shape noise.
    w_tp = tp * w_int[None, :]
    w_tm = tm * w_int[None, :]
    cov_b = (w_tp * varxip[None, :]) @ w_tp.T + (w_tm * varxim[None, :]) @ w_tm.T

    n6 = min(6, filters.n_modes)
    st6 = chi2_pte(b_n[:n6], cov_b[:n6, :n6])
    st_all = chi2_pte(b_n, cov_b)

    return {
        "B_n": b_n,
        "cov_B_sn": cov_b,
        "B_n_err_sn": np.sqrt(np.maximum(np.diag(cov_b), 0.0)),
        "stats_n6": st6,
        "stats_all": st_all,
        "theta_min": filters.theta_min,
        "theta_max": filters.theta_max,
        "n_modes": filters.n_modes,
    }


def measure_blind_bmode_cosebis(
    cat1: Any,
    cat2: Any | None = None,
    *,
    theta_min: float = 0.5,
    theta_max: float = 250.0,
    n_modes: int = 20,
    nbins: int = 400,
    bin_slop: float = 0.05,
    num_threads: int = 1,
    filters: LogCosebiFilters | None = None,
    compute_mx2: bool = True,
    mx2_nbins: int = 15,
) -> dict[str, Any]:
    """Strictly blind TreeCorr B-mode COSEBIs B_n and aperture-mass <M_x^2> estimator.

    HARD BLINDING WALL:
    - Discards gg.xip, gg.xim, and Mapsq immediately in memory.
    - NEVER returns, logs, or saves E-mode xi_+, xi_-, E_n, or Map^2.
    """
    import treecorr

    gg = treecorr.GGCorrelation(
        min_sep=theta_min,
        max_sep=theta_max,
        nbins=nbins,
        sep_units="arcmin",
        bin_slop=bin_slop,
        num_threads=num_threads,
    )
    if cat2 is None:
        gg.process(cat1)
    else:
        gg.process(cat1, cat2)

    r_nom = np.asarray(gg.rnom, dtype=np.float64)
    meanr = np.asarray(gg.meanr, dtype=np.float64)
    use_r = np.where(meanr > 0, meanr, r_nom)
    dln_theta = float(np.log(theta_max / theta_min) / nbins)

    if filters is None:
        filters = compute_log_cosebi_filters(
            theta_min=theta_min,
            theta_max=theta_max,
            n_modes=n_modes,
            theta_grid=r_nom,
        )

    # Extract pure B-mode COSEBIs ONLY
    res = bmode_cosebis_from_corr(
        theta_arcmin=use_r,
        xip=np.asarray(gg.xip, dtype=np.float64),
        xim=np.asarray(gg.xim, dtype=np.float64),
        varxip=np.asarray(gg.varxip, dtype=np.float64),
        varxim=np.asarray(gg.varxim, dtype=np.float64),
        filters=filters,
        dln_theta=dln_theta,
    )

    if compute_mx2:
        # Pure B-mode aperture mass <M_x^2(R)> (discard Mapsq immediately!)
        r_ap = np.geomspace(max(theta_min * 4.0, 2.0), theta_max / 2.5, mx2_nbins)
        _mapsq, _mapsq_im, mxsq, _mxsq_im, varmapsq = gg.calculateMapSq(R=r_ap)
        del _mapsq, _mapsq_im, _mxsq_im
        mxsq = np.asarray(mxsq, dtype=np.float64)
        mxsq_err = np.sqrt(np.maximum(np.asarray(varmapsq, dtype=np.float64), 0.0))
        res["mx2_theta_arcmin"] = r_ap
        res["mx2"] = mxsq
        res["mx2_err"] = mxsq_err

    # Explicitly destroy TreeCorr object containing raw xip/xim before returning
    del gg
    return res


def bmode_bandpowers_from_corr(
    theta_arcmin: np.ndarray,
    xip: np.ndarray,
    xim: np.ndarray,
    varxip: np.ndarray,
    varxim: np.ndarray,
    ell_edges: np.ndarray,
    *,
    dln_theta: float | np.ndarray | None = None,
    apod_width_log: float = 0.25,
) -> dict[str, Any]:
    """Compute strictly blind pure B-mode bandpowers C_ell^BB from fine-binned xi_+/xi_-.

    BLINDING INVARIANT: Never computes or returns C_ell^EE, xi_+, or xi_-.

    Uses a Hann-apodized Hankel transform on [theta_min, theta_max]:
      C_B(ell) = pi * int dtheta * theta * A(theta) * [J_0(ell*theta)*xi_+ - J_4(ell*theta)*xi_-]
    averaged over each log-spaced multipole band [ell_lo, ell_hi].
    """
    th_arcmin = np.asarray(theta_arcmin, dtype=np.float64)
    th_rad = np.deg2rad(th_arcmin / 60.0)
    if dln_theta is None:
        dln = np.gradient(np.log(th_rad))
    else:
        dln = np.asarray(dln_theta, dtype=np.float64)

    # Smooth cosine-taper (Hann) apodization at both ends in ln(theta) to suppress ringing
    ln_th = np.log(th_arcmin)
    ln_min, ln_max = float(ln_th[0]), float(ln_th[-1])
    apod = np.ones_like(th_rad)
    if apod_width_log > 0.0 and (ln_max - ln_min) > 2.0 * apod_width_log:
        lo_mask = ln_th < (ln_min + apod_width_log)
        hi_mask = ln_th > (ln_max - apod_width_log)
        apod[lo_mask] = 0.5 * (1.0 - np.cos(np.pi * (ln_th[lo_mask] - ln_min) / apod_width_log))
        apod[hi_mask] = 0.5 * (1.0 - np.cos(np.pi * (ln_max - ln_th[hi_mask]) / apod_width_log))

    ell_edges = np.asarray(ell_edges, dtype=np.float64)
    n_bands = len(ell_edges) - 1
    ell_eff = np.sqrt(ell_edges[:-1] * ell_edges[1:])

    # Evaluate band-averaged kernels W_+b(theta), W_-b(theta) using 8-point Gauss/log sub-grid per band
    w_plus = np.empty((n_bands, len(th_rad)), dtype=np.float64)
    w_minus = np.empty((n_bands, len(th_rad)), dtype=np.float64)
    w_base = np.pi * (th_rad ** 2) * dln * apod

    for b in range(n_bands):
        sub_ell = np.geomspace(ell_edges[b], ell_edges[b + 1], 9)
        sub_ell = np.sqrt(sub_ell[:-1] * sub_ell[1:])  # 8 geometric midpoints
        # Weight by ell^2 d(ln ell) inside band (standard bandpower average)
        sub_w = (sub_ell ** 2) / np.sum(sub_ell ** 2)
        x = np.outer(sub_ell, th_rad)
        j0_avg = sub_w @ j0(x)
        j4_avg = sub_w @ jv(4, x)
        # Nyquist-safe smooth upper taper so ell * dtheta <= 0.7 (prevents high-ell Bessel aliasing)
        dln_max = float(np.max(dln))
        x_nyq = 0.7 / max(dln_max, 1e-6)
        x_eff = ell_eff[b] * th_rad
        x_start = 0.65 * x_nyq
        taper_hi = np.ones_like(th_rad)
        in_taper = (x_eff > x_start) & (x_eff < x_nyq)
        taper_hi[in_taper] = 0.5 * (1.0 + np.cos(np.pi * (x_eff[in_taper] - x_start) / (x_nyq - x_start)))
        taper_hi[x_eff >= x_nyq] = 0.0
        w_plus[b] = w_base * taper_hi * j0_avg
        w_minus[b] = w_base * taper_hi * j4_avg

    # Pure B-mode ONLY (never compute C_ell^EE!)
    c_bb = w_plus @ xip - w_minus @ xim
    cov_bb = (w_plus * varxip[None, :]) @ w_plus.T + (w_minus * varxim[None, :]) @ w_minus.T
    err_bb = np.sqrt(np.maximum(np.diag(cov_bb), 0.0))

    return {
        "ell_edges": ell_edges,
        "ell_eff": ell_eff,
        "C_BB": c_bb,
        "C_BB_err_sn": err_bb,
        "cov_C_BB_sn": cov_bb,
        "stats_all": chi2_pte(c_bb, cov_bb),
    }


def measure_blind_bmode_multiscale(
    cat1: Any,
    cat2: Any | None = None,
    *,
    theta_min_corr: float = 0.1,
    theta_max_corr: float = 250.0,
    nbins: int = 600,
    bin_slop: float = 4.0,
    num_threads: int = 1,
    cosebi_windows: dict[str, LogCosebiFilters] | None = None,
    mx2_radii_arcmin: np.ndarray | None = None,
    bandpower_ell_edges: np.ndarray | None = None,
) -> dict[str, Any]:
    """Single-pass strictly blind multi-scale B-mode forensic extractor.

    Runs ONE TreeCorr GGCorrelation on [theta_min_corr, theta_max_corr] and immediately
    projects onto pure B-mode COSEBIs across multiple (theta_min, theta_max) windows,
    fine-scale <M_x^2(R)>, and high-ell C_ell^BB bandpowers, then destroys `gg` in memory.

    HARD BLINDING WALL:
    - NEVER returns, saves, logs, or exposes xi_+, xi_-, E_n, Map^2, or C_ell^EE.
    """
    import treecorr

    gg = treecorr.GGCorrelation(
        min_sep=theta_min_corr,
        max_sep=theta_max_corr,
        nbins=nbins,
        sep_units="arcmin",
        bin_slop=bin_slop,
        num_threads=num_threads,
    )
    if cat2 is None:
        gg.process(cat1)
    else:
        gg.process(cat1, cat2)

    r_nom = np.asarray(gg.rnom, dtype=np.float64)
    meanr = np.asarray(gg.meanr, dtype=np.float64)
    use_r = np.where(meanr > 0, meanr, r_nom)
    dln_theta = float(np.log(theta_max_corr / theta_min_corr) / nbins)
    xip = np.asarray(gg.xip, dtype=np.float64)
    xim = np.asarray(gg.xim, dtype=np.float64)
    varxip = np.asarray(gg.varxip, dtype=np.float64)
    varxim = np.asarray(gg.varxim, dtype=np.float64)

    out: dict[str, Any] = {
        "theta_min_corr": float(theta_min_corr),
        "theta_max_corr": float(theta_max_corr),
        "cosebis": {},
    }

    if cosebi_windows is not None:
        for wname, flt in cosebi_windows.items():
            sel = (use_r >= flt.theta_min) & (use_r <= flt.theta_max)
            out["cosebis"][wname] = bmode_cosebis_from_corr(
                theta_arcmin=use_r[sel],
                xip=xip[sel],
                xim=xim[sel],
                varxip=varxip[sel],
                varxim=varxim[sel],
                filters=flt,
                dln_theta=dln_theta,
            )

    if mx2_radii_arcmin is not None:
        r_ap = np.asarray(mx2_radii_arcmin, dtype=np.float64)
        _mapsq, _mapsq_im, mxsq, _mxsq_im, varmapsq = gg.calculateMapSq(R=r_ap)
        del _mapsq, _mapsq_im, _mxsq_im
        mxsq = np.asarray(mxsq, dtype=np.float64)
        mxsq_err = np.sqrt(np.maximum(np.asarray(varmapsq, dtype=np.float64), 0.0))
        out["mx2_theta_arcmin"] = r_ap
        out["mx2"] = mxsq
        out["mx2_err"] = mxsq_err

    if bandpower_ell_edges is not None:
        out["bandpowers"] = bmode_bandpowers_from_corr(
            theta_arcmin=use_r,
            xip=xip,
            xim=xim,
            varxip=varxip,
            varxim=varxim,
            ell_edges=bandpower_ell_edges,
            dln_theta=dln_theta,
        )

    # Explicitly destroy all raw E+B arrays before returning
    del gg, xip, xim, varxip, varxim
    return out


def compute_nearest_neighbor_arcsec(
    ra: np.ndarray,
    dec: np.ndarray,
    *,
    workers: int = 1,
    leafsize: int = 32,
) -> np.ndarray:
    """Compute exact 3D unit-sphere nearest-neighbor angular separation in arcsec.

    Uses a 3D Euclidean cKDTree on the unit sphere so RA=0/360 wrapping and high-Dec
    projection are exact with zero tile-boundary edge artefacts.
    """
    from scipy.spatial import cKDTree

    ra_rad = np.deg2rad(np.asarray(ra, dtype=np.float64))
    dec_rad = np.deg2rad(np.asarray(dec, dtype=np.float64))
    cos_d = np.cos(dec_rad)
    xyz = np.empty((len(ra_rad), 3), dtype=np.float32)
    xyz[:, 0] = (cos_d * np.cos(ra_rad)).astype(np.float32)
    xyz[:, 1] = (cos_d * np.sin(ra_rad)).astype(np.float32)
    xyz[:, 2] = np.sin(dec_rad).astype(np.float32)
    del ra_rad, dec_rad, cos_d

    tree = cKDTree(xyz, leafsize=leafsize, compact_nodes=False, balanced_tree=False)
    dists, _ = tree.query(xyz, k=2, workers=workers)
    chord = np.clip(dists[:, 1].astype(np.float64), 0.0, 2.0)
    ang_rad = 2.0 * np.arcsin(0.5 * chord)
    return (np.rad2deg(ang_rad) * 3600.0).astype(np.float32)


def stack_bmode_vectors(
    b_vecs: list[np.ndarray],
    covs: list[np.ndarray],
    *,
    n_modes_chi2: int = 6,
) -> dict[str, Any]:
    """Inverse-variance stack independent B-mode vectors (e.g., auto-bins vs cross-bins)."""
    if len(b_vecs) != len(covs) or len(b_vecs) == 0:
        raise ValueError("b_vecs and covs must be non-empty lists of matching length.")
    prec_sum = np.zeros_like(covs[0], dtype=np.float64)
    rhs = np.zeros_like(b_vecs[0], dtype=np.float64)
    for b, c in zip(b_vecs, covs):
        c64 = np.asarray(c, dtype=np.float64)
        b64 = np.asarray(b, dtype=np.float64)
        inv_c = np.linalg.inv(c64)
        prec_sum += inv_c
        rhs += inv_c @ b64
    cov_stack = np.linalg.inv(prec_sum)
    b_stack = cov_stack @ rhs
    n6 = min(n_modes_chi2, len(b_stack))
    return {
        "B_n": b_stack,
        "cov_B_sn": cov_stack,
        "B_n_err_sn": np.sqrt(np.maximum(np.diag(cov_stack), 0.0)),
        "stats_n6": chi2_pte(b_stack[:n6], cov_stack[:n6, :n6]),
        "stats_all": chi2_pte(b_stack, cov_stack),
    }


def random_rotate_shear(
    g1: np.ndarray, g2: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate spin-2 shear (g1, g2) by independent uniform random angles in [0, pi)."""
    two_phi = rng.uniform(0.0, 2.0 * np.pi, size=len(g1))
    c = np.cos(two_phi)
    s = np.sin(two_phi)
    g1_rot = g1 * c - g2 * s
    g2_rot = g1 * s + g2 * c
    return g1_rot, g2_rot


def measure_blind_cross_shear(
    lens_cat: Any,
    source_cat: Any,
    rand_cat: Any | None = None,
    *,
    min_sep: float = 1.0,
    max_sep: float = 250.0,
    nbins: int = 20,
    bin_slop: float = 0.1,
    num_threads: int = 1,
    var_method: str = "jackknife",
    large_scale_cut: float = 100.0,
) -> dict[str, Any]:
    """Strictly blind 45-degree cross-shear gamma_x(theta) around lenses (and randoms).

    HARD BLINDING WALL:
    - Discards ng.xi (tangential shear gamma_t) immediately in memory.
    - Returns ONLY gamma_x = ng.xi_im (pure curl / parity-odd null).
    """
    import treecorr

    ng = treecorr.NGCorrelation(
        min_sep=min_sep,
        max_sep=max_sep,
        nbins=nbins,
        sep_units="arcmin",
        bin_slop=bin_slop,
        num_threads=num_threads,
        var_method=var_method,
    )
    ng.process(lens_cat, source_cat)
    theta = np.asarray(ng.meanr, dtype=np.float64)
    gx_raw = np.asarray(ng.xi_im, dtype=np.float64)
    var_gx = np.asarray(ng.varxi, dtype=np.float64)

    gx_rand = np.zeros_like(gx_raw)
    if rand_cat is not None:
        rg = treecorr.NGCorrelation(
            min_sep=min_sep,
            max_sep=max_sep,
            nbins=nbins,
            sep_units="arcmin",
            bin_slop=bin_slop,
            num_threads=num_threads,
            var_method=var_method,
        )
        rg.process(rand_cat, source_cat)
        gx_rand = np.asarray(rg.xi_im, dtype=np.float64)
        gx_sub = gx_raw - gx_rand
        # Covariance via jackknife if patches are available, else analytic diagonal
        if getattr(lens_cat, "npatch", 1) > 1 and getattr(rand_cat, "npatch", 1) > 1:
            cov_full = treecorr.estimate_multi_cov(
                [ng, rg], var_method, func=lambda corrs: corrs[0].xi_im - corrs[1].xi_im
            )
        else:
            cov_full = np.diag(var_gx + np.asarray(rg.varxi, dtype=np.float64))
        del rg
    else:
        gx_sub = gx_raw
        if getattr(lens_cat, "npatch", 1) > 1:
            cov_full = treecorr.estimate_multi_cov([ng], var_method, func=lambda corrs: corrs[0].xi_im)
        else:
            cov_full = np.diag(var_gx)

    del ng

    st_all = chi2_pte(gx_sub, cov_full)
    hi = theta > large_scale_cut
    st_hi = chi2_pte(gx_sub[hi], cov_full[np.ix_(hi, hi)]) if np.any(hi) else chi2_pte(np.array([]), np.zeros((0, 0)))

    return {
        "theta_arcmin": theta,
        "gamma_x": gx_sub,
        "gamma_x_raw": gx_raw,
        "gamma_x_rand": gx_rand,
        "gamma_x_err": np.sqrt(np.maximum(np.diag(cov_full), 0.0)),
        "cov_gamma_x": cov_full,
        "stats_all": st_all,
        "stats_gt_100": st_hi,
    }


def extract_tile_geometry(
    ra: np.ndarray,
    dec: np.ndarray,
    tile_ids: np.ndarray,
    *,
    min_gal_per_tile: int = 50,
    edge_samples_per_side: int = 3,
) -> dict[str, Any]:
    """Compute per-tile bounding boxes, synthetic edge/corner points, and per-galaxy edge distances.

    Operates purely on sky coordinates and tile IDs (no cosmological shear needed).
    Handles RA wrap-around around 0/360 cleanly per tile.
    """
    ra = np.asarray(ra, dtype=np.float64)
    dec = np.asarray(dec, dtype=np.float64)
    tile_ids = np.asarray(tile_ids)

    uniq_tiles, inv = np.unique(tile_ids, return_inverse=True)
    counts = np.bincount(inv)

    # Sort once by tile index for O(N) per-tile min/max
    order = np.argsort(inv, kind="mergesort")
    splits = np.cumsum(counts)[:-1]
    ra_sorted = ra[order]
    dec_sorted = dec[order]

    ra_groups = np.split(ra_sorted, splits)
    dec_groups = np.split(dec_sorted, splits)

    edge_ra_list: list[np.ndarray] = []
    edge_dec_list: list[np.ndarray] = []
    corner_ra_list: list[np.ndarray] = []
    corner_dec_list: list[np.ndarray] = []

    dist_ra_arcmin = np.full(len(ra), np.nan, dtype=np.float32)
    dist_dec_arcmin = np.full(len(ra), np.nan, dtype=np.float32)
    dist_min_arcmin = np.full(len(ra), np.nan, dtype=np.float32)
    # Signed relative offset from tile center normalized to [-1, 1]
    rel_x = np.full(len(ra), np.nan, dtype=np.float32)
    rel_y = np.full(len(ra), np.nan, dtype=np.float32)

    fracs = np.linspace(0.15, 0.85, edge_samples_per_side)
    n_valid_tiles = 0
    idx_start = 0

    for t_idx, (r_g, d_g) in enumerate(zip(ra_groups, dec_groups)):
        cnt = len(r_g)
        idx_end = idx_start + cnt
        if cnt >= min_gal_per_tile:
            # Handle 0/360 RA wrap if tile straddles RA=0
            r_span = float(r_g.max() - r_g.min())
            if r_span > 180.0:
                r_work = np.where(r_g > 180.0, r_g - 360.0, r_g)
            else:
                r_work = r_g

            rmin, rmax = float(r_work.min()), float(r_work.max())
            dmin, dmax = float(d_g.min()), float(d_g.max())
            rmid = 0.5 * (rmin + rmax)
            dmid = 0.5 * (dmin + dmax)
            cosd = max(float(np.cos(np.deg2rad(dmid))), 1e-3)

            # Per-galaxy distance to nearest E/W and N/S tile edge (arcmin)
            d_ra = np.minimum(r_work - rmin, rmax - r_work) * cosd * 60.0
            d_dec = np.minimum(d_g - dmin, dmax - d_g) * 60.0
            d_min = np.minimum(d_ra, d_dec)

            orig_idx = order[idx_start:idx_end]
            dist_ra_arcmin[orig_idx] = d_ra.astype(np.float32)
            dist_dec_arcmin[orig_idx] = d_dec.astype(np.float32)
            dist_min_arcmin[orig_idx] = d_min.astype(np.float32)
            half_w = max(0.5 * (rmax - rmin), 1e-6)
            half_h = max(0.5 * (dmax - dmin), 1e-6)
            rel_x[orig_idx] = ((r_work - rmid) / half_w).astype(np.float32)
            rel_y[orig_idx] = ((d_g - dmid) / half_h).astype(np.float32)

            # Synthetic corner points (4 corners)
            c_ra = np.mod(np.array([rmin, rmin, rmax, rmax]), 360.0)
            c_dec = np.array([dmin, dmax, dmin, dmax])
            corner_ra_list.append(c_ra)
            corner_dec_list.append(c_dec)

            # Synthetic edge points (4 sides x edge_samples_per_side)
            r_pts = rmin + fracs * (rmax - rmin)
            d_pts = dmin + fracs * (dmax - dmin)
            e_ra = np.mod(
                np.concatenate([r_pts, r_pts, np.full_like(d_pts, rmin), np.full_like(d_pts, rmax)]),
                360.0,
            )
            e_dec = np.concatenate([np.full_like(r_pts, dmin), np.full_like(r_pts, dmax), d_pts, d_pts])
            edge_ra_list.append(e_ra)
            edge_dec_list.append(e_dec)
            n_valid_tiles += 1

        idx_start = idx_end

    return {
        "n_tiles_total": int(len(uniq_tiles)),
        "n_tiles_valid": int(n_valid_tiles),
        "edge_ra": np.concatenate(edge_ra_list) if edge_ra_list else np.array([], dtype=np.float64),
        "edge_dec": np.concatenate(edge_dec_list) if edge_dec_list else np.array([], dtype=np.float64),
        "corner_ra": np.concatenate(corner_ra_list) if corner_ra_list else np.array([], dtype=np.float64),
        "corner_dec": np.concatenate(corner_dec_list) if corner_dec_list else np.array([], dtype=np.float64),
        "dist_ra_arcmin": dist_ra_arcmin,
        "dist_dec_arcmin": dist_dec_arcmin,
        "dist_min_arcmin": dist_min_arcmin,
        "rel_x": rel_x,
        "rel_y": rel_y,
    }


def measure_tile_boundary_shear(
    boundary_cat: Any,
    source_cat: Any,
    *,
    min_sep: float = 0.5,
    max_sep: float = 60.0,
    nbins: int = 16,
    bin_slop: float = 0.1,
    num_threads: int = 1,
    var_method: str = "jackknife",
) -> dict[str, Any]:
    """Measure both gamma_t and gamma_x around purely geometric tile/footprint boundaries.

    Boundary positions are synthetic instrumental coordinates (MegaCam coadd tile edges,
    corners, or survey footprint edges), so both gamma_t and gamma_x are strictly blind
    null tests for edge-masking or coadd-stitching shear systematics.
    """
    import treecorr

    ng = treecorr.NGCorrelation(
        min_sep=min_sep,
        max_sep=max_sep,
        nbins=nbins,
        sep_units="arcmin",
        bin_slop=bin_slop,
        num_threads=num_threads,
        var_method=var_method,
    )
    ng.process(boundary_cat, source_cat)
    theta = np.asarray(ng.meanr, dtype=np.float64)
    gt = np.asarray(ng.xi, dtype=np.float64)
    gx = np.asarray(ng.xi_im, dtype=np.float64)
    var_diag = np.asarray(ng.varxi, dtype=np.float64)

    if getattr(boundary_cat, "npatch", 1) > 1:
        cov_gt = treecorr.estimate_multi_cov([ng], var_method, func=lambda corrs: corrs[0].xi)
        cov_gx = treecorr.estimate_multi_cov([ng], var_method, func=lambda corrs: corrs[0].xi_im)
    else:
        cov_gt = np.diag(var_diag)
        cov_gx = np.diag(var_diag)

    del ng

    return {
        "theta_arcmin": theta,
        "gamma_t": gt,
        "gamma_x": gx,
        "gamma_t_err": np.sqrt(np.maximum(np.diag(cov_gt), 0.0)),
        "gamma_x_err": np.sqrt(np.maximum(np.diag(cov_gx), 0.0)),
        "cov_gamma_t": cov_gt,
        "cov_gamma_x": cov_gx,
        "stats_gt": chi2_pte(gt, cov_gt),
        "stats_gx": chi2_pte(gx, cov_gx),
    }


__all__ = [
    "LogCosebiFilters",
    "bmode_bandpowers_from_corr",
    "bmode_cosebis_from_corr",
    "chi2_pte",
    "compute_log_cosebi_filters",
    "compute_nearest_neighbor_arcsec",
    "cosebi_eb_leakage_check",
    "extract_tile_geometry",
    "measure_blind_bmode_cosebis",
    "measure_blind_bmode_multiscale",
    "measure_blind_cross_shear",
    "measure_tile_boundary_shear",
    "random_rotate_shear",
    "stack_bmode_vectors",
]
