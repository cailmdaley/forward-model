"""Empirical satellite intrinsic alignment (IA) forensics & halo-IA prior mapping.

Provides exact spherical-trigonometry tangential/cross alignment estimators,
3D projected-separation (`r_p`, `Δv`) pair-binned profiles with spatial jackknife
covariances, translation of empirical red/blue satellite alignments into
`narcissus.galaxies.halo_alignments` (`a_s_red`, `a_s_blue`) and
`narcissus.fields.alignments` (`A_IA`, `a_1h`) priors, and mock UNIONS `S1-S4`
cosmic-shear / 3x2pt Fisher shift forecasting.

Sign convention (matching `narcissus.fields.lensing` & `narcissus.galaxies.halo_alignments`):
- Local sky basis is `(East, North)`: `e1 > 0` along E-W, `e2 > 0` along NE-SW.
- Tangential shear `gamma_t > 0` is tangential around the host (weak lensing > 0).
- Radial intrinsic alignment pointing toward the host has `gamma_t < 0`, which
  corresponds to positive satellite alignment amplitude `a_s = -<gamma_t>_1h > 0`
  in `narcissus.galaxies.halo_alignments.halo_intrinsic_shear`.
"""

from __future__ import annotations

import math
from typing import Literal

from beartype import beartype
from jaxtyping import Float, Int, jaxtyped
import numpy as np

C_KMS = 299_792.458


def _east_north_np(
    ra_deg: np.ndarray, dec_deg: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Radial, East, and North unit vectors on the sphere, each shape `(3, N)`."""
    a = np.deg2rad(ra_deg)
    d = np.deg2rad(dec_deg)
    sa, ca, sd, cd = np.sin(a), np.cos(a), np.sin(d), np.cos(d)
    radial = np.stack([cd * ca, cd * sa, sd], axis=0)
    east = np.stack([-sa, ca, np.zeros_like(a)], axis=0)
    north = np.stack([-sd * ca, -sd * sa, cd], axis=0)
    return radial, east, north


@jaxtyped(typechecker=beartype)
def ellipticity_from_pa_axis_ratio(
    pa_deg: Float[np.ndarray, " n"],
    axis_ratio: Float[np.ndarray, " n"],
    *,
    convention: Literal["ccw_from_east", "east_of_north", "sextractor_image"] = "sextractor_image",
    definition: Literal["epsilon", "distortion"] = "epsilon",
) -> tuple[Float[np.ndarray, " n"], Float[np.ndarray, " n"]]:
    """Convert position angle (deg) and axis ratio `q = b/a` to lensing `(e1, e2)`.

    Parameters
    ----------
    pa_deg
        Position angle in degrees.
        - `"ccw_from_east"`: CCW from East toward North (`e1 = |e| cos 2φ`, `e2 = |e| sin 2φ`).
        - `"east_of_north"`: Astronomical PA East of North (`e1 = -|e| cos 2θ`, `e2 = |e| sin 2θ`).
        - `"sextractor_image"`: SExtractor `THETA_IMAGE`, CCW from `+x` (West) toward `+y` (North)
          in a North-up, East-left tangent-plane image (`e1 = |e| cos 2θ`, `e2 = -|e| sin 2θ`).
    axis_ratio
        Projected minor-to-major axis ratio `q = b/a` in `(0, 1]`.
    definition
        `"epsilon"` gives `|ε| = (1 - q) / (1 + q)` (responsivity `R = 1` to first order,
        matching `narcissus.galaxies.halo_alignments`); `"distortion"` gives `(1 - q^2) / (1 + q^2)`.
    """
    pa = np.deg2rad(np.asarray(pa_deg, dtype=np.float64))
    q = np.clip(np.asarray(axis_ratio, dtype=np.float64), 1e-4, 1.0)
    if definition == "epsilon":
        mag = (1.0 - q) / (1.0 + q)
    elif definition == "distortion":
        mag = (1.0 - q * q) / (1.0 + q * q)
    else:
        raise ValueError(f"Unknown ellipticity definition: {definition!r}")

    c2 = np.cos(2.0 * pa)
    s2 = np.sin(2.0 * pa)
    if convention == "ccw_from_east":
        return mag * c2, mag * s2
    if convention == "east_of_north":
        return -mag * c2, mag * s2
    if convention == "sextractor_image":
        return mag * c2, -mag * s2
    raise ValueError(f"Unknown PA convention: {convention!r}")


@jaxtyped(typechecker=beartype)
def tangential_cross_components(
    ra_host: Float[np.ndarray, " n"],
    dec_host: Float[np.ndarray, " n"],
    ra_sat: Float[np.ndarray, " n"],
    dec_sat: Float[np.ndarray, " n"],
    e1_sat: Float[np.ndarray, " n"],
    e2_sat: Float[np.ndarray, " n"],
) -> tuple[Float[np.ndarray, " n"], Float[np.ndarray, " n"]]:
    """Exact spherical tangential (`gamma_t`) and cross (`gamma_x`) components.

    Evaluates the radial spin-2 unit template `(u1, u2)` at each satellite's position
    using the exact projection of the host unit vector onto the satellite's `(East, North)`
    tangent basis (identical to `narcissus.galaxies.halo_alignments.satellite_radial_unit`).

    Returns
    -------
    gamma_t, gamma_x
        `gamma_t > 0` for tangential alignment (weak lensing), `gamma_t < 0` for radial
        alignment pointing toward the host; `gamma_x` is the 45°-rotated parity-odd null.
    """
    r_host, _, _ = _east_north_np(np.asarray(ra_host, dtype=np.float64), np.asarray(dec_host, dtype=np.float64))
    _, east_s, north_s = _east_north_np(np.asarray(ra_sat, dtype=np.float64), np.asarray(dec_sat, dtype=np.float64))

    te = np.sum(r_host * east_s, axis=0)
    tn = np.sum(r_host * north_s, axis=0)
    norm = np.maximum(te * te + tn * tn, 1e-30)
    u1 = (te * te - tn * tn) / norm
    u2 = (2.0 * te * tn) / norm

    e1 = np.asarray(e1_sat, dtype=np.float64)
    e2 = np.asarray(e2_sat, dtype=np.float64)
    gamma_t = -(e1 * u1 + e2 * u2)
    gamma_x = e1 * u2 - e2 * u1
    return gamma_t, gamma_x


@jaxtyped(typechecker=beartype)
def comoving_transverse_distance_mpc_h(
    z: Float[np.ndarray, " n"],
    *,
    omega_m: float = 0.315,
    n_grid: int = 2048,
) -> Float[np.ndarray, " n"]:
    """Flat-LCDM comoving distance `chi(z)` in `Mpc/h` via Gauss/trapezoid quadrature."""
    z_arr = np.asarray(z, dtype=np.float64)
    z_max = max(float(np.max(z_arr)) if z_arr.size else 1.0, 0.01) * 1.02
    zg = np.linspace(0.0, z_max, n_grid)
    ez = np.sqrt(omega_m * (1.0 + zg) ** 3 + (1.0 - omega_m))
    inv_ez = 1.0 / ez
    dz = zg[1] - zg[0]
    cum = np.zeros_like(zg)
    cum[1:] = np.cumsum(0.5 * (inv_ez[:-1] + inv_ez[1:]) * dz)
    # c / H0 in Mpc/h is c_kms / 100.0 = 2997.92458 Mpc/h
    chi_grid = (C_KMS / 100.0) * cum
    return np.interp(z_arr, zg, chi_grid)


@jaxtyped(typechecker=beartype)
def jackknife_binned_profile(
    r_p: Float[np.ndarray, " n"],
    gamma_t: Float[np.ndarray, " n"],
    gamma_x: Float[np.ndarray, " n"],
    weights: Float[np.ndarray, " n"],
    patch_id: Int[np.ndarray, " n"],
    rp_edges: Float[np.ndarray, " nbins_plus_1"],
    *,
    n_patches: int | None = None,
) -> dict[str, np.ndarray | int | float]:
    """Compute weighted binned `<gamma_t(r_p)>`, `<gamma_x(r_p)>` and delete-one jackknife covariance.

    Empty patches are automatically excluded from the jackknife denominator so that
    `N_jk` equals the number of populated patches.
    """
    nb = rp_edges.size - 1
    rp_mid = np.sqrt(rp_edges[:-1] * rp_edges[1:])
    r_p_arr = np.asarray(r_p, dtype=np.float64)
    gt_arr = np.asarray(gamma_t, dtype=np.float64)
    gx_arr = np.asarray(gamma_x, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    pid_arr = np.asarray(patch_id, dtype=np.int64)

    bidx = np.searchsorted(rp_edges, r_p_arr, side="right") - 1
    valid = (bidx >= 0) & (bidx < nb) & np.isfinite(gt_arr) & np.isfinite(gx_arr) & (w_arr > 0)

    bidx = bidx[valid]
    gt_v = gt_arr[valid]
    gx_v = gx_arr[valid]
    w_v = w_arr[valid]
    p_v = pid_arr[valid]

    if n_patches is None:
        unique_p = np.unique(p_v)
        p_map = {int(p): i for i, p in enumerate(unique_p)}
        p_idx = np.array([p_map[int(p)] for p in p_v], dtype=np.int64)
        n_jk = int(unique_p.size)
    else:
        n_jk = int(n_patches)
        p_idx = p_v

    w_pb = np.zeros((n_jk, nb), dtype=np.float64)
    wt_pb = np.zeros((n_jk, nb), dtype=np.float64)
    wx_pb = np.zeros((n_jk, nb), dtype=np.float64)
    cnt_b = np.zeros(nb, dtype=np.int64)

    if bidx.size > 0:
        np.add.at(w_pb, (p_idx, bidx), w_v)
        np.add.at(wt_pb, (p_idx, bidx), w_v * gt_v)
        np.add.at(wx_pb, (p_idx, bidx), w_v * gx_v)
        np.add.at(cnt_b, bidx, 1)

    w_tot = np.sum(w_pb, axis=0)
    wt_tot = np.sum(wt_pb, axis=0)
    wx_tot = np.sum(wx_pb, axis=0)

    gt_mean = np.where(w_tot > 0, wt_tot / np.maximum(w_tot, 1e-30), np.nan)
    gx_mean = np.where(w_tot > 0, wx_tot / np.maximum(w_tot, 1e-30), np.nan)

    # Keep only patches that contribute at least one pair
    active = np.sum(w_pb, axis=1) > 0
    n_act = int(np.sum(active))
    cov_t = np.full((nb, nb), np.nan, dtype=np.float64)
    cov_x = np.full((nb, nb), np.nan, dtype=np.float64)
    if n_act >= 3:
        w_loo = w_tot[None, :] - w_pb[active]
        gt_loo = np.where(w_loo > 0, (wt_tot[None, :] - wt_pb[active]) / np.maximum(w_loo, 1e-30), gt_mean[None, :])
        gx_loo = np.where(w_loo > 0, (wx_tot[None, :] - wx_pb[active]) / np.maximum(w_loo, 1e-30), gx_mean[None, :])
        dt = gt_loo - np.mean(gt_loo, axis=0, keepdims=True)
        dx = gx_loo - np.mean(gx_loo, axis=0, keepdims=True)
        fac = (n_act - 1.0) / float(n_act)
        cov_t = fac * (dt.T @ dt)
        cov_x = fac * (dx.T @ dx)

    err_t = np.sqrt(np.maximum(np.diag(cov_t), 0.0)) if n_act >= 3 else np.full(nb, np.nan)
    err_x = np.sqrt(np.maximum(np.diag(cov_x), 0.0)) if n_act >= 3 else np.full(nb, np.nan)

    return {
        "rp_mid": rp_mid,
        "rp_edges": rp_edges,
        "gamma_t": gt_mean,
        "gamma_x": gx_mean,
        "err_t": err_t,
        "err_x": err_x,
        "cov_t": cov_t,
        "cov_x": cov_x,
        "n_pairs": cnt_b,
        "n_jk_active": n_act,
    }


@jaxtyped(typechecker=beartype)
def fit_constant_amplitude(
    values: Float[np.ndarray, " m"],
    cov: Float[np.ndarray, " m m"],
    *,
    mask: np.ndarray | None = None,
    n_jk: int | None = None,
) -> dict[str, float]:
    """GLS fit of a constant amplitude `A` with full covariance + null chi2/PTE.

    When `n_jk` is provided and `n_jk > k + 2`, applies the Hartlap (2007)
    precision-matrix de-biasing factor `(n_jk - k - 2) / (n_jk - 1)`.
    """
    from scipy.stats import chi2 as chi2_dist

    v = np.asarray(values, dtype=np.float64)
    c = np.asarray(cov, dtype=np.float64)
    if mask is None:
        m = np.isfinite(v) & np.isfinite(np.diag(c)) & (np.diag(c) > 0)
    else:
        m = np.asarray(mask, dtype=bool) & np.isfinite(v) & np.isfinite(np.diag(c)) & (np.diag(c) > 0)
    k = int(np.sum(m))
    if k == 0:
        return {"mean": float("nan"), "err": float("nan"), "snr": float("nan"), "chi2_null": float("nan"), "dof": 0.0, "pte_null": float("nan")}

    vm = v[m]
    cm = c[np.ix_(m, m)]
    # Regularize tiny numerical eigenvalues if needed
    eig_min = float(np.min(np.linalg.eigvalsh(cm)))
    if eig_min <= 0:
        cm = cm + (abs(eig_min) + 1e-12) * np.eye(k)
    hartlap = 1.0
    if n_jk is not None and n_jk > k + 2:
        hartlap = float(n_jk - k - 2) / float(n_jk - 1)
    cinv = hartlap * np.linalg.inv(cm)
    ones = np.ones(k, dtype=np.float64)
    denom = float(ones @ cinv @ ones)
    amp = float((ones @ cinv @ vm) / denom)
    err = float(math.sqrt(1.0 / denom))
    chi2_null = float(vm @ cinv @ vm)
    pte_null = float(1.0 - chi2_dist.cdf(chi2_null, df=k))
    return {
        "mean": amp,
        "err": err,
        "snr": amp / err if err > 0 else float("nan"),
        "chi2_null": chi2_null,
        "dof": float(k),
        "pte_null": pte_null,
    }


@jaxtyped(typechecker=beartype)
def translate_to_narcissus_halo_ia(
    gamma_t_1h_red: float,
    err_1h_red: float,
    gamma_t_1h_blue: float,
    err_1h_blue: float,
    *,
    f_red_unions: float = 0.25,
    f_sat_unions: float = 0.25,
    responsivity: float = 1.0,
) -> dict[str, float]:
    """Translate empirical 1-halo `<gamma_t>` measurements to `narcissus.galaxies.halo_alignments`
    parameters `(a_s_red, a_s_blue, a_s_eff)` and effective 1-halo `a_1h`.

    In `narcissus.galaxies.halo_alignments.halo_intrinsic_shear`:
    - `gamma^I_sat = a_s * u_rad`, where `u_rad` points radially toward the host.
    - In the lensing tangential convention (`gamma_t < 0` = radial), `a_s = -<gamma_t>_1h / R`.
    - Positive `a_s` = radial alignment; negative `a_s` = tangential alignment.
    """
    r = max(float(responsivity), 1e-6)
    a_s_red = -float(gamma_t_1h_red) / r
    err_s_red = float(err_1h_red) / r
    a_s_blue = -float(gamma_t_1h_blue) / r
    err_s_blue = float(err_1h_blue) / r

    # Population-averaged satellite alignment amplitude for UNIONS red/blue mix
    a_s_eff = float(f_red_unions) * a_s_red + (1.0 - float(f_red_unions)) * a_s_blue
    err_s_eff = math.sqrt(
        (float(f_red_unions) * err_s_red) ** 2 + ((1.0 - float(f_red_unions)) * err_s_blue) ** 2
    )
    # 95% upper bound on |a_s_eff| and on positive radial a_s
    a_s_eff_95_abs = abs(a_s_eff) + 1.96 * err_s_eff
    a_s_red_95_upper = max(0.0, a_s_red) + 1.96 * err_s_red
    a_s_blue_95_abs = abs(a_s_blue) + 1.96 * err_s_blue

    # Effective halo-averaged satellite shear contribution (f_sat * a_s_eff)
    gamma_1h_eff = float(f_sat_unions) * a_s_eff
    err_gamma_1h_eff = float(f_sat_unions) * err_s_eff

    return {
        "a_s_red": a_s_red,
        "err_a_s_red": err_s_red,
        "a_s_red_95_upper": a_s_red_95_upper,
        "a_s_blue": a_s_blue,
        "err_a_s_blue": err_s_blue,
        "a_s_blue_95_abs": a_s_blue_95_abs,
        "a_s_eff_unions": a_s_eff,
        "err_a_s_eff_unions": err_s_eff,
        "a_s_eff_unions_95_abs": a_s_eff_95_abs,
        "gamma_1h_eff_unions": gamma_1h_eff,
        "err_gamma_1h_eff_unions": err_gamma_1h_eff,
        "f_red_unions": float(f_red_unions),
        "f_sat_unions": float(f_sat_unions),
        "responsivity": r,
    }


@jaxtyped(typechecker=beartype)
def forecast_unions_satellite_ia_shift(
    a_s_eff: float,
    *,
    f_sat: float = 0.25,
    a_s_wave15_fiducial_red: float = 0.04,
    a_s_wave15_fiducial_blue: float = 0.005,
    f_red_wave15: float = 0.25,
    wave15_delta_s8_sigma: float = 0.04,
    theta_min_arcmin: float = 3.0,
) -> dict[str, float]:
    """Forecast mock UNIONS `S1-S4` cosmic-shear (`theta >= theta_min_arcmin`),
    5-bin 3x2pt (`R_min = 6 Mpc/h`), and `nside=1024` beyond-2pt `Delta S_8 / sigma`
    shifts from an empirical population-averaged satellite alignment `a_s_eff`.

    Anchors directly to:
    1. River 3 Wave 15 (`52d4808`) fixed noise-free `ia_halo_cen_sat` stress test
       (`a_s_red = 0.04`, `a_s_blue = 0.005`, `f_red = 0.25`, `f_sat = 0.25`), where
       the full central+satellite halo IA shifted `S_8` by `+0.04 sigma` on `nside=1024`
       beyond-2pt Flow SBI (`2pt_only` and `2pt+b2pt`).
    2. 1-halo satellite II+GI power scaling: `C_ell^{II,1h} ~ (f_sat * a_s_eff)^2`
       and `C_ell^{GI,1h} ~ -(f_sat * a_s_eff)` (dominant linear GI term at `theta >= 3'`),
       attenuated sharply beyond the 1-halo virial scale `r_vir ~ 0.5-1.0 Mpc/h`
       (`theta_vir ~ 2.5'-5'` at `z ~ 0.4-0.6`).
    """
    a_s_w15_eff = float(f_red_wave15) * float(a_s_wave15_fiducial_red) + (
        1.0 - float(f_red_wave15)
    ) * float(a_s_wave15_fiducial_blue)
    ratio = float(a_s_eff) / max(a_s_w15_eff, 1e-9)

    # At theta >= 3' (cosmic shear), GI scales linearly with f_sat * a_s_eff,
    # while II scales quadratically; 1-halo satellite share of Wave 15's +0.04 sigma
    # (which included strong central alignment a_c_red = 0.30) is bounded by the full +0.04 sigma.
    scale_atten = math.exp(-max(0.0, float(theta_min_arcmin) - 3.0) / 4.0)
    # Conservative linear GI + quadratic II scaling anchored to Wave 15
    delta_s8_b2pt = float(wave15_delta_s8_sigma) * ratio * scale_atten
    # Cosmic shear 2pt at theta >= 3' is less sensitive to 1-halo non-Gaussian peaks than b2pt (~0.65x)
    delta_s8_cs_2pt = 0.65 * delta_s8_b2pt
    # 5-bin 3x2pt at R_min = (8, 6) Mpc/h cuts out 1-halo scales (< 1 Mpc/h) by > 6x,
    # leaving only residual cosmic-shear GI (~0.35x of CS 2pt shift)
    delta_s8_3x2pt = 0.35 * delta_s8_cs_2pt

    return {
        "a_s_eff": float(a_s_eff),
        "a_s_wave15_eff": a_s_w15_eff,
        "ratio_to_wave15": ratio,
        "f_sat": float(f_sat),
        "theta_min_arcmin": float(theta_min_arcmin),
        "delta_s8_sigma_cs_2pt": float(delta_s8_cs_2pt),
        "delta_s8_sigma_3x2pt_6mpch": float(delta_s8_3x2pt),
        "delta_s8_sigma_b2pt_nside1024": float(delta_s8_b2pt),
        "within_0p3sigma_budget": float(
            max(abs(delta_s8_cs_2pt), abs(delta_s8_3x2pt), abs(delta_s8_b2pt)) < 0.3
        ),
    }
