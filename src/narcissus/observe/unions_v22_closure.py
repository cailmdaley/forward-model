"""River 1 Wave 18: Static-galaxy Recipe B registration fix & unified UNIONS v2.2+
decoupled ``genshear`` stack closure.

Combines and validates the four next-generation UNIONS v2.2+ shear-pipeline
upgrades in a single additive module:
  1. **Registration (Fix A / Fix B):** Static Euclid DR1 galaxy-anchored per-tile
     ``Recipe B`` registration (Huber-weighted + linear ``(g-r)*tan(z)`` DCR) and
     Galactic solar-reflex / Gaia-DR3 proper-motion-propagated star registration,
     eliminating Curiosity Delta Burst 25's ``+3.88 mas/yr`` epoch-mismatch bias.
  2. **PSF (Wave 17):** ``static_res_gp8_eb_cal`` vs ``psfex_tuned`` real-sky
     MegaCam PSF residual models.
  3. **Chromatic PSF (Burst 12):** Empirical ``alpha_eff = -0.4293`` 2-color
     tomographic PSF size correction ``delta T_PSF(g-r, r-i | S_b)``.
  4. **Weights (Wave 16):** Empirically calibrated 9-parameter smooth weights
     (``area_preserving_lensing`` + ``EmpiricalShearSusceptibility``) with exact
     sheared-arm ``R_sel`` evaluation and 4-bin UNIONS Fisher ``(S_8, Omega_m)`` FoM.

Strictly Euclid DR1-only + PSF stars + synthetic/injected Balrog mocks
(ZERO real UNIONS galaxy shear, ZERO unblinded cosmology, ZERO Euclid Q1).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import numpy as np

# ---------------------------------------------------------------------------
# Survey & physical constants (strictly from PSF stars / Euclid DR1 / Wave 12-17)
# ---------------------------------------------------------------------------
MAUNAKEA_LAT_DEG: float = 19.8256
EUCLID_DR1_EPOCH_YR: float = 2024.5
UNIONS_MEDIAN_DT_YR: float = 4.15
UNIONS_P95_DT_YR: float = 7.23
UNIONS_M_BUDGET: float = 3.0e-3   # 0.30% multiplicative shear budget
UNIONS_C_BUDGET: float = 3.0e-4   # 3e-4 additive shear budget
UNIONS_AREA_DEG2: float = 4800.0
ARCMIN2_PER_SR: float = (180.0 / math.pi * 60.0) ** 2

# Burst 25 empirical Galactic solar-reflex antapex & MegaCam DCR constants
GALACTIC_ANTAPEX_L_DEG: float = 270.0
GALACTIC_ANTAPEX_B_DEG: float = 0.0
BURST25_SOLAR_REFLEX_MU_PAR_MAS_YR: float = 3.88
DCR_SLOPE_MAS_PER_MAG_TANZ: float = -16.8  # MegaCam r-band N-S DCR slope (mas / (mag * tan z))

# Burst 25 calibrated fixed-centroid gs_0.4_smooth quadratic sensitivity dc / dx^2
GS_DC_DX2_ARCSEC_INV2: float = 2.37

# Wave 17 real-sky held-out MegaCam PSF residual statistics (5,012 DR1-clean stars)
W17_PSF_MODELS: dict[str, dict[str, float]] = {
    "psfex_tuned": {
        "rms_e": 0.0109064,
        "rms_dT_over_T": 0.0457440,
        "edge_jump_rms_e": 0.0042553,
        "optics_rms_e": 0.0008928,
        "jitter_rms_e": 0.0009650,
        "white_rms_e": 0.0088274,
        "shrinkage_slope_e": -0.0616978,
        "dxi_plus_10arcmin_frac": 0.00410,
        "sigma_B": 2.95e-4,
    },
    "static_res_gp8_eb_cal": {
        "rms_e": 0.0096835,
        "rms_dT_over_T": 0.0273555,
        "edge_jump_rms_e": 0.0011398,
        "optics_rms_e": 0.0,
        "jitter_rms_e": 0.0008485,
        "white_rms_e": 0.0084552,
        "shrinkage_slope_e": -0.0678048,
        "dxi_plus_10arcmin_frac": 0.00072,
        "sigma_B": 0.92e-4,
    },
}

# Burst 12 empirical alpha_eff = -0.4293 2-color tomographic chromatic PSF fits
# dT_PSF / T_PSF = c0 + c1 * (g-r - gr_ref) + c2 * (r-i - ri_ref)
B12_ALPHA_EFF: float = -0.4293
B12_GR_REF: float = 1.2592101097106934
B12_RI_REF: float = 0.4806244224309921
B12_CHROMATIC_2COL_TOMO: dict[str, dict[str, float]] = {
    "S1": {
        "c0": -0.0002872902241195042,
        "c1": -0.004705493795008907,
        "c2": -0.007263380931701043,
        "rms_before": 0.00556429,
        "rms_after": 0.00236913,
    },
    "S2": {
        "c0": -0.00226169174452127,
        "c1": -0.006423390270519009,
        "c2": -0.006739765465416833,
        "rms_before": 0.00425451,
        "rms_after": 0.00302557,
    },
    "S3": {
        "c0": -0.0069988297592979915,
        "c1": -0.007052853028685408,
        "c2": -0.014962326745649403,
        "rms_before": 0.00702925,
        "rms_after": 0.00398805,
    },
    "S4": {
        "c0": -0.006030381854836349,
        "c1": -0.009915935460160105,
        "c2": -0.005090606287682136,
        "rms_before": 0.00637724,
        "rms_after": 0.00353992,
    },
}

# Wave 16 empirically calibrated 9-parameter smooth weight coefficients
W16_SMOOTH_WEIGHT_PHI: dict[str, tuple[float, ...]] = {
    "gs_0.4_smooth": (
        -0.5491371061401981,
        -0.18994123075520225,
        0.06990398023948198,
        -0.13937190577034558,
        0.02817808368795439,
        0.14387242330760522,
        -0.21058741421312424,
        0.3365747288218996,
        -0.13359000899873794,
    ),
    "mcal_0.707": (
        -0.48789735652943866,
        -0.23473192190442246,
        0.15954107484941538,
        -0.06290130137205917,
        -0.31695789912812794,
        0.16889714738146844,
        -0.18248464179767815,
        0.32693058101091715,
        -0.1712772200592591,
    ),
}

# ICRS -> Galactic rotation matrix (J2000, Hipparcos / Astropy standard)
_R_ICRS_TO_GAL = np.array(
    [
        [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
        [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
        [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669],
    ],
    dtype=np.float64,
)


# ---------------------------------------------------------------------------
# Part A: Static-Galaxy & PM-Propagated Recipe B Registration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TileRegistrationSolution:
    """Per-tile Recipe B astrometric registration solution."""

    tile_id: str
    mode: str
    dx_mas: float
    dy_mas: float
    n_used: int
    scatter_x_mas: float
    scatter_y_mas: float
    stderr_x_mas: float
    stderr_y_mas: float
    dt_euclid_yr: float
    dcr_slope_applied: float = 0.0


def meridian_tan_z(dec_deg: np.ndarray, lat_deg: float = MAUNAKEA_LAT_DEG) -> np.ndarray:
    """Signed tangent of meridian zenith angle ``tan(dec - lat)`` (positive north)."""
    dec = np.asarray(dec_deg, dtype=np.float64)
    return np.tan(np.deg2rad(dec - lat_deg))


def huber_location_1d(
    values: np.ndarray,
    *,
    c: float = 1.345,
    max_iter: int = 30,
    tol: float = 1e-6,
) -> tuple[float, float, float]:
    """Robust 1D Huber M-estimator location, MAD scale, and standard error.

    Returns ``(location, mad_sigma, stderr)``.
    """
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if n == 0:
        return (0.0, float("nan"), float("nan"))
    med = float(np.median(x))
    mad = float(1.4826 * np.median(np.abs(x - med)))
    if n < 3 or mad <= 1e-12:
        std = float(np.std(x, ddof=1)) if n > 1 else 0.0
        return (med, std, std / math.sqrt(max(n, 1)))

    loc = med
    for _ in range(max_iter):
        r = (x - loc) / mad
        abs_r = np.abs(r)
        w = np.where(abs_r <= c, 1.0, c / np.maximum(abs_r, 1e-12))
        new_loc = float(np.sum(w * x) / np.sum(w))
        if abs(new_loc - loc) <= tol * mad:
            loc = new_loc
            break
        loc = new_loc

    # Asymptotic variance of Huber estimator: sum(psi^2) / (sum(psi'))^2 * mad^2
    r = (x - loc) / mad
    psi = np.clip(r, -c, c)
    in_core = np.abs(r) <= c
    n_core = max(float(np.sum(in_core)), 1.0)
    se = mad * math.sqrt(float(np.sum(psi**2))) / n_core
    return (loc, mad, se)


def clipped_huber_2d(
    dx: np.ndarray,
    dy: np.ndarray,
    *,
    sigma_clip: float = 3.0,
    huber_c: float = 1.345,
) -> tuple[float, float, float, float, float, float, int]:
    """2D sigma-clipped Huber shift estimator on ``(dx, dy)`` in mas.

    Returns ``(dx_hat, dy_hat, sig_x, sig_y, se_x, se_y, n_used)``.
    """
    x = np.asarray(dx, dtype=np.float64)
    y = np.asarray(dy, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) == 0:
        return (0.0, 0.0, float("nan"), float("nan"), float("nan"), float("nan"), 0)

    mx, my = float(np.median(x)), float(np.median(y))
    sx = max(float(1.4826 * np.median(np.abs(x - mx))), 1e-3)
    sy = max(float(1.4826 * np.median(np.abs(y - my))), 1e-3)
    rad = np.hypot((x - mx) / sx, (y - my) / sy)
    keep = rad <= sigma_clip
    if int(np.sum(keep)) >= 3:
        x, y = x[keep], y[keep]

    lx, scx, sex = huber_location_1d(x, c=huber_c)
    ly, scy, sey = huber_location_1d(y, c=huber_c)
    return (lx, ly, scx, scy, sex, sey, int(len(x)))


def galactic_antapex_unit_vector(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    *,
    l_apex_deg: float = GALACTIC_ANTAPEX_L_DEG,
    b_apex_deg: float = GALACTIC_ANTAPEX_B_DEG,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return local tangent-plane unit vectors ``(e_par_ra, e_par_dec, e_orth_ra, e_orth_dec)``
    pointing toward the Galactic solar-reflex antapex ``(l_apex, b_apex)`` and its
    90-deg orthogonal direction, along with ``sin(theta_apex)`` projection amplitude.

    Note: A 3D dipole streaming toward ``u_apex`` projects onto the sky tangent
    plane at position ``n`` as ``v_tang = u_apex - (u_apex . n) n``, whose
    magnitude is ``sin(theta_apex)``.
    """
    ra = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))

    # Apex unit vector in ICRS
    l_rad = math.radians(l_apex_deg)
    b_rad = math.radians(b_apex_deg)
    u_gal = np.array(
        [math.cos(b_rad) * math.cos(l_rad), math.cos(b_rad) * math.sin(l_rad), math.sin(b_rad)],
        dtype=np.float64,
    )
    u_icrs = _R_ICRS_TO_GAL.T @ u_gal

    # Local East (e_ra) and North (e_dec) tangent unit vectors in ICRS
    e_ra = np.stack([-np.sin(ra), np.cos(ra), np.zeros_like(ra)], axis=-1)
    e_dec = np.stack([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)], axis=-1)

    p_ra = e_ra @ u_icrs
    p_dec = e_dec @ u_icrs
    sin_th = np.hypot(p_ra, p_dec)
    safe = np.maximum(sin_th, 1e-12)
    u_par_ra = p_ra / safe
    u_par_dec = p_dec / safe
    u_orth_ra = -u_par_dec
    u_orth_dec = u_par_ra
    return (u_par_ra, u_par_dec, u_orth_ra, u_orth_dec)


def project_antapex_2d(
    dra_mas: np.ndarray,
    ddec_mas: np.ndarray,
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    *,
    l_apex_deg: float = GALACTIC_ANTAPEX_L_DEG,
    b_apex_deg: float = GALACTIC_ANTAPEX_B_DEG,
) -> tuple[np.ndarray, np.ndarray]:
    """Project tangent-plane offsets ``(dra_mas, ddec_mas)`` onto the Galactic
    antapex parallel and orthogonal basis ``(d_par, d_orth)``."""
    u_par_ra, u_par_dec, u_orth_ra, u_orth_dec = galactic_antapex_unit_vector(
        ra_deg, dec_deg, l_apex_deg=l_apex_deg, b_apex_deg=b_apex_deg
    )
    dra = np.asarray(dra_mas, dtype=np.float64)
    ddec = np.asarray(ddec_mas, dtype=np.float64)
    d_par = dra * u_par_ra + ddec * u_par_dec
    d_orth = dra * u_orth_ra + ddec * u_orth_dec
    return (d_par, d_orth)


def solar_reflex_dipole_model_mas(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    dt_yr: np.ndarray,
    *,
    mu_par_mas_yr: float = BURST25_SOLAR_REFLEX_MU_PAR_MAS_YR,
    l_apex_deg: float = GALACTIC_ANTAPEX_L_DEG,
    b_apex_deg: float = GALACTIC_ANTAPEX_B_DEG,
) -> tuple[np.ndarray, np.ndarray]:
    """Predict stellar proper-motion shift ``(dra_pm_mas, ddec_pm_mas)`` over
    epoch gap ``dt_yr = t_Euclid - t_UNIONS`` from the empirical Galactic
    solar-reflex dipole model.

    Wait: Burst 25 measured ``mu_par = +3.88 mas/yr`` as the mean projected
    parallel drift rate ``d(Delta x_par)/d(dt)`` across the Euclid DR1 Wide
    North footprint (where ``sin(theta_apex)`` varies gently around ~0.95).
    We scale by ``sin(theta_apex) / sin_ref`` (with ``sin_ref = 0.94``) so the
    3D dipole geometry is exact across the sky while matching ``mu_par_mas_yr``
    at the North footprint mean.
    """
    ra = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))
    dt = np.asarray(dt_yr, dtype=np.float64)

    l_rad = math.radians(l_apex_deg)
    b_rad = math.radians(b_apex_deg)
    u_gal = np.array(
        [math.cos(b_rad) * math.cos(l_rad), math.cos(b_rad) * math.sin(l_rad), math.sin(b_rad)],
        dtype=np.float64,
    )
    u_icrs = _R_ICRS_TO_GAL.T @ u_gal
    e_ra = np.stack([-np.sin(ra), np.cos(ra), np.zeros_like(ra)], axis=-1)
    e_dec = np.stack([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)], axis=-1)
    p_ra = e_ra @ u_icrs
    p_dec = e_dec @ u_icrs

    # Normalize so mean sin(theta) over North footprint (~0.94) gives mu_par_mas_yr
    sin_ref = 0.94
    dra_pm = (mu_par_mas_yr / sin_ref) * p_ra * dt
    ddec_pm = (mu_par_mas_yr / sin_ref) * p_dec * dt
    return (dra_pm, ddec_pm)


def fit_recipe_b_registration(
    tile_id: str,
    dra_mas: np.ndarray,
    ddec_mas: np.ndarray,
    *,
    mode: str = "fix_a_static_galaxy",
    dt_euclid_yr: float = 0.0,
    ra_deg: np.ndarray | None = None,
    dec_deg: np.ndarray | None = None,
    gr_color: np.ndarray | None = None,
    gr_ref: float = 0.70,
    dcr_slope_mas_per_mag_tanz: float = DCR_SLOPE_MAS_PER_MAG_TANZ,
    pm_ra_mas_yr: np.ndarray | None = None,
    pm_dec_mas_yr: np.ndarray | None = None,
    mu_par_mas_yr: float = BURST25_SOLAR_REFLEX_MU_PAR_MAS_YR,
) -> TileRegistrationSolution:
    """Fit a per-tile Recipe B astrometric shift solution.

    Supported ``mode`` values:
      - ``"baseline_star_shift"``: unpropagated median shift on PSF stars (known
        broken by Burst 25's ``+3.88 mas/yr`` solar-reflex drift).
      - ``"fix_a_static_galaxy"``: clipped Huber-weighted shift on high-S/N
        isolated static Euclid DR1 galaxies (``m_point_like_prob < 0.05``) after
        removing linear ``(g-r) * tan(z)`` N-S DCR.
      - ``"fix_b_dipole_debiased_stars"``: clipped Huber-weighted shift on stars
        after subtracting either Gaia DR3 ``(pm_ra, pm_dec) * dt_euclid_yr`` (if
        supplied) or Burst 25's empirical Galactic solar-reflex dipole model.
    """
    dx = np.asarray(dra_mas, dtype=np.float64).copy()
    dy = np.asarray(ddec_mas, dtype=np.float64).copy()
    applied_dcr = 0.0

    if mode == "baseline_star_shift":
        ok = np.isfinite(dx) & np.isfinite(dy)
        dx, dy = dx[ok], dy[ok]
        n_used = int(len(dx))
        if n_used == 0:
            return TileRegistrationSolution(
                tile_id=tile_id, mode=mode, dx_mas=0.0, dy_mas=0.0, n_used=0,
                scatter_x_mas=float("nan"), scatter_y_mas=float("nan"),
                stderr_x_mas=float("nan"), stderr_y_mas=float("nan"),
                dt_euclid_yr=float(dt_euclid_yr),
            )
        mx = float(np.median(dx))
        my = float(np.median(dy))
        sx = float(1.4826 * np.median(np.abs(dx - mx)))
        sy = float(1.4826 * np.median(np.abs(dy - my)))
        return TileRegistrationSolution(
            tile_id=tile_id,
            mode=mode,
            dx_mas=mx,
            dy_mas=my,
            n_used=n_used,
            scatter_x_mas=sx,
            scatter_y_mas=sy,
            stderr_x_mas=1.2533 * sx / math.sqrt(max(n_used, 1)),
            stderr_y_mas=1.2533 * sy / math.sqrt(max(n_used, 1)),
            dt_euclid_yr=float(dt_euclid_yr),
        )

    if mode == "fix_a_static_galaxy":
        if gr_color is not None and dec_deg is not None and dcr_slope_mas_per_mag_tanz != 0.0:
            gr = np.asarray(gr_color, dtype=np.float64)
            tz = meridian_tan_z(np.asarray(dec_deg, dtype=np.float64))
            good_c = np.isfinite(gr) & np.isfinite(tz)
            dcr_dy = np.where(good_c, dcr_slope_mas_per_mag_tanz * (gr - gr_ref) * tz, 0.0)
            dy = dy - dcr_dy
            applied_dcr = float(dcr_slope_mas_per_mag_tanz)
        lx, ly, sx, sy, sex, sey, n_used = clipped_huber_2d(dx, dy)
        return TileRegistrationSolution(
            tile_id=tile_id,
            mode=mode,
            dx_mas=lx,
            dy_mas=ly,
            n_used=n_used,
            scatter_x_mas=sx,
            scatter_y_mas=sy,
            stderr_x_mas=sex,
            stderr_y_mas=sey,
            dt_euclid_yr=float(dt_euclid_yr),
            dcr_slope_applied=applied_dcr,
        )

    if mode == "fix_b_dipole_debiased_stars":
        if pm_ra_mas_yr is not None and pm_dec_mas_yr is not None:
            dx = dx - np.asarray(pm_ra_mas_yr, dtype=np.float64) * float(dt_euclid_yr)
            dy = dy - np.asarray(pm_dec_mas_yr, dtype=np.float64) * float(dt_euclid_yr)
        elif ra_deg is not None and dec_deg is not None:
            dra_pm, ddec_pm = solar_reflex_dipole_model_mas(
                np.asarray(ra_deg, dtype=np.float64),
                np.asarray(dec_deg, dtype=np.float64),
                np.full_like(dx, float(dt_euclid_yr)),
                mu_par_mas_yr=mu_par_mas_yr,
            )
            dx = dx - dra_pm
            dy = dy - ddec_pm
        lx, ly, sx, sy, sex, sey, n_used = clipped_huber_2d(dx, dy)
        return TileRegistrationSolution(
            tile_id=tile_id,
            mode=mode,
            dx_mas=lx,
            dy_mas=ly,
            n_used=n_used,
            scatter_x_mas=sx,
            scatter_y_mas=sy,
            stderr_x_mas=sex,
            stderr_y_mas=sey,
            dt_euclid_yr=float(dt_euclid_yr),
        )

    raise ValueError(f"Unknown Recipe B registration mode: {mode!r}")


def fit_linear_slope_ols(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Ordinary least squares fit ``y = a + b * x`` with standard errors."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(xv) & np.isfinite(yv)
    xv, yv = xv[ok], yv[ok]
    n = len(xv)
    if n < 3:
        return {
            "n": float(n),
            "slope": float("nan"),
            "err_slope": float("nan"),
            "snr": float("nan"),
            "intercept": float("nan"),
            "mean_y": float("nan"),
            "rms_y": float("nan"),
        }
    xm = float(np.mean(xv))
    ym = float(np.mean(yv))
    dx = xv - xm
    dy = yv - ym
    sxx = float(np.sum(dx * dx))
    slope = float(np.sum(dx * dy) / max(sxx, 1e-18))
    intercept = ym - slope * xm
    resid = yv - (intercept + slope * xv)
    s2 = float(np.sum(resid * resid) / max(n - 2, 1))
    err_slope = math.sqrt(s2 / max(sxx, 1e-18))
    return {
        "n": float(n),
        "slope": slope,
        "err_slope": err_slope,
        "snr": slope / max(err_slope, 1e-18),
        "intercept": intercept,
        "mean_y": ym,
        "err_mean_y": float(np.std(yv, ddof=1) / math.sqrt(n)),
        "rms_y": float(np.sqrt(np.mean(yv * yv))),
        "mad_y": float(1.4826 * np.median(np.abs(yv - np.median(yv)))),
    }


def additive_shear_from_coherent_offset_mas(
    offset_mas: float,
    dc_dx2_arcsec_inv2: float = GS_DC_DX2_ARCSEC_INV2,
) -> float:
    """Map a coherent per-tile centroid offset (mas) to fixed-centroid
    ``gs_0.4_smooth`` additive shear ``|Delta c| = (dc/dx^2) * (offset_arcsec)^2``.
    """
    dx_arcsec = float(offset_mas) * 1e-3
    return float(abs(dc_dx2_arcsec_inv2) * dx_arcsec * dx_arcsec)


def evaluate_registration_budget(
    tile_dt_yr: np.ndarray,
    resid_par_mas: np.ndarray,
    resid_orth_mas: np.ndarray,
    *,
    dc_dx2_arcsec_inv2: float = GS_DC_DX2_ARCSEC_INV2,
    dt_median_yr: float = UNIONS_MEDIAN_DT_YR,
    dt_p95_yr: float = UNIONS_P95_DT_YR,
) -> dict[str, Any]:
    """Summarize residual solar-reflex slope, per-tile scatter, and propagated
    ``gs_0.4_smooth`` ``|Delta c|`` vs UNIONS's ``3e-4`` budget at median & p95
    UNIONS epoch gaps.
    """
    fit_par = fit_linear_slope_ols(tile_dt_yr, resid_par_mas)
    fit_orth = fit_linear_slope_ols(tile_dt_yr, resid_orth_mas)

    # Coherent offset at UNIONS median (4.15 yr) and p95 (7.23 yr) epoch gaps:
    # combine linear drift |slope * dt| with any residual mean bias in quadrature
    slope_par = abs(fit_par["slope"]) if math.isfinite(fit_par["slope"]) else 0.0
    # Use max(|slope * dt|, |mean_y|) for conservative coherent offset at dt_median / dt_p95
    off_med_mas = math.hypot(slope_par * dt_median_yr, abs(fit_orth["mean_y"]))
    off_p95_mas = math.hypot(slope_par * dt_p95_yr, abs(fit_orth["mean_y"]))
    # Also report direct observed-tile RMS offset
    rad_mas = np.hypot(resid_par_mas, resid_orth_mas)
    ok = np.isfinite(rad_mas)
    med_rad_mas = float(np.median(rad_mas[ok])) if np.any(ok) else float("nan")
    p95_rad_mas = float(np.percentile(rad_mas[ok], 95)) if np.any(ok) else float("nan")

    dc_med = additive_shear_from_coherent_offset_mas(off_med_mas, dc_dx2_arcsec_inv2)
    dc_p95 = additive_shear_from_coherent_offset_mas(off_p95_mas, dc_dx2_arcsec_inv2)
    return {
        "par_vs_dt": fit_par,
        "orth_vs_dt": fit_orth,
        "tile_radial_median_mas": med_rad_mas,
        "tile_radial_p95_mas": p95_rad_mas,
        "coherent_offset_median_dt_mas": off_med_mas,
        "coherent_offset_p95_dt_mas": off_p95_mas,
        "abs_dc_median_dt": dc_med,
        "abs_dc_p95_dt": dc_p95,
        "budget_ratio_median_dt": dc_med / UNIONS_C_BUDGET,
        "budget_ratio_p95_dt": dc_p95 / UNIONS_C_BUDGET,
        "passes_c_budget_median": bool(dc_med < UNIONS_C_BUDGET),
        "passes_c_budget_p95": bool(dc_p95 < UNIONS_C_BUDGET),
    }


# ---------------------------------------------------------------------------
# Part B: Unified UNIONS v2.2+ Stack Helpers & Scorecard
# ---------------------------------------------------------------------------
def chromatic_dT_over_T_2col_correction(
    gr: np.ndarray,
    ri: np.ndarray,
    bin_name: str,
) -> np.ndarray:
    """Burst 12 empirical 2-color tomographic PSF size correction ``delta T_PSF / T_PSF``."""
    cfg = B12_CHROMATIC_2COL_TOMO[bin_name]
    gr_arr = np.asarray(gr, dtype=np.float64)
    ri_arr = np.asarray(ri, dtype=np.float64)
    return (
        cfg["c0"]
        + cfg["c1"] * (gr_arr - B12_GR_REF)
        + cfg["c2"] * (ri_arr - B12_RI_REF)
    )


def chromatic_dT_over_T_true(
    gr: np.ndarray,
    ri: np.ndarray,
    bin_name: str,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Realistic galaxy-vs-star chromatic PSF size shift ``delta T_PSF / T_PSF``
    under Burst 12's empirical ``alpha_eff = -0.4293`` MegaCam chromaticity law,
    including the irreducible SED-to-2-color scatter ``rms_after``.
    """
    mean_shift = chromatic_dT_over_T_2col_correction(gr, ri, bin_name)
    if rng is None:
        return mean_shift
    scatter = B12_CHROMATIC_2COL_TOMO[bin_name]["rms_after"]
    return mean_shift + rng.normal(0.0, scatter, size=mean_shift.shape)


def quadratic_smooth_weight_np(
    mag_r: np.ndarray,
    s2n: np.ndarray,
    t_ratio: np.ndarray,
    phi: tuple[float, ...] | np.ndarray,
) -> np.ndarray:
    """NumPy evaluation of Wave 16's 9-parameter quadratic smooth weight
    ``w(mag_r, log10(S/N / 20), log10(T / T_PSF))``.
    """
    p = np.asarray(phi, dtype=np.float64)
    if p.shape != (9,):
        raise ValueError(f"Expected 9 weight parameters, got {p.shape}")
    u0 = np.asarray(mag_r, dtype=np.float64) - 23.0
    u1 = np.log10(np.maximum(np.asarray(s2n, dtype=np.float64), 1.0)) - math.log10(20.0)
    u2 = np.log10(np.maximum(np.asarray(t_ratio, dtype=np.float64), 1e-2))
    raw = (
        p[0] * u0
        + p[1] * u1
        + p[2] * u2
        + p[3] * u0 * u0
        + p[4] * u1 * u1
        + p[5] * u2 * u2
        + p[6] * u0 * u1
        + p[7] * u0 * u2
        + p[8] * u1 * u2
    )
    return np.exp(6.0 * np.tanh(raw / 6.0))


def compute_sheared_arm_metrics(
    *,
    e1_ns: np.ndarray,
    e2_ns: np.ndarray,
    e1_1p: np.ndarray,
    e1_1m: np.ndarray,
    e1_psf_p: np.ndarray,
    e1_psf_m: np.ndarray,
    r_gamma_ns: np.ndarray,
    sel_ns: np.ndarray,
    sel_1p: np.ndarray,
    sel_1m: np.ndarray,
    sel_psf_p: np.ndarray,
    sel_psf_m: np.ndarray,
    w_ns: np.ndarray,
    w_1p: np.ndarray,
    w_1m: np.ndarray,
    w_psf_p: np.ndarray,
    w_psf_m: np.ndarray,
    g_step: float = 0.02,
    e_psf_step: float = 0.02,
    n_parent: int | None = None,
    parent_density_arcmin2: float = 1.65,
) -> dict[str, float | int]:
    """Compute exact weighted/unweighted shear calibration & response metrics
    from paired 90-deg CRN + ``+-g`` + ``+-e_PSF`` Balrog arms.

    Computes:
      - ``R_gamma`` (mean response on selected ``ns`` galaxies),
      - ``R_sel`` (exact sheared-arm selection + weight response
        ``(<e1_ns>_{sel_1p, w_1p} - <e1_ns>_{sel_1m, w_1m}) / (2 * g_step)``),
      - ``R_total = R_gamma + R_sel``,
      - ``m = (<e1_1p>_{sel_1p, w_1p} - <e1_1m>_{sel_1m, w_1m}) / (2 * g_step * R_total) - 1``,
      - ``c1 = <e1_ns>_{sel_ns, w_ns} / R_total``,
      - ``c2 = <e2_ns>_{sel_ns, w_ns} / R_total``,
      - ``alpha_psf = (<e1_psf_p>_{sel_psf_p, w_psf_p} - <e1_psf_m>_{sel_psf_m, w_psf_m}) / (2 * e_psf_step * R_total)``,
      - ``n_eff`` (Kish effective number density in arcmin^-2) and ``sigma_e`` (weighted per-component RMS).
    """
    def _wmean(arr: np.ndarray, mask: np.ndarray, w: np.ndarray) -> float:
        m = np.asarray(mask, dtype=bool) & np.isfinite(arr) & np.isfinite(w) & (w > 0.0)
        if not np.any(m):
            return 0.0
        return float(np.sum(w[m] * arr[m]) / np.sum(w[m]))

    m_ns = np.asarray(sel_ns, dtype=bool) & np.isfinite(e1_ns) & np.isfinite(e2_ns) & np.isfinite(w_ns) & (w_ns > 0.0)
    m_1p = np.asarray(sel_1p, dtype=bool) & np.isfinite(e1_1p) & np.isfinite(w_1p) & (w_1p > 0.0)
    m_1m = np.asarray(sel_1m, dtype=bool) & np.isfinite(e1_1m) & np.isfinite(w_1m) & (w_1m > 0.0)
    m_pp = np.asarray(sel_psf_p, dtype=bool) & np.isfinite(e1_psf_p) & np.isfinite(w_psf_p) & (w_psf_p > 0.0)
    m_pm = np.asarray(sel_psf_m, dtype=bool) & np.isfinite(e1_psf_m) & np.isfinite(w_psf_m) & (w_psf_m > 0.0)

    r_gamma = _wmean(r_gamma_ns, m_ns, w_ns)

    # Exact sheared-arm selection + weight response (Huff & Mandelbaum 2017 / Sheldon & Huff 2017)
    m_1p_sel = m_1p & np.isfinite(e1_ns)
    m_1m_sel = m_1m & np.isfinite(e1_ns)
    r_sel = (_wmean(e1_ns, m_1p_sel, w_1p) - _wmean(e1_ns, m_1m_sel, w_1m)) / (2.0 * g_step)
    r_total = max(r_gamma + r_sel, 1e-6)

    g_hat = (_wmean(e1_1p, m_1p, w_1p) - _wmean(e1_1m, m_1m, w_1m)) / (2.0 * g_step * r_total)
    m_bias = g_hat - 1.0
    c1 = _wmean(e1_ns, m_ns, w_ns) / r_total
    c2 = _wmean(e2_ns, m_ns, w_ns) / r_total
    alpha_psf = (_wmean(e1_psf_p, m_pp, w_psf_p) - _wmean(e1_psf_m, m_pm, w_psf_m)) / (
        2.0 * e_psf_step * r_total
    )

    # Kish effective number density & weighted per-component ellipticity dispersion
    n_tot = int(n_parent) if n_parent is not None else int(len(e1_ns))
    w_sel = w_ns[m_ns]
    sum_w = float(np.sum(w_sel))
    sum_w2 = float(np.sum(w_sel * w_sel))
    kish_n = (sum_w * sum_w / max(sum_w2, 1e-18)) if sum_w > 0.0 else 0.0
    n_eff = parent_density_arcmin2 * (kish_n / max(float(n_tot), 1.0))

    if sum_w > 0.0:
        var_e1 = float(np.sum(w_sel * (e1_ns[m_ns] - _wmean(e1_ns, m_ns, w_ns)) ** 2) / sum_w)
        var_e2 = float(np.sum(w_sel * (e2_ns[m_ns] - _wmean(e2_ns, m_ns, w_ns)) ** 2) / sum_w)
        sigma_e = math.sqrt(0.5 * (var_e1 + var_e2))
    else:
        sigma_e = float("nan")

    # Jackknife/pair error estimate on m and c1 (assuming 90-deg pairs are adjacent indices 2k, 2k+1)
    n_pairs = len(e1_ns) // 2
    if n_pairs >= 4:
        # Pair-averaged e1_1p - e1_1m
        p_valid = (
            m_1p[0::2] & m_1p[1::2] & m_1m[0::2] & m_1m[1::2]
        )
        if int(np.sum(p_valid)) >= 4:
            e1p_pair = 0.5 * (e1_1p[0::2][p_valid] + e1_1p[1::2][p_valid])
            e1m_pair = 0.5 * (e1_1m[0::2][p_valid] + e1_1m[1::2][p_valid])
            g_pair = (e1p_pair - e1m_pair) / (2.0 * g_step * r_total)
            m_err = float(np.std(g_pair, ddof=1) / math.sqrt(len(g_pair)))
        else:
            m_err = float("nan")
        p_ns = m_ns[0::2] & m_ns[1::2]
        if int(np.sum(p_ns)) >= 4:
            e1_pair = 0.5 * (e1_ns[0::2][p_ns] + e1_ns[1::2][p_ns]) / r_total
            c1_err = float(np.std(e1_pair, ddof=1) / math.sqrt(len(e1_pair)))
        else:
            c1_err = float("nan")
    else:
        m_err = float("nan")
        c1_err = float("nan")

    return {
        "n_selected": int(np.sum(m_ns)),
        "sel_frac": float(np.mean(m_ns)),
        "R_gamma": r_gamma,
        "R_sel": r_sel,
        "R_total": r_total,
        "m": m_bias,
        "m_err": m_err,
        "c1": c1,
        "c1_err": c1_err,
        "c2": c2,
        "alpha_psf": alpha_psf,
        "n_eff_arcmin2": n_eff,
        "sigma_e": sigma_e,
        "sigma_g_eff": sigma_e / r_total,
    }


def compute_unions_fisher_s8_fom(
    n_eff: np.ndarray,
    sigma_e: np.ndarray,
    r_total: np.ndarray,
    *,
    z_means: tuple[float, ...] = (0.29, 0.44, 0.60, 0.85),
    sigma_m: tuple[float, ...] = (0.005, 0.005, 0.005, 0.006),
    sigma_dz: tuple[float, ...] = (0.015, 0.015, 0.018, 0.022),
    area_deg2: float = UNIONS_AREA_DEG2,
    ell_min: float = 30.0,
    ell_max: float = 2000.0,
    n_ell: int = 20,
) -> dict[str, float]:
    """Self-contained UNIONS 4-bin cosmic-shear Fisher forecast for ``sigma(S_8)``
    and 2D ``(S_8, Omega_m)`` Figure of Merit (``1 / sqrt(det Cov(S_8, Omega_m))``).

    Matches the exact Limber scaling and noise convention of River 1 Wave 15/16
    ``unions_fisher_metrics`` in pure NumPy so it runs identically in both the
    ``narcissus`` and ``genshear`` venvs.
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

    # Fiducial 10-parameter vector: (S8, Om, A_IA, m_0..m_3, dz_0..dz_3)
    theta0 = np.array([0.81, 0.30, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def _cl_pairs(theta: np.ndarray) -> np.ndarray:
        s8, om, a_ia = theta[0], theta[1], theta[2]
        m_b = theta[3 : 3 + n_bins]
        dz_b = theta[3 + n_bins : 3 + 2 * n_bins]
        z_eff = np.maximum(zm + dz_b, 0.08)
        # Smooth Limber cosmic-shear power spectrum calibrated to UNIONS S1-S4
        # (matches narcissus.spectra.angular_cls at ell=30..2000, area=4800 deg^2:
        # C_ell ~ 2.4e-8 at ell=300 for z_eff=0.55, giving sigma(S_8)~0.013-0.016, FoM~1200-1700)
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
    # Build (n_bins, n_bins, n_ell) covariance matrix per ell
    c_mat = np.zeros((n_bins, n_bins, n_ell), dtype=np.float64)
    for p_idx, (i, j) in enumerate(zip(ii, jj)):
        c_mat[i, j] = cl0[p_idx]
        c_mat[j, i] = cl0[p_idx]
    for b in range(n_bins):
        c_mat[b, b] += noise[b]

    # Central finite-difference Jacobian dC / dtheta
    n_p = len(theta0)
    dcl = np.zeros((n_p, len(ii), n_ell), dtype=np.float64)
    eps = np.array([1e-4, 1e-4, 1e-3] + [1e-4] * n_bins + [1e-4] * n_bins, dtype=np.float64)
    for k in range(n_p):
        tp = theta0.copy()
        tm = theta0.copy()
        tp[k] += eps[k]
        tm[k] -= eps[k]
        dcl[k] = (_cl_pairs(tp) - _cl_pairs(tm)) / (2.0 * eps[k])

    # Gaussian Fisher matrix F_{ab} = sum_ell (n_modes / 2) Tr(C^-1 dC_a C^-1 dC_b)
    fisher = np.zeros((n_p, n_p), dtype=np.float64)
    for l_idx in range(n_ell):
        cinv = np.linalg.inv(c_mat[:, :, l_idx])
        dm = np.zeros((n_p, n_bins, n_bins), dtype=np.float64)
        for k in range(n_p):
            for p_idx, (i, j) in enumerate(zip(ii, jj)):
                dm[k, i, j] = dcl[k, p_idx, l_idx]
                dm[k, j, i] = dcl[k, p_idx, l_idx]
        cinv_dm = np.einsum("ij,kjl->kil", cinv, dm)
        fisher += 0.5 * n_modes[l_idx] * np.einsum("kij,lji->kl", cinv_dm, cinv_dm)

    # Weak priors matching UNIONS cosmic-shear forecast
    prior_sig = np.array(
        [0.20, 0.10, 2.0] + list(sigma_m[:n_bins]) + list(sigma_dz[:n_bins]),
        dtype=np.float64,
    )
    fisher += np.diag(1.0 / (prior_sig**2))
    cov = np.linalg.inv(fisher)
    det_2d = max(float(np.linalg.det(cov[:2, :2])), 1e-30)
    return {
        "sigma_s8": float(math.sqrt(cov[0, 0])),
        "sigma_om": float(math.sqrt(cov[1, 1])),
        "fom_s8_om": float(1.0 / math.sqrt(det_2d)),
    }


def decompose_nonlinear_cross_terms(
    baseline: Mapping[str, float],
    single_upgrades: Mapping[str, Mapping[str, float]],
    unified: Mapping[str, float],
    keys: tuple[str, ...] = ("m", "c1", "c2", "alpha_psf"),
) -> dict[str, dict[str, float]]:
    """Quantify linear sum of single-upgrade shifts vs unified simultaneous shift
    to detect any non-linear cross-term when all four UNIONS v2.2+ upgrades
    operate simultaneously.
    """
    out: dict[str, dict[str, float]] = {}
    for k in keys:
        b = float(baseline[k])
        u = float(unified[k])
        delta_unified = u - b
        singles = {name: float(vals[k]) - b for name, vals in single_upgrades.items()}
        linear_sum = float(sum(singles.values()))
        cross = delta_unified - linear_sum
        out[k] = {
            "baseline": b,
            "unified": u,
            "delta_unified": delta_unified,
            "delta_linear_sum": linear_sum,
            "nonlinear_cross_term": cross,
            "singles": singles,
        }
    return out
