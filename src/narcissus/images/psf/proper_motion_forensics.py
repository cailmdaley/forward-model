"""Proper-motion coadd smearing, solar-reflex PSF anisotropy, and Euclid DR1 epoch-mismatch forensics.

100% additive forensics module for UNIONS CFIS MegaCam r-band multi-epoch coadds
(9-year baseline, 2017--2025) and Euclid DR1 Wide North VIS registration
(River 1 Wave 12 Recipe B).

Strictly operates on:
  - exposure metadata & single-exposure PSF star catalogs,
  - Euclid DR1 Wide North VIS pure stars and static galaxy positions (zero real UNIONS
    galaxy shear, zero Euclid Q1),
  - pure synthetic GalSim 5-exposure dithered coadd mocks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import galsim
import numpy as np

MEGACAM_PIX_SCALE: float = 0.187  # arcsec / pixel
MEGACAM_FOV_RA_DEG: float = 0.96  # active focal plane width (~deg)
MEGACAM_FOV_DEC_DEG: float = 1.00  # active focal plane height (~deg)

EUCLID_DR1_EPOCH_YR: float = 2024.5  # Mean Euclid DR1 Wide North VIS epoch
MJD_J2000: float = 51544.5  # 2000-01-01.5 TT
DAYS_PER_JULIAN_YEAR: float = 365.25

MAUNAKEA_DCR_SLOPE_MAS: float = -18.0  # mas / (mag * tan z), Burst 24 & Wave 12
MEGACAM_PSF_MEDIAN_GR: float = 1.26  # Burst 11 median (g - r) of MegaCam PSF stars

# UNIONS v2.2+ shear systematic budgets
UNIONS_DM_BUDGET: float = 0.003  # 0.30% multiplicative bias
UNIONS_DC_BUDGET: float = 3.0e-4  # 3e-4 additive bias
UNIONS_DXIP_BUDGET: float = 0.01  # 1% of fiducial cosmic shear xi_+

# Exact Hipparcos / IAU J2000 ICRS -> Galactic rotation matrix (rows: Gal x, y, z)
# North Galactic Pole: (alpha_G, delta_G) = (192.85948 deg, +27.12825 deg), l_NCP = 122.93192 deg
_R_ICRS_TO_GAL = np.array(
    [
        [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
        [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
        [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669],
    ],
    dtype=np.float64,
)

# Galactic solar motion vectors (U toward GC, V toward l=90, W toward NGP) in km/s:
# Thin-disk LSR (Schoenrich, Binney & Dehnen 2010): (11.1, 12.24, 7.25)
SOLAR_APEX_THIN_DISK_GAL = np.array([11.1, 12.24, 7.25], dtype=np.float64)
# Thick-disk / halo-lag effective apex for faint high-|b| M-dwarfs (asymmetric drift ~45 km/s)
SOLAR_APEX_THICK_DISK_GAL = np.array([11.1, 57.24, 7.25], dtype=np.float64)
# Pure Galactic rotation (halo lag) apex toward l=90, b=0
SOLAR_APEX_HALO_GAL = np.array([0.0, 220.0, 0.0], dtype=np.float64)


def mjd_to_julian_year(mjd: np.ndarray | float) -> np.ndarray | float:
    """Convert Modified Julian Date to Julian year (e.g. 2020.5)."""
    return 2000.0 + (np.asarray(mjd, dtype=np.float64) - MJD_J2000) / DAYS_PER_JULIAN_YEAR


def radec_to_unit_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    """Convert ICRS (RA, Dec) in degrees to shape (N, 3) unit Cartesian vectors."""
    ra = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))
    cd = np.cos(dec)
    return np.column_stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)])


def icrs_to_galactic_lb(ra_deg: np.ndarray, dec_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert ICRS (RA, Dec) in degrees to Galactic (l, b) in degrees."""
    xyz_icrs = radec_to_unit_xyz(ra_deg, dec_deg)
    xyz_gal = xyz_icrs @ _R_ICRS_TO_GAL.T
    l_deg = np.rad2deg(np.arctan2(xyz_gal[:, 1], xyz_gal[:, 0])) % 360.0
    b_deg = np.rad2deg(np.arcsin(np.clip(xyz_gal[:, 2], -1.0, 1.0)))
    return l_deg, b_deg


def equatorial_tangent_basis(ra_deg: np.ndarray, dec_deg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return local East (e_alpha*) and North (e_delta) unit tangent vectors in ICRS.

    Both have shape (N, 3).
    """
    ra = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))
    sr, cr = np.sin(ra), np.cos(ra)
    sd, cd = np.sin(dec), np.cos(dec)
    e_ra = np.column_stack([-sr, cr, np.zeros_like(ra)])
    e_dec = np.column_stack([-sd * cr, -sd * sr, cd])
    return e_ra, e_dec


def solar_antapex_tangent_projection(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    *,
    v_apex_gal: np.ndarray = SOLAR_APEX_THICK_DISK_GAL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project the Galactic solar antapex direction onto the local (e_alpha*, e_delta) plane.

    Stars stream reflexively toward the antapex (-v_apex). For an apex velocity vector
    ``v_apex_gal`` in Galactic (U, V, W), returns:
      - ``p_ra``: East component of the projected antapex vector (magnitude <= 1)
      - ``p_dec``: North component of the projected antapex vector (magnitude <= 1)
      - ``sin_lambda``: ``sqrt(p_ra^2 + p_dec^2)`` (angular-distance projection factor)
      - ``pa_antapex_rad``: position angle ``atan2(p_dec, p_ra)`` in the (East, North) plane
    """
    v_gal = np.asarray(v_apex_gal, dtype=np.float64)
    v_norm = float(np.linalg.norm(v_gal))
    if v_norm <= 0.0:
        raise ValueError("v_apex_gal must be non-zero")
    antapex_gal_hat = -v_gal / v_norm
    antapex_icrs_hat = _R_ICRS_TO_GAL.T @ antapex_gal_hat

    e_ra, e_dec = equatorial_tangent_basis(ra_deg, dec_deg)
    p_ra = e_ra @ antapex_icrs_hat
    p_dec = e_dec @ antapex_icrs_hat
    sin_lam = np.hypot(p_ra, p_dec)
    pa_rad = np.arctan2(p_dec, p_ra)
    return p_ra, p_dec, sin_lam, pa_rad


def dcr_displacement_arcsec(
    gr_color: np.ndarray,
    tan_z: np.ndarray,
    par_q_rad: np.ndarray,
    *,
    slope_mas_per_mag_tanz: float = MAUNAKEA_DCR_SLOPE_MAS,
    ref_color: float = MEGACAM_PSF_MEDIAN_GR,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Maunakea differential chromatic refraction (DCR) shift in (RA*, Dec) arcsec.

    Blue stars (g-r < ref_color) refract more toward zenith than red stars.
    Positive ``d_zenith`` points toward zenith (East component ``sin(q)``, North ``cos(q)``).
    With ``slope_mas_per_mag_tanz = -18.0``, a redder star has negative zenith shift.
    """
    gr = np.asarray(gr_color, dtype=np.float64)
    tz = np.asarray(tan_z, dtype=np.float64)
    q = np.asarray(par_q_rad, dtype=np.float64)
    d_zen_arcsec = (slope_mas_per_mag_tanz * 1.0e-3) * (gr - ref_color) * tz
    d_ra = d_zen_arcsec * np.sin(q)
    d_dec = d_zen_arcsec * np.cos(q)
    return d_ra, d_dec


def fit_proper_motion_dipole_3d(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    mu_ra: np.ndarray,
    mu_dec: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    jk_ids: np.ndarray | None = None,
    v_apex_gal: np.ndarray = SOLAR_APEX_THICK_DISK_GAL,
) -> dict[str, Any]:
    """Fit a 3D Galactic proper-motion dipole and measure antapex-parallel vs orthogonal null.

    Model:
      ``mu_ra  = e_ra . d_icrs``
      ``mu_dec = e_dec . d_icrs``
    where ``d_icrs`` (mas/yr) is the 3D antapex streaming vector in ICRS, rotated to Galactic
    ``(d_U, d_V, d_W)`` (expecting ``d_U < 0, d_V < 0, d_W < 0`` for solar reflex).
    """
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    mra = np.asarray(mu_ra, dtype=np.float64)
    mdec = np.asarray(mu_dec, dtype=np.float64)
    ok = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(mra) & np.isfinite(mdec)
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        ok &= np.isfinite(w) & (w > 0.0)
        w = w[ok]
    else:
        w = np.ones(int(np.sum(ok)), dtype=np.float64)

    ra, dec, mra, mdec = ra[ok], dec[ok], mra[ok], mdec[ok]
    n = len(ra)
    if n < 10:
        return {"n": n, "valid": False}

    e_ra, e_dec = equatorial_tangent_basis(ra, dec)
    p_ra, p_dec, sin_lam, _ = solar_antapex_tangent_projection(ra, dec, v_apex_gal=v_apex_gal)
    good_p = sin_lam > 1.0e-3
    u_ra = np.where(good_p, p_ra / np.maximum(sin_lam, 1.0e-6), 0.0)
    u_dec = np.where(good_p, p_dec / np.maximum(sin_lam, 1.0e-6), 0.0)

    # Parallel (antapex) and orthogonal (null) projections
    mu_par = mra * u_ra + mdec * u_dec
    mu_orth = -mra * u_dec + mdec * u_ra

    def _solve(mask: np.ndarray) -> tuple[float, float, float, np.ndarray]:
        wm = w[mask]
        sw = float(np.sum(wm))
        mp = float(np.sum(wm * mu_par[mask]) / sw)
        mo = float(np.sum(wm * mu_orth[mask]) / sw)
        # Dipole amplitude from weighted regression mu_par = A * sin_lambda
        sl = sin_lam[mask]
        amp_reg = float(np.sum(wm * sl * mu_par[mask]) / max(float(np.sum(wm * sl * sl)), 1.0e-12))

        # 3D linear least squares: minimize sum_i w_i [ (e_ra_i . d - mra_i)^2 + (e_dec_i . d - mdec_i)^2 ]
        er_m = e_ra[mask]
        ed_m = e_dec[mask]
        A = (er_m.T * wm) @ er_m + (ed_m.T * wm) @ ed_m
        b = (er_m.T * wm) @ mra[mask] + (ed_m.T * wm) @ mdec[mask]
        d_icrs = np.linalg.solve(A + 1.0e-12 * np.eye(3), b)
        return mp, mo, amp_reg, d_icrs

    all_mask = np.ones(n, dtype=bool)
    mp_all, mo_all, amp_all, d_icrs_all = _solve(all_mask)
    d_gal_all = _R_ICRS_TO_GAL @ d_icrs_all
    d_norm = float(np.linalg.norm(d_gal_all))
    l_fit = float(np.rad2deg(np.arctan2(d_gal_all[1], d_gal_all[0])) % 360.0)
    b_fit = float(np.rad2deg(np.arcsin(np.clip(d_gal_all[2] / max(d_norm, 1.0e-12), -1.0, 1.0))))

    ant_ref = -np.asarray(v_apex_gal, dtype=np.float64)
    ant_ref /= np.linalg.norm(ant_ref)
    cos_ang = float(np.clip(np.dot(d_gal_all / max(d_norm, 1.0e-12), ant_ref), -1.0, 1.0))
    angle_to_antapex_deg = float(np.rad2deg(np.arccos(cos_ang)))

    # Jackknife errors if jk_ids provided, else standard error of the mean
    if jk_ids is not None:
        jk = np.asarray(jk_ids)[ok]
        u_jk = np.unique(jk)
        if len(u_jk) >= 4:
            mp_j, mo_j, amp_j, dg_j = [], [], [], []
            for j in u_jk:
                m_j = jk != j
                if np.sum(m_j) >= 10:
                    mp1, mo1, a1, di1 = _solve(m_j)
                    mp_j.append(mp1)
                    mo_j.append(mo1)
                    amp_j.append(a1)
                    dg_j.append(_R_ICRS_TO_GAL @ di1)
            nj = len(mp_j)
            fac = (nj - 1.0) / float(nj)
            err_par = float(np.sqrt(fac * np.sum((np.array(mp_j) - np.mean(mp_j)) ** 2)))
            err_orth = float(np.sqrt(fac * np.sum((np.array(mo_j) - np.mean(mo_j)) ** 2)))
            err_amp = float(np.sqrt(fac * np.sum((np.array(amp_j) - np.mean(amp_j)) ** 2)))
            dg_arr = np.asarray(dg_j)
            err_d_gal = np.sqrt(fac * np.sum((dg_arr - np.mean(dg_arr, axis=0)) ** 2, axis=0))
        else:
            err_par = float(np.std(mu_par) / np.sqrt(n))
            err_orth = float(np.std(mu_orth) / np.sqrt(n))
            err_amp = err_par / max(float(np.mean(sin_lam)), 0.1)
            err_d_gal = np.full(3, err_amp, dtype=np.float64)
    else:
        err_par = float(np.std(mu_par) / np.sqrt(n))
        err_orth = float(np.std(mu_orth) / np.sqrt(n))
        err_amp = err_par / max(float(np.mean(sin_lam)), 0.1)
        err_d_gal = np.full(3, err_amp, dtype=np.float64)

    return {
        "valid": True,
        "n": int(n),
        "mu_par_mas_yr": mp_all,
        "mu_par_err_mas_yr": err_par,
        "mu_par_snr": float(mp_all / max(err_par, 1.0e-12)),
        "mu_orth_mas_yr": mo_all,
        "mu_orth_err_mas_yr": err_orth,
        "mu_orth_snr": float(mo_all / max(err_orth, 1.0e-12)),
        "dipole_amp_mas_yr": amp_all,
        "dipole_amp_err_mas_yr": err_amp,
        "dipole_gal_uvw_mas_yr": d_gal_all.tolist(),
        "dipole_gal_uvw_err_mas_yr": err_d_gal.tolist(),
        "dipole_norm_mas_yr": d_norm,
        "dipole_l_deg": l_fit,
        "dipole_b_deg": b_fit,
        "angle_to_ref_antapex_deg": angle_to_antapex_deg,
        "mean_sin_lambda": float(np.mean(sin_lam)),
        "rms_mu_total_mas_yr": float(np.sqrt(np.mean(mra**2 + mdec**2))),
        "median_mu_mas_yr": float(np.median(np.hypot(mra, mdec))),
    }


def compute_multiepoch_baseline_map(
    ra0_deg: np.ndarray,
    dec0_deg: np.ndarray,
    mjd: np.ndarray,
    *,
    nside: int = 128,
    fov_ra_deg: float = MEGACAM_FOV_RA_DEG,
    fov_dec_deg: float = MEGACAM_FOV_DEC_DEG,
    euclid_epoch_yr: float = EUCLID_DR1_EPOCH_YR,
) -> dict[str, Any]:
    """Project UNIONS MegaCam exposures onto a HEALPix grid and compute baseline statistics.

    For every covered HEALPix pixel computes:
      - ``n_exp``: overlapping exposure count
      - ``dt_span_yr``: ``t_max - t_min`` (yr)
      - ``sigma_t_yr``: ``sqrt(Var(t_i))`` (yr, directly setting ``delta T_PM = mu^2 sigma_t^2``)
      - ``t_mean_yr``: mean exposure epoch (Julian year)
      - ``abs_dt_euclid_yr``: ``|t_mean_yr - euclid_epoch_yr|`` (yr)
      - ``dt_euclid_signed_yr``: ``euclid_epoch_yr - t_mean_yr`` (yr)
    """
    import healpy as hp

    ra0 = np.asarray(ra0_deg, dtype=np.float64)
    dec0 = np.asarray(dec0_deg, dtype=np.float64)
    t_yr = np.asarray(mjd_to_julian_year(mjd), dtype=np.float64)
    ok = np.isfinite(ra0) & np.isfinite(dec0) & np.isfinite(t_yr)
    ra0, dec0, t_yr = ra0[ok], dec0[ok], t_yr[ok]

    npix = hp.nside2npix(nside)
    pix_area_deg2 = float(hp.nside2pixarea(nside, degrees=True))

    n_exp = np.zeros(npix, dtype=np.int32)
    sum_t = np.zeros(npix, dtype=np.float64)
    sum_t2 = np.zeros(npix, dtype=np.float64)
    t_min = np.full(npix, np.inf, dtype=np.float64)
    t_max = np.full(npix, -np.inf, dtype=np.float64)

    # Query disk of half-diagonal radius, then apply exact rectangular MegaCam FOV box
    half_ra = 0.5 * fov_ra_deg
    half_dec = 0.5 * fov_dec_deg
    radius_rad = np.deg2rad(np.hypot(half_ra, half_dec) + 0.05)

    # Precompute pixel centers lazily? No, hp.pix2ang on queried indices is very fast
    xyz_exp = radec_to_unit_xyz(ra0, dec0)
    for i in range(len(ra0)):
        pix = hp.query_disc(nside, xyz_exp[i], radius_rad, inclusive=True)
        if len(pix) == 0:
            continue
        theta_p, phi_p = hp.pix2ang(nside, pix)
        p_ra = np.rad2deg(phi_p)
        p_dec = 90.0 - np.rad2deg(theta_p)
        d_dec = p_dec - dec0[i]
        d_ra = ((p_ra - ra0[i] + 180.0) % 360.0 - 180.0) * np.cos(np.deg2rad(dec0[i]))
        inside = (np.abs(d_ra) <= half_ra) & (np.abs(d_dec) <= half_dec)
        pix_in = pix[inside]
        if len(pix_in) == 0:
            continue
        ti = t_yr[i]
        n_exp[pix_in] += 1
        sum_t[pix_in] += ti
        sum_t2[pix_in] += ti * ti
        t_min[pix_in] = np.minimum(t_min[pix_in], ti)
        t_max[pix_in] = np.maximum(t_max[pix_in], ti)

    cov = n_exp > 0
    pix_cov = np.flatnonzero(cov)
    n_c = n_exp[pix_cov]
    t_mean = sum_t[pix_cov] / n_c
    var_t = np.maximum(sum_t2[pix_cov] / n_c - t_mean * t_mean, 0.0)
    sigma_t = np.sqrt(var_t)
    dt_span = t_max[pix_cov] - t_min[pix_cov]
    dt_euclid_signed = euclid_epoch_yr - t_mean
    abs_dt_euclid = np.abs(dt_euclid_signed)

    theta_c, phi_c = hp.pix2ang(nside, pix_cov)
    ra_c = np.rad2deg(phi_c)
    dec_c = 90.0 - np.rad2deg(theta_c)
    gal_l, gal_b = icrs_to_galactic_lb(ra_c, dec_c)

    def _pcts(arr: np.ndarray) -> dict[str, float]:
        qs = [10, 25, 50, 75, 90, 95, 99]
        vals = np.percentile(arr, qs)
        out = {f"p{q}": float(v) for q, v in zip(qs, vals)}
        out["mean"] = float(np.mean(arr))
        out["max"] = float(np.max(arr))
        return out

    # Multi-exposure pixels (n_exp >= 2) are where coadd smearing operates
    m2 = n_c >= 2
    area_total_deg2 = float(len(pix_cov) * pix_area_deg2)
    area_multi_deg2 = float(np.sum(m2) * pix_area_deg2)

    return {
        "nside": int(nside),
        "pix_area_deg2": pix_area_deg2,
        "n_exposures_input": int(len(ra0)),
        "t_min_survey_yr": float(np.min(t_yr)),
        "t_max_survey_yr": float(np.max(t_yr)),
        "area_covered_deg2": area_total_deg2,
        "area_multi_exp_deg2": area_multi_deg2,
        "summary": {
            "n_exp": _pcts(n_c.astype(np.float64)),
            "dt_span_yr_all": _pcts(dt_span),
            "dt_span_yr_multi": _pcts(dt_span[m2]) if np.any(m2) else {},
            "sigma_t_yr_all": _pcts(sigma_t),
            "sigma_t_yr_multi": _pcts(sigma_t[m2]) if np.any(m2) else {},
            "t_mean_yr": _pcts(t_mean),
            "abs_dt_euclid_yr": _pcts(abs_dt_euclid),
            "dt_euclid_signed_yr": _pcts(dt_euclid_signed),
            "frac_dt_span_ge_1yr": float(np.mean(dt_span >= 1.0)),
            "frac_dt_span_ge_2yr": float(np.mean(dt_span >= 2.0)),
            "frac_dt_span_ge_3yr": float(np.mean(dt_span >= 3.0)),
            "frac_dt_span_ge_5yr": float(np.mean(dt_span >= 5.0)),
            "frac_single_night_span_lt_0p05yr": float(np.mean(dt_span < 0.05)),
            "frac_abs_dt_euclid_ge_3yr": float(np.mean(abs_dt_euclid >= 3.0)),
            "frac_abs_dt_euclid_ge_5yr": float(np.mean(abs_dt_euclid >= 5.0)),
        },
        "arrays": {
            "pix": pix_cov,
            "ra_deg": ra_c,
            "dec_deg": dec_c,
            "gal_l_deg": gal_l,
            "gal_b_deg": gal_b,
            "n_exp": n_c,
            "dt_span_yr": dt_span,
            "sigma_t_yr": sigma_t,
            "t_mean_yr": t_mean,
            "dt_euclid_signed_yr": dt_euclid_signed,
            "abs_dt_euclid_yr": abs_dt_euclid,
        },
    }


def compute_pm_coadd_smearing_moments(
    mu_ra_mas_yr: np.ndarray,
    mu_dec_mas_yr: np.ndarray,
    sigma_t_yr: np.ndarray | float,
    *,
    t_psf_arcsec2: float = 0.167,
) -> dict[str, np.ndarray]:
    """Compute exact unweighted second-moment coadd PSF smearing from stellar proper motion.

    For linear proper motion ``(mu_ra, mu_dec)`` over exposure epoch std ``sigma_t_yr``,
    the added rank-1 second-moment tensor is:
      ``delta I_xx = (mu_ra * sigma_t)^2``
      ``delta I_yy = (mu_dec * sigma_t)^2``
      ``delta I_xy = (mu_ra * mu_dec) * sigma_t^2``
    yielding:
      ``delta T_PM / T_PSF = (mu_ra^2 + mu_dec^2) * sigma_t^2 / T_PSF``
      ``delta e1_PM = (mu_ra^2 - mu_dec^2) * sigma_t^2 / T_PSF``
      ``delta e2_PM = (2 * mu_ra * mu_dec) * sigma_t^2 / T_PSF``
    (in distortion-like ``(I_xx - I_yy) / T`` convention; for shear-like ``g = e / 2``
    divide by 2).
    """
    mra = np.asarray(mu_ra_mas_yr, dtype=np.float64) * 1.0e-3  # arcsec/yr
    mdec = np.asarray(mu_dec_mas_yr, dtype=np.float64) * 1.0e-3  # arcsec/yr
    st = np.asarray(sigma_t_yr, dtype=np.float64)
    st2 = st * st

    dt_pm = (mra * mra + mdec * mdec) * st2
    dt_over_t = dt_pm / float(t_psf_arcsec2)
    # Shear/ellipticity in HSM g = (a-b)/(a+b) ~ (Ixx-Iyy)/(2*T) for small perturbations:
    # We report both distortion (delta_e_dist) and HSM-compatible shear-ellipticity (delta_g = 0.5 * delta_e_dist)
    de1_dist = (mra * mra - mdec * mdec) * st2 / float(t_psf_arcsec2)
    de2_dist = (2.0 * mra * mdec) * st2 / float(t_psf_arcsec2)
    dg1 = 0.5 * de1_dist
    dg2 = 0.5 * de2_dist
    return {
        "delta_T_arcsec2": dt_pm,
        "delta_T_over_T": dt_over_t,
        "delta_e1_dist": de1_dist,
        "delta_e2_dist": de2_dist,
        "delta_g1": dg1,
        "delta_g2": dg2,
    }


def _measure_hsm_moments(img: galsim.Image) -> tuple[float, float, float] | None:
    """Measure adaptive Gaussian moments (g1, g2, T_arcsec2) via GalSim HSM."""
    try:
        res = galsim.hsm.FindAdaptiveMom(img, strict=False)
        if res.moments_status != 0 or not np.isfinite(res.moments_sigma):
            return None
        sigma_arcsec = float(res.moments_sigma * img.scale)
        t_arcsec2 = 2.0 * sigma_arcsec * sigma_arcsec
        return float(res.observed_shape.g1), float(res.observed_shape.g2), t_arcsec2
    except Exception:
        return None


def _measure_fixed_centroid_gaussian_moments(
    arr: np.ndarray,
    *,
    pixel_scale: float = MEGACAM_PIX_SCALE,
    sigma_w_arcsec: float = 0.40,
    dx_offset_arcsec: float = 0.0,
    dy_offset_arcsec: float = 0.0,
) -> tuple[float, float, float]:
    """Measure decoupled ``gs_0.4_smooth``-style fixed-centroid Gaussian-weighted moments.

    Evaluates the Gaussian weight window of width ``sigma_w_arcsec`` centered at the
    external (e.g. Euclid DR1 VIS registered) centroid ``(xc + dx_offset, yc + dy_offset)``.
    Returns ``(e1, e2, T_arcsec2)`` in distortion convention ``(Qxx - Qyy) / (Qxx + Qyy)``.
    """
    ny, nx = arr.shape
    yc = 0.5 * (ny - 1) + dy_offset_arcsec / pixel_scale
    xc = 0.5 * (nx - 1) + dx_offset_arcsec / pixel_scale
    y = (np.arange(ny, dtype=np.float64) - yc) * pixel_scale
    x = (np.arange(nx, dtype=np.float64) - xc) * pixel_scale
    xx, yy = np.meshgrid(x, y)
    r2 = xx * xx + yy * yy
    w = np.exp(-0.5 * r2 / (sigma_w_arcsec * sigma_w_arcsec))
    wi = w * arr
    flux = float(np.sum(wi))
    if flux <= 0.0:
        return 0.0, 0.0, 0.0
    qxx = float(np.sum(wi * xx * xx) / flux)
    qyy = float(np.sum(wi * yy * yy) / flux)
    qxy = float(np.sum(wi * xx * yy) / flux)
    t_val = qxx + qyy
    if t_val <= 1.0e-12:
        return 0.0, 0.0, 0.0
    e1 = (qxx - qyy) / t_val
    e2 = (2.0 * qxy) / t_val
    return float(e1), float(e2), float(t_val)


def _measure_metacal_hsm(
    arr: np.ndarray,
    psf_obj: galsim.GSObject,
    *,
    pixel_scale: float = MEGACAM_PIX_SCALE,
    dg: float = 0.01,
    psf_dilate: float = 1.0 + 2.0 * 0.01,
) -> tuple[float, float, float, float] | None:
    """Simplified noiseless/CRN Fourier-reconvolution metacalibration (mcal_0.707-like).

    Returns ``(g1_noshear, g2_noshear, R11, R22)`` using HSM adaptive moments
    (re-centered on the coadd image itself, unlike fixed-centroid decoupled genshear).
    """
    ny, nx = arr.shape
    img = galsim.ImageD(arr.astype(np.float64), scale=pixel_scale)
    interp = galsim.InterpolatedImage(img, x_interpolant="lanczos5", use_true_center=True)
    psf_inv = galsim.Deconvolve(psf_obj)
    psf_reconv = psf_obj.dilate(psf_dilate)

    def _eval(g1_s: float, g2_s: float) -> tuple[float, float] | None:
        obj = galsim.Convolve([interp, psf_inv]).shear(g1=g1_s, g2=g2_s)
        rec = galsim.Convolve([obj, psf_reconv]).drawImage(nx=nx, ny=ny, scale=pixel_scale)
        m = _measure_hsm_moments(rec)
        if m is None:
            return None
        return m[0], m[1]

    m0 = _eval(0.0, 0.0)
    m1p = _eval(dg, 0.0)
    m1m = _eval(-dg, 0.0)
    m2p = _eval(0.0, dg)
    m2m = _eval(0.0, -dg)
    if any(x is None for x in (m0, m1p, m1m, m2p, m2m)):
        return None
    assert m0 is not None and m1p is not None and m1m is not None and m2p is not None and m2m is not None
    r11 = (m1p[0] - m1m[0]) / (2.0 * dg)
    r22 = (m2p[1] - m2m[1]) / (2.0 * dg)
    return float(m0[0]), float(m0[1]), float(r11), float(r22)


def simulate_pm_star_coadd_smearing_grid(
    *,
    drift_arcsec_grid: np.ndarray | None = None,
    psf_fwhm_arcsec: float = 0.68,
    pixel_scale: float = MEGACAM_PIX_SCALE,
    stamp_size: int = 48,
    n_exp: int = 5,
) -> dict[str, Any]:
    """Render 5-exposure MegaCam coadd stars across total proper-motion drift ``mu * dt_span``.

    Evaluates three realistic SWarp / coadd regimes:
      1. ``mean_uniform``: 5 epochs uniformly spaced over ``[-0.5, +0.5] * drift``, linear mean coadd.
      2. ``mean_bimodal_3_2``: 3 epochs at ``-0.4 * drift`` and 2 epochs at ``+0.6 * drift``, linear mean coadd.
      3. ``median_bimodal_3_2``: same 3+2 split epochs with pixel-wise median / SWarp clipping.

    Measures HSM ``T_star_coadd / T_PSF``, ``|g|``, and ``T_excess / T_PSF = (T_star_coadd - T_PSF) / T_PSF``
    (which directly maps onto UNIONS's ``T / T_PSF`` star-galaxy separation thresholds:
    ``0.15`` for loose ``gs_0.4``, ``0.50`` for ``mcal_0.707``).
    """
    if drift_arcsec_grid is None:
        drift_arcsec_grid = np.array(
            [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.00, 1.25, 1.50],
            dtype=np.float64,
        )
    psf_obj = galsim.Moffat(beta=3.5, fwhm=psf_fwhm_arcsec)
    ref_im = psf_obj.drawImage(nx=stamp_size, ny=stamp_size, scale=pixel_scale)
    ref_m = _measure_hsm_moments(ref_im)
    assert ref_m is not None
    t_psf = float(ref_m[2])

    patterns = {
        "mean_uniform": (np.linspace(-0.5, 0.5, n_exp), "mean"),
        "mean_bimodal_3_2": (np.array([-0.4, -0.4, -0.4, 0.6, 0.6], dtype=np.float64), "mean"),
        "median_bimodal_3_2": (np.array([-0.4, -0.4, -0.4, 0.6, 0.6], dtype=np.float64), "median"),
    }

    results: dict[str, Any] = {
        "psf_fwhm_arcsec": float(psf_fwhm_arcsec),
        "T_psf_arcsec2": t_psf,
        "drift_arcsec_grid": drift_arcsec_grid.tolist(),
        "regimes": {},
    }

    for name, (fracs, combine) in patterns.items():
        t_ratio_list, t_excess_list, g_abs_list, flux_ret_list = [], [], [], []
        for drift in drift_arcsec_grid:
            stack = np.empty((n_exp, stamp_size, stamp_size), dtype=np.float64)
            for k, f in enumerate(fracs):
                dx = float(f * drift)
                im_k = psf_obj.shift(dx, 0.0).drawImage(nx=stamp_size, ny=stamp_size, scale=pixel_scale)
                stack[k] = im_k.array
            if combine == "mean":
                coadd = np.mean(stack, axis=0)
            else:
                coadd = np.median(stack, axis=0)
            flux_ret = float(np.sum(coadd) / max(float(np.sum(ref_im.array)), 1.0e-12))
            m = _measure_hsm_moments(galsim.ImageD(coadd, scale=pixel_scale))
            if m is None:
                t_ratio_list.append(float("nan"))
                t_excess_list.append(float("nan"))
                g_abs_list.append(float("nan"))
            else:
                t_ratio = m[2] / t_psf
                t_ratio_list.append(float(t_ratio))
                t_excess_list.append(float(t_ratio - 1.0))
                g_abs_list.append(float(np.hypot(m[0], m[1])))
            flux_ret_list.append(flux_ret)

        results["regimes"][name] = {
            "epoch_fracs": fracs.tolist(),
            "sigma_t_over_span": float(np.std(fracs)),
            "combine": combine,
            "T_over_Tpsf": t_ratio_list,
            "T_excess_over_Tpsf": t_excess_list,
            "abs_g": g_abs_list,
            "flux_retention": flux_ret_list,
        }
    return results


def estimate_fake_galaxy_leakage(
    mu_tot_mas_yr: np.ndarray,
    dt_span_yr_samples: np.ndarray,
    smearing_grid: dict[str, Any],
    *,
    star_density_deg2: float = 1500.0,
    shear_source_density_deg2: float = 32400.0,
    lens_density_deg2: float = 1800.0,
    seed: int = 2501,
) -> dict[str, Any]:
    """Integrate empirical proper motions against UNIONS ``dt_span`` to bound fake-galaxy leakage.

    Pairs random draws of real UNIONS ``dt_span`` with empirically measured stellar proper motions
    ``mu_tot_mas_yr`` to compute the fraction of stars pushed past star-galaxy cuts:
      - ``T_excess / T_PSF > 0.15`` (aggressive / ``gs_0.4`` regime)
      - ``T_excess / T_PSF > 0.50`` (standard ``mcal_0.707`` size cut)
      - ``|g| > 0.10`` and ``|g| > 0.25`` (elongated fake-galaxy streak / double-lobe regime)
    """
    mu = np.asarray(mu_tot_mas_yr, dtype=np.float64)
    mu = mu[np.isfinite(mu) & (mu >= 0.0)]
    spans = np.asarray(dt_span_yr_samples, dtype=np.float64)
    spans = spans[np.isfinite(spans) & (spans >= 0.0)]
    if len(mu) == 0 or len(spans) == 0:
        return {"valid": False}

    rng = np.random.default_rng(seed)
    n_mc = min(200_000, max(50_000, len(mu)))
    mu_draw = rng.choice(mu, size=n_mc, replace=True)
    span_draw = rng.choice(spans, size=n_mc, replace=True)
    drift_arcsec = (mu_draw * 1.0e-3) * span_draw

    grid_x = np.asarray(smearing_grid["drift_arcsec_grid"], dtype=np.float64)
    out_regimes: dict[str, Any] = {}
    for name, reg in smearing_grid["regimes"].items():
        tex_grid = np.asarray(reg["T_excess_over_Tpsf"], dtype=np.float64)
        g_grid = np.asarray(reg["abs_g"], dtype=np.float64)
        ok_g = np.isfinite(tex_grid) & np.isfinite(g_grid)
        tex = np.interp(drift_arcsec, grid_x[ok_g], tex_grid[ok_g])
        gabs = np.interp(drift_arcsec, grid_x[ok_g], g_grid[ok_g])

        f_gs = float(np.mean(tex > 0.15))
        f_mc = float(np.mean(tex > 0.50))
        f_g10 = float(np.mean(gabs > 0.10))
        f_g25 = float(np.mean(gabs > 0.25))
        out_regimes[name] = {
            "frac_T_excess_gt_0p15": f_gs,
            "frac_T_excess_gt_0p50": f_mc,
            "frac_abs_g_gt_0p10": f_g10,
            "frac_abs_g_gt_0p25": f_g25,
            "fake_gal_deg2_T0p15": float(f_gs * star_density_deg2),
            "fake_gal_deg2_T0p50": float(f_mc * star_density_deg2),
            "shear_source_contam_T0p15": float(f_gs * star_density_deg2 / shear_source_density_deg2),
            "shear_source_contam_T0p50": float(f_mc * star_density_deg2 / shear_source_density_deg2),
            "lens_contam_T0p15": float(f_gs * star_density_deg2 / lens_density_deg2),
            "lens_contam_T0p50": float(f_mc * star_density_deg2 / lens_density_deg2),
            "mean_T_excess": float(np.mean(tex)),
            "p99_T_excess": float(np.percentile(tex, 99)),
        }

    return {
        "valid": True,
        "n_mc": int(n_mc),
        "star_density_deg2": float(star_density_deg2),
        "frac_drift_gt_0p2_arcsec": float(np.mean(drift_arcsec > 0.2)),
        "frac_drift_gt_0p5_arcsec": float(np.mean(drift_arcsec > 0.5)),
        "p95_drift_arcsec": float(np.percentile(drift_arcsec, 95)),
        "p99_drift_arcsec": float(np.percentile(drift_arcsec, 99)),
        "regimes": out_regimes,
    }


@dataclass(frozen=True)
class ProperMotionBudgetInputs:
    """Empirical inputs for synthetic 5-exposure coadd shear-bias closure."""

    # Per-tile coherent star-minus-galaxy centroid offset from Euclid DR1 <-> UNIONS epoch mismatch
    # (in arcsec along the local antapex axis, e.g. <mu_par> * <t_Euclid - t_MegaCam>)
    epoch_dx_arcsec: float
    epoch_dy_arcsec: float
    # Coherent coadd PSF proper-motion smearing (if coadd-level stars were used for PSF)
    pm_delta_T_over_T: float
    pm_delta_g1: float
    pm_delta_g2: float
    # Typical UNIONS PSF & galaxy scales
    psf_fwhm_arcsec: float = 0.68
    gal_hlr_arcsec: float = 0.42
    sigma_w_gs_arcsec: float = 0.40


def simulate_pm_and_epoch_mismatch_shear_budget(
    inputs: ProperMotionBudgetInputs,
    *,
    n_gal: int = 120,
    n_exp: int = 5,
    stress_factor: float = 10.0,
    g_true: float = 0.02,
    stamp_size: int = 48,
    seed: int = 2525,
) -> dict[str, Any]:
    """Propagate measured PM PSF smearing and Euclid DR1 epoch-mismatch offsets through GalSim mocks.

    Pure synthetic galaxies ONLY (90-degree CRN pairs, ZERO real UNIONS galaxy shear).
    Evaluates both:
      - ``gs_0.4_smooth``: decoupled fixed-centroid Gaussian-weighted moments (``sigma_w = 0.40"``)
        calibrated with exact noiseless shear response ``R = (e(+g) - e(-g)) / (2 g)``;
        directly sensitive to ``epoch_dx_arcsec, epoch_dy_arcsec`` (Recipe B centroid offset)
        and to coadd PSF smearing.
      - ``mcal_0.707``: Fourier-reconvolution metacalibration with HSM adaptive moments
        (self-centered on the coadd image, hence immune to static centroid offset but
        sensitive to coadd PSF smearing).

    Runs five arms:
      - ``null``: 0x epoch offset, 0x PM PSF smearing
      - ``epoch_mismatch_1x``: 1x Euclid DR1 <-> UNIONS epoch-mismatch centroid offset only
      - ``pm_psf_smearing_1x``: 1x coadd PSF proper-motion smearing only
      - ``combined_1x``: 1x epoch offset + 1x PM PSF smearing
      - ``stress_10x``: ``stress_factor`` x (epoch offset + PM PSF smearing) to verify sensitivity
    """
    rng = np.random.default_rng(seed)
    pixel_scale = MEGACAM_PIX_SCALE

    e_int_mag = rng.uniform(0.05, 0.30, size=n_gal)
    e_int_phi = rng.uniform(0.0, np.pi, size=n_gal)
    hlr_gal = inputs.gal_hlr_arcsec * rng.uniform(0.75, 1.35, size=n_gal)
    # 5-exposure sub-pixel dither phases (in pixels)
    subpix_dx = rng.uniform(-0.5, 0.5, size=(n_gal, n_exp)) * pixel_scale
    subpix_dy = rng.uniform(-0.5, 0.5, size=(n_gal, n_exp)) * pixel_scale

    psf_true = galsim.Moffat(beta=3.5, fwhm=inputs.psf_fwhm_arcsec)

    def _run_arm(epoch_scale: float, pm_psf_scale: float) -> dict[str, Any]:
        dx_off = float(epoch_scale * inputs.epoch_dx_arcsec)
        dy_off = float(epoch_scale * inputs.epoch_dy_arcsec)

        # Model PSF used for deconvolution / response if built from PM-smeared coadd stars:
        # dilate by sqrt(1 + scale * dT/T) and shear by (scale * dg1, scale * dg2)
        dt_s = float(np.clip(pm_psf_scale * inputs.pm_delta_T_over_T, -0.3, 0.8))
        dg1_s = float(np.clip(pm_psf_scale * inputs.pm_delta_g1, -0.25, 0.25))
        dg2_s = float(np.clip(pm_psf_scale * inputs.pm_delta_g2, -0.25, 0.25))
        psf_model = psf_true.dilate(np.sqrt(1.0 + dt_s)).shear(g1=dg1_s, g2=dg2_s)

        # Reference response for gs_0.4_smooth (calibrated on unperturbed model PSF)
        # Note: in decoupled genshear, the shear response R_gs is calibrated against psf_model.
        gs_ep1, gs_em1, gs_ep2, gs_em2 = [], [], [], []
        gs_c1, gs_c2 = [], []
        mc_ep1, mc_em1, mc_r11 = [], [], []
        mc_c1, mc_c2 = [], []

        for i in range(n_gal):
            e1_0 = float(e_int_mag[i] * np.cos(2.0 * e_int_phi[i]))
            e2_0 = float(e_int_mag[i] * np.sin(2.0 * e_int_phi[i]))
            base_gal = galsim.Exponential(half_light_radius=float(hlr_gal[i]), flux=1.0)

            for rot_sign in (1.0, -1.0):
                gal_rot = base_gal.shear(g1=rot_sign * e1_0, g2=rot_sign * e2_0)

                def _render_coadd(g1_c: float, g2_c: float, use_psf: galsim.GSObject) -> np.ndarray:
                    acc = np.zeros((stamp_size, stamp_size), dtype=np.float64)
                    g_sh = gal_rot.shear(g1=g1_c, g2=g2_c)
                    conv = galsim.Convolve([g_sh, use_psf])
                    for k in range(n_exp):
                        # Sub-pixel dither shifted and resampled back to coadd frame
                        im_k = conv.shift(float(subpix_dx[i, k]), float(subpix_dy[i, k])).drawImage(
                            nx=stamp_size, ny=stamp_size, scale=pixel_scale, offset=(-subpix_dx[i, k] / pixel_scale, -subpix_dy[i, k] / pixel_scale)
                        )
                        acc += im_k.array
                    return acc / float(n_exp)

                # Observed coadd has true PSF; model PSF (if PM-smeared) enters deconvolution / R_cal
                arr_p = _render_coadd(g_true, 0.0, psf_true)
                arr_m = _render_coadd(-g_true, 0.0, psf_true)

                # 1. Decoupled gs_0.4_smooth evaluated at (dx_off, dy_off)
                gp = _measure_fixed_centroid_gaussian_moments(
                    arr_p, pixel_scale=pixel_scale, sigma_w_arcsec=inputs.sigma_w_gs_arcsec,
                    dx_offset_arcsec=dx_off, dy_offset_arcsec=dy_off,
                )
                gm = _measure_fixed_centroid_gaussian_moments(
                    arr_m, pixel_scale=pixel_scale, sigma_w_arcsec=inputs.sigma_w_gs_arcsec,
                    dx_offset_arcsec=dx_off, dy_offset_arcsec=dy_off,
                )
                # Model-PSF response calibration (when psf_model is dilated by PM smearing,
                # R_model is slightly smaller than R_true -> multiplicative bias m!)
                if pm_psf_scale != 0.0:
                    arr_mp = _render_coadd(g_true, 0.0, psf_model)
                    arr_mm = _render_coadd(-g_true, 0.0, psf_model)
                    gmp = _measure_fixed_centroid_gaussian_moments(
                        arr_mp, pixel_scale=pixel_scale, sigma_w_arcsec=inputs.sigma_w_gs_arcsec
                    )
                    gmm = _measure_fixed_centroid_gaussian_moments(
                        arr_mm, pixel_scale=pixel_scale, sigma_w_arcsec=inputs.sigma_w_gs_arcsec
                    )
                    # Subtract model PSF ellipticity leakage if psf_model is sheared
                    e1_psf_mod = float(dg1_s * 2.0)
                    e2_psf_mod = float(dg2_s * 2.0)
                    r_mod_1 = (gmp[0] - gmm[0]) / (2.0 * g_true)
                    gs_ep2.append(r_mod_1)
                    gs_em2.append(0.5 * (gmp[0] + gmm[0]))
                    _ = (e1_psf_mod, e2_psf_mod)
                else:
                    gs_ep2.append(np.nan)
                    gs_em2.append(0.0)

                gs_ep1.append(gp[0])
                gs_em1.append(gm[0])
                gs_c1.append(0.5 * (gp[0] + gm[0]))
                gs_c2.append(0.5 * (gp[1] + gm[1]))

                # 2. Metacal (mcal_0.707-like) deconvolving with psf_model
                mcp = _measure_metacal_hsm(arr_p, psf_model, pixel_scale=pixel_scale)
                mcm = _measure_metacal_hsm(arr_m, psf_model, pixel_scale=pixel_scale)
                if mcp is not None and mcm is not None:
                    mc_ep1.append(mcp[0])
                    mc_em1.append(mcm[0])
                    mc_r11.append(0.5 * (mcp[2] + mcm[2]))
                    mc_c1.append(0.5 * (mcp[0] + mcm[0]))
                    mc_c2.append(0.5 * (mcp[1] + mcm[1]))

        # Compute raw shear response for gs_0.4_smooth
        r_gs_obs = float((np.mean(gs_ep1) - np.mean(gs_em1)) / (2.0 * g_true))
        # Reference response: if pm_psf_scale != 0, use model-PSF calibrated R_mod; else null R
        r_gs_cal = float(np.nanmean(gs_ep2)) if pm_psf_scale != 0.0 else r_gs_obs
        c1_gs_raw = float(np.mean(gs_c1))
        c2_gs_raw = float(np.mean(gs_c2))
        if pm_psf_scale != 0.0:
            # Subtract model-PSF baseline additive offset so c reflects true - model mismatch
            c1_gs_raw -= float(np.mean(gs_em2))

        r_mc = float(np.mean(mc_r11))
        g_hat_mc = float((np.mean(mc_ep1) - np.mean(mc_em1)) / (2.0 * r_mc))
        m_mc = float(g_hat_mc / g_true - 1.0)
        c1_mc = float(np.mean(mc_c1) / r_mc)
        c2_mc = float(np.mean(mc_c2) / r_mc)

        return {
            "epoch_scale": float(epoch_scale),
            "pm_psf_scale": float(pm_psf_scale),
            "dx_offset_arcsec": dx_off,
            "dy_offset_arcsec": dy_off,
            "gs_R_obs": r_gs_obs,
            "gs_R_cal": r_gs_cal,
            "gs_c1_raw": c1_gs_raw,
            "gs_c2_raw": c2_gs_raw,
            "mcal_R11": r_mc,
            "mcal_m": m_mc,
            "mcal_c1": c1_mc,
            "mcal_c2": c2_mc,
        }

    null_res = _run_arm(0.0, 0.0)
    r_gs_null = null_res["gs_R_obs"]

    arms_raw = {
        "null": null_res,
        "epoch_mismatch_1x": _run_arm(1.0, 0.0),
        "pm_psf_smearing_1x": _run_arm(0.0, 1.0),
        "combined_1x": _run_arm(1.0, 1.0),
        "stress_10x": _run_arm(stress_factor, stress_factor),
    }

    arms_out: dict[str, Any] = {}
    for name, a in arms_raw.items():
        # For gs_0.4_smooth: if epoch_scale != 0 and pm_psf_scale == 0, R_cal is r_gs_null
        # (because the external calibration doesn't know about the unmodeled centroid offset!).
        r_cal = a["gs_R_cal"] if a["pm_psf_scale"] != 0.0 else r_gs_null
        dm_gs = float(a["gs_R_obs"] / r_cal - 1.0)
        dc1_gs = float((a["gs_c1_raw"] - null_res["gs_c1_raw"]) / r_cal)
        dc2_gs = float((a["gs_c2_raw"] - null_res["gs_c2_raw"]) / r_cal)

        dm_mc = float(a["mcal_m"] - null_res["mcal_m"])
        dc1_mc = float(a["mcal_c1"] - null_res["mcal_c1"])
        dc2_mc = float(a["mcal_c2"] - null_res["mcal_c2"])

        # Coherent 2-point Delta xi_+ = c1^2 + c2^2 against fiducial UNIONS xi_+(10') ~ 2.5e-5
        xi_ref = 2.5e-5
        dxi_gs = dc1_gs**2 + dc2_gs**2
        dxi_mc = dc1_mc**2 + dc2_mc**2
        arms_out[name] = {
            "epoch_scale": a["epoch_scale"],
            "pm_psf_scale": a["pm_psf_scale"],
            "dx_offset_arcsec": a["dx_offset_arcsec"],
            "dy_offset_arcsec": a["dy_offset_arcsec"],
            "gs_0.4_smooth": {
                "delta_m": dm_gs,
                "delta_c1": dc1_gs,
                "delta_c2": dc2_gs,
                "abs_delta_c": float(np.hypot(dc1_gs, dc2_gs)),
                "dxi_plus_coherent": float(dxi_gs),
                "dxi_plus_over_xip_10arcmin": float(dxi_gs / xi_ref),
                "passes_dm_budget": bool(abs(dm_gs) < UNIONS_DM_BUDGET),
                "passes_dc_budget": bool(np.hypot(dc1_gs, dc2_gs) < UNIONS_DC_BUDGET),
            },
            "mcal_0.707": {
                "delta_m": dm_mc,
                "delta_c1": dc1_mc,
                "delta_c2": dc2_mc,
                "abs_delta_c": float(np.hypot(dc1_mc, dc2_mc)),
                "dxi_plus_coherent": float(dxi_mc),
                "dxi_plus_over_xip_10arcmin": float(dxi_mc / xi_ref),
                "passes_dm_budget": bool(abs(dm_mc) < UNIONS_DM_BUDGET),
                "passes_dc_budget": bool(np.hypot(dc1_mc, dc2_mc) < UNIONS_DC_BUDGET),
            },
        }

    return {
        "n_gal": int(n_gal),
        "n_exp": int(n_exp),
        "stress_factor": float(stress_factor),
        "g_true": float(g_true),
        "budgets": {
            "delta_m": UNIONS_DM_BUDGET,
            "delta_c": UNIONS_DC_BUDGET,
            "dxi_plus_over_xip": UNIONS_DXIP_BUDGET,
        },
        "inputs": {
            "epoch_dx_arcsec": inputs.epoch_dx_arcsec,
            "epoch_dy_arcsec": inputs.epoch_dy_arcsec,
            "pm_delta_T_over_T": inputs.pm_delta_T_over_T,
            "pm_delta_g1": inputs.pm_delta_g1,
            "pm_delta_g2": inputs.pm_delta_g2,
        },
        "arms": arms_out,
    }
