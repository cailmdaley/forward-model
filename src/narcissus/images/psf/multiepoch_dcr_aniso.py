"""Multi-epoch DCR coadd PSF broadening and astrometric E/B-mode anisoplanatism.

Provides pure-numpy/GalSim primitives for quantifying two multi-epoch coadd
astrometric/chromatic systematics in ground-based weak lensing surveys (UNIONS MegaCam):

1. **Multi-epoch Differential Chromatic Refraction (DCR) coadd broadening:**
   - ``exposure_zenith_and_parallactic``: exact zenith angle ``z``, parallactic angle
     ``q`` (North through East, direction from object toward zenith), and DCR basis
     components ``(tan(z) sin(q), tan(z) cos(q))`` from ``(RA, Dec, MJD)`` at Maunakea.
   - ``dcr_dispersion_tensor``: weighted population covariance
     ``Sigma_DCR = Cov_k[tan(z_k) sin(q_k), tan(z_k) cos(q_k)]`` across overlapping
     exposures contributing to a sky cell or coadd object.
   - ``coadd_dcr_moment_shift``: exact parallel-axis second-moment broadening
     ``Delta T_DCR``, ``Delta T / T``, ``Delta e_1``, ``Delta e_2`` for a galaxy of
     color ``(g - r)`` relative to the astrometric star reference color ``(g - r)_star``,
     plus static single-epoch DCR comparison.

2. **Intra-exposure atmospheric tip-tilt anisoplanatism & spin-1 E/B-mode decomposition:**
   - ``astrometric_vector_2pt``: 2-point longitudinal/transverse correlation functions
     ``(xi_par, xi_perp, xi_plus, xi_minus)`` of 2D astrometric residuals
     ``(dx, dy) = (Delta alpha cos delta, Delta delta)`` in logarithmic angular bins.
   - ``decompose_vector_eb_modes``: exact spin-1 E/B-mode decomposition
     ``xi_E(theta) = xi_par(theta) - int_theta^inf (xi_minus(u) / u) du`` and
     ``xi_B(theta) = xi_perp(theta) + int_theta^inf (xi_minus(u) / u) du`` separating
     curl-free atmospheric tip-tilt turbulence (pure E-mode) from divergence-free curl
     systematics (B-mode).
   - ``anisoplanatism_coadd_shear_impact``: propagates single-exposure astrometric
     anisoplanatism ``(xi_E, xi_B)`` and multi-epoch scatter ``sigma_atmo`` into coadd
     PSF broadening ``Delta T / T``, additive shear variance, and shear B-mode ``Delta xi_B``.

3. **UNIONS S1-S4 shear bias propagation & 5-exposure GalSim verification:**
   - ``propagate_multiepoch_dcr_to_shear``: propagates multi-epoch DCR coadd broadening
     and ellipticity anisotropy to UNIONS ``S1-S4`` ``genshear`` and ``metacal`` shear
     biases ``(Delta m, Delta c_1, Delta c_2, Delta xi_+ / xi_+)`` against UNIONS's
     ``0.3%`` multiplicative and ``3e-4`` additive budgets.
   - ``simulate_multiepoch_dcr_coadd_vs_joint``: controlled paired-CRN 5-exposure GalSim
     simulation directly comparing standard star-anchored coadd fitting, per-exposure
     DCR-shifted coadd resampling, and joint single-epoch fitting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import galsim
import numpy as np

# CFHT Maunakea observatory coordinates
MAUNAKEA_LAT_DEG = 19.8253
MAUNAKEA_LON_DEG = -155.4688  # degrees East

# Empirical UNIONS MegaCam r-band DCR & PSF reference constants
# Wave 12 (382-sigma Euclid DR1): |d(Delta y)/d[(g-r)*tan(z)]| = 0.01912 arcsec / [mag * tan(z)]
UNIONS_K_DCR_ARCSEC = 0.01912
# Burst 12 median PSFEx star color (g-r)
UNIONS_STAR_GR_REF = 1.259
# Typical UNIONS MegaCam r-band PSF trace T_PSF = 2 * sigma^2 (FWHM ~ 0.65" -> sigma ~ 0.276" -> T ~ 0.15-0.20 arcsec^2)
UNIONS_TYPICAL_T_PSF = 0.185
# MegaCam pixel scale (arcsec/pixel)
MEGACAM_PIX_SCALE = 0.187

# UNIONS Stage-III shear systematic budgets
UNIONS_DM_BUDGET = 3.0e-3  # 0.3% multiplicative bias budget
UNIONS_DC_BUDGET = 3.0e-4  # 3e-4 additive shear budget


@dataclass(frozen=True)
class DcrMomentShift:
    """Multi-epoch DCR coadd second-moment and ellipticity shift."""

    delta_t_arcsec2: float | np.floating | np.ndarray
    delta_t_over_t: float | np.floating | np.ndarray
    delta_e1: float | np.floating | np.ndarray
    delta_e2: float | np.floating | np.ndarray


def exposure_zenith_and_parallactic(
    ra_deg: np.ndarray | list[float] | tuple[float, ...] | float,
    dec_deg: np.ndarray | list[float] | tuple[float, ...] | float,
    mjd: np.ndarray | list[float] | tuple[float, ...] | float,
    lat_deg: float = MAUNAKEA_LAT_DEG,
    lon_deg: float = MAUNAKEA_LON_DEG,
) -> dict[str, np.ndarray]:
    """Compute zenith angle ``z``, parallactic angle ``q``, and DCR basis vectors.

    Parameters
    ----------
    ra_deg, dec_deg : array-like
        ICRS/J2000 pointing coordinates in degrees.
    mjd : array-like
        Modified Julian Date of exposure midpoint.
    lat_deg, lon_deg : float
        Observatory geodetic latitude and East longitude in degrees.

    Returns
    -------
    dict with numpy arrays:
        ``ha_rad``: hour angle in ``[-pi, pi]`` (rad, positive West of meridian).
        ``z_rad``: zenith angle in ``[0, pi]`` (rad).
        ``q_rad``: parallactic angle in ``[-pi, pi]`` (rad), measured North through East
            pointing from the target *toward* the zenith (so ``+sin(q)`` is East and
            ``+cos(q)`` is North).
        ``tan_z``: ``tan(z)``.
        ``tanz_sinq``: ``tan(z) * sin(q)`` (East component of zenith refraction vector).
        ``tanz_cosq``: ``tan(z) * cos(q)`` (North component of zenith refraction vector).
        ``airmass``: geometric ``sec(z)`` (clamped away from horizon).
    """
    ra = np.asarray(ra_deg, dtype=np.float64)
    dec = np.asarray(dec_deg, dtype=np.float64)
    mjd_arr = np.asarray(mjd, dtype=np.float64)

    # Greenwich Mean Sidereal Time (IAU 1982 linear formula, accurate to <0.1s)
    d_ut = mjd_arr - 51544.5
    gmst_deg = (280.46061837 + 360.98564736629 * d_ut) % 360.0
    lst_deg = (gmst_deg + lon_deg) % 360.0
    ha_deg = ((lst_deg - ra + 180.0) % 360.0) - 180.0
    ha_rad = np.deg2rad(ha_deg)

    lat_rad = np.deg2rad(lat_deg)
    dec_rad = np.deg2rad(dec)

    cos_z = np.clip(
        np.sin(lat_rad) * np.sin(dec_rad)
        + np.cos(lat_rad) * np.cos(dec_rad) * np.cos(ha_rad),
        -1.0,
        1.0,
    )
    z_rad = np.arccos(cos_z)
    sin_z = np.sqrt(np.maximum(1.0 - cos_z * cos_z, 0.0))

    # Position angle of zenith seen from target (North through East):
    # East component of zenith unit vector: -cos(lat) * sin(HA)
    # Wait: check sign! When HA > 0 (star is West of meridian), zenith is EAST of the star!
    # So East component of (zenith - star) is +cos(lat) * sin(HA).
    # North component of (zenith - star) is sin(lat)*cos(dec) - cos(lat)*sin(dec)*cos(HA).
    # Check: dec > lat, HA = 0 -> North component = sin(lat - dec) < 0 -> zenith is South (q = pi).
    # Check: dec = lat, HA = +pi/2 (star due West) -> East = +cos(lat) > 0, North = sin(lat)*cos(lat) > 0 -> zenith is East-North.
    east_comp = np.cos(lat_rad) * np.sin(ha_rad)
    north_comp = np.sin(lat_rad) * np.cos(dec_rad) - np.cos(lat_rad) * np.sin(dec_rad) * np.cos(ha_rad)
    q_rad = np.arctan2(east_comp, north_comp)

    safe_cos_z = np.maximum(cos_z, 1.0e-3)
    tan_z = sin_z / safe_cos_z
    # Exact projection without 0/0 at zenith (sin_z cancels in tan_z * [sin_q, cos_q]):
    tanz_sinq = east_comp / safe_cos_z
    tanz_cosq = north_comp / safe_cos_z

    return {
        "ha_rad": ha_rad,
        "z_rad": z_rad,
        "q_rad": q_rad,
        "tan_z": tan_z,
        "tanz_sinq": tanz_sinq,
        "tanz_cosq": tanz_cosq,
        "airmass": 1.0 / safe_cos_z,
    }


def dcr_dispersion_tensor(
    tanz_sinq: np.ndarray,
    tanz_cosq: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Compute the 2x2 population covariance ``Sigma_DCR`` across overlapping exposures.

    For a weighted coadd ``P_coadd(x) = sum_k w_k P_k(x - delta_k)`` with normalized
    weights ``sum_k w_k = 1``, the parallel-axis theorem gives exact second-moment
    broadening ``Delta M = sum_k w_k (delta_k - bar_delta)(delta_k - bar_delta)^T``,
    which is the population covariance (denominator ``sum_k w_k``, zero for ``N=1``).

    Returns ``(sigma_xx, sigma_yy, sigma_xy)`` in ``(East, North)`` coordinates.
    """
    vx = np.asarray(tanz_sinq, dtype=np.float64)
    vy = np.asarray(tanz_cosq, dtype=np.float64)
    if vx.size <= 1:
        return 0.0, 0.0, 0.0
    if weights is None:
        w = np.ones_like(vx) / float(vx.size)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            return 0.0, 0.0, 0.0
        w = w / w_sum

    mx = float(np.sum(w * vx))
    my = float(np.sum(w * vy))
    dx = vx - mx
    dy = vy - my
    s_xx = float(np.sum(w * dx * dx))
    s_yy = float(np.sum(w * dy * dy))
    s_xy = float(np.sum(w * dx * dy))
    return s_xx, s_yy, s_xy


def coadd_dcr_moment_shift(
    sigma_xx: np.ndarray | float,
    sigma_yy: np.ndarray | float,
    sigma_xy: np.ndarray | float,
    delta_gr: np.ndarray | float,
    k_dcr: float = UNIONS_K_DCR_ARCSEC,
    t_psf: np.ndarray | float = UNIONS_TYPICAL_T_PSF,
) -> DcrMomentShift:
    """Compute multi-epoch DCR coadd PSF trace broadening and ellipticity anisotropy.

    For a galaxy of color offset ``delta_gr = (g - r)_gal - (g - r)_star`` relative to
    the astrometric star reference frame, exposure-to-exposure DCR shifts
    ``delta_k = -k_dcr * delta_gr * [tan(z_k) sin(q_k), tan(z_k) cos(q_k)]`` add a
    2x2 second-moment tensor ``Delta M = (k_dcr * delta_gr)^2 * Sigma_DCR`` to the
    effective coadd PSF:
      - ``Delta T = Delta M_xx + Delta M_yy = (k_dcr * delta_gr)^2 * Tr(Sigma_DCR)``
      - ``Delta e_1 = (Delta M_xx - Delta M_yy) / T_PSF``
      - ``Delta e_2 = (2 * Delta M_xy) / T_PSF``
    (in ``x = East, y = North`` convention where ``e_1 > 0`` is E-W elongation and
    ``e_1 < 0`` is N-S elongation).
    """
    sxx = np.asarray(sigma_xx, dtype=np.float64)
    syy = np.asarray(sigma_yy, dtype=np.float64)
    sxy = np.asarray(sigma_xy, dtype=np.float64)
    dgr = np.asarray(delta_gr, dtype=np.float64)
    tp = np.asarray(t_psf, dtype=np.float64)

    pref = (k_dcr * dgr) ** 2
    dt = pref * (sxx + syy)
    dt_over_t = dt / tp
    de1 = pref * (sxx - syy) / tp
    de2 = pref * (2.0 * sxy) / tp
    return DcrMomentShift(
        delta_t_arcsec2=dt,
        delta_t_over_t=dt_over_t,
        delta_e1=de1,
        delta_e2=de2,
    )


def astrometric_vector_2pt(
    x_arcmin: np.ndarray,
    y_arcmin: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    theta_edges_arcmin: np.ndarray,
    x2_arcmin: np.ndarray | None = None,
    y2_arcmin: np.ndarray | None = None,
    vx2: np.ndarray | None = None,
    vy2: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute 2-point correlation functions of a 2D astrometric residual vector field.

    Computes ``xi_par(theta) = <v_par(0) v_par(theta)>`` (along pair separation vector),
    ``xi_perp(theta) = <v_perp(0) v_perp(theta)>`` (perpendicular to pair separation),
    ``xi_plus = xi_par + xi_perp``, and ``xi_minus = xi_par - xi_perp``.

    Supports both auto-correlation (``x2_arcmin is None``) and cross-correlation
    between two catalogues (e.g. different exposures as a static-WCS control).
    """
    x1 = np.asarray(x_arcmin, dtype=np.float64)
    y1 = np.asarray(y_arcmin, dtype=np.float64)
    u1 = np.asarray(vx, dtype=np.float64)
    w1 = np.asarray(vy, dtype=np.float64)
    edges = np.asarray(theta_edges_arcmin, dtype=np.float64)
    nbins = edges.size - 1

    is_auto = x2_arcmin is None
    if is_auto:
        x2, y2, u2, w2 = x1, y1, u1, w1
    else:
        x2 = np.asarray(x2_arcmin, dtype=np.float64)
        y2 = np.asarray(y2_arcmin, dtype=np.float64)
        u2 = np.asarray(vx2, dtype=np.float64)
        w2 = np.asarray(vy2, dtype=np.float64)

    sum_par = np.zeros(nbins, dtype=np.float64)
    sum_perp = np.zeros(nbins, dtype=np.float64)
    sum_r = np.zeros(nbins, dtype=np.float64)
    counts = np.zeros(nbins, dtype=np.int64)

    n1 = x1.size
    n2 = x2.size
    if n1 == 0 or n2 == 0 or (is_auto and n1 < 2):
        theta_mid = np.sqrt(edges[:-1] * edges[1:])
        nan_arr = np.full(nbins, np.nan, dtype=np.float64)
        return {
            "theta_arcmin": theta_mid,
            "xi_par": nan_arr.copy(),
            "xi_perp": nan_arr.copy(),
            "xi_plus": nan_arr.copy(),
            "xi_minus": nan_arr.copy(),
            "npairs": counts,
        }

    r_min = float(edges[0])
    r_max = float(edges[-1])
    log_rmin = np.log(r_min)
    inv_dlogr = nbins / np.log(r_max / r_min)
    is_log_uniform = np.allclose(np.diff(np.log(edges)), np.log(r_max / r_min) / nbins, rtol=1e-5)

    # Chunked exact pair accumulation to keep peak memory small even for N ~ 2000 stars/exp
    chunk = 256
    for i0 in range(0, n1, chunk):
        i1 = min(i0 + chunk, n1)
        dx = x2[None, :] - x1[i0:i1, None]
        dy = y2[None, :] - y1[i0:i1, None]
        r2 = dx * dx + dy * dy
        if is_auto:
            # Upper triangle only (j > i)
            ii = np.arange(i0, i1)[:, None]
            jj = np.arange(n2)[None, :]
            mask = (jj > ii) & (r2 >= r_min * r_min) & (r2 < r_max * r_max)
        else:
            mask = (r2 >= r_min * r_min) & (r2 < r_max * r_max)

        if not np.any(mask):
            continue
        pi, pj = np.nonzero(mask)
        r = np.sqrt(r2[pi, pj])
        if is_log_uniform:
            b = np.floor((np.log(r) - log_rmin) * inv_dlogr).astype(np.int64)
            b = np.clip(b, 0, nbins - 1)
        else:
            b = np.searchsorted(edges, r, side="right") - 1
            valid = (b >= 0) & (b < nbins)
            pi, pj, r, b = pi[valid], pj[valid], r[valid], b[valid]
            if b.size == 0:
                continue

        # Unit separation vector (cos_phi, sin_phi)
        inv_r = 1.0 / r
        c = dx[pi, pj] * inv_r
        s = dy[pi, pj] * inv_r

        gi = i0 + pi
        v1_par = u1[gi] * c + w1[gi] * s
        v1_perp = -u1[gi] * s + w1[gi] * c
        v2_par = u2[pj] * c + w2[pj] * s
        v2_perp = -u2[pj] * s + w2[pj] * c

        np.add.at(sum_par, b, v1_par * v2_par)
        np.add.at(sum_perp, b, v1_perp * v2_perp)
        np.add.at(sum_r, b, r)
        np.add.at(counts, b, 1)

    with np.errstate(divide="ignore", invalid="ignore"):
        xi_par = np.where(counts > 0, sum_par / counts, np.nan)
        xi_perp = np.where(counts > 0, sum_perp / counts, np.nan)
        theta_mean = np.where(counts > 0, sum_r / counts, np.sqrt(edges[:-1] * edges[1:]))

    return {
        "theta_arcmin": theta_mean,
        "xi_par": xi_par,
        "xi_perp": xi_perp,
        "xi_plus": xi_par + xi_perp,
        "xi_minus": xi_par - xi_perp,
        "npairs": counts,
    }


def decompose_vector_eb_modes(
    theta: np.ndarray,
    xi_par: np.ndarray,
    xi_perp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact spin-1 E/B-mode decomposition of a 2D vector correlation function.

    For a 2D vector field ``v = grad(Phi) + curl(Psi)``:
      - ``xi_+(theta) = xi_par + xi_perp = int (k dk / 2pi) [P_E(k) + P_B(k)] J_0(k theta)``
      - ``xi_-(theta) = xi_par - xi_perp = -int (k dk / 2pi) [P_E(k) - P_B(k)] J_2(k theta)``
    Using the exact Bessel identity ``int_x^inf (2 J_2(u) / u) du = J_0(x) + J_2(x)``:
      - ``xi_E(theta) = xi_par(theta) - int_theta^inf (xi_minus(u) / u) du``
      - ``xi_B(theta) = xi_perp(theta) + int_theta^inf (xi_minus(u) / u) du``
    where ``int_theta^inf (xi_minus(u) / u) du = int_{ln theta}^inf xi_minus(u) d(ln u)``
    is integrated via trapezoidal rule in ``ln(theta)`` from ``theta`` to ``theta_max``.
    """
    th = np.asarray(theta, dtype=np.float64)
    xp = np.asarray(xi_par, dtype=np.float64)
    xt = np.asarray(xi_perp, dtype=np.float64)
    xm = xp - xt

    n = th.size
    integral = np.zeros(n, dtype=np.float64)
    log_th = np.log(th)
    xm_clean = np.where(np.isfinite(xm), xm, 0.0)
    # Integrate from theta_i to theta_max in ln(theta)
    for i in range(n - 2, -1, -1):
        dlog = log_th[i + 1] - log_th[i]
        integral[i] = integral[i + 1] + 0.5 * (xm_clean[i] + xm_clean[i + 1]) * dlog

    xi_e = xp - integral
    xi_b = xt + integral
    return xi_e, xi_b


def anisoplanatism_coadd_shear_impact(
    xi_e_arcsec2: np.ndarray,
    xi_b_arcsec2: np.ndarray,
    sigma_atmo_axis_arcsec: float,
    n_exp: float = 5.0,
    t_psf_arcsec2: float = UNIONS_TYPICAL_T_PSF,
    t_gal_arcsec2: float = 0.25,
) -> dict[str, Any]:
    """Propagate single-exposure astrometric anisoplanatism to coadd PSF and shear B-modes.

    When ``N_exp`` independent exposures are coadded (or jointly fit with a fixed WCS
    centroid), each exposure's atmospheric tip-tilt displacement ``(dx_k, dy_k)`` has
    per-axis variance ``sigma_atmo^2`` and spatial correlation ``xi_+(theta) = xi_E + xi_B``.
    The sample variance of the ``N_exp`` displacements broadens the coadd PSF by:
      - ``Delta T_aniso = 2 * (1 - 1 / N_exp) * sigma_atmo^2`` (absorbed in the mean by
        PSF stars if stars and galaxies share the same exposure set, leaving only the
        spatially fluctuating differential term if star interpolation smooths it out).
    The spatially correlated anisotropic jitter shear ``delta e_aniso ~ (dx^2 - dy^2) / T_gal``
    has a 4th-order Gaussian cumulant 2-point correlation:
      - ``xi_shear_aniso(theta) = ((N_exp - 1) / N_exp^2) * (2 / T_gal^2) * (xi_par^2 + xi_perp^2)``
        which for an isotropic spin-1 correlation splits equally between shear E and B modes
        at order ``(sigma_atmo^2 / T_gal)^2 / N_exp``.
    """
    xe = np.asarray(xi_e_arcsec2, dtype=np.float64)
    xb = np.asarray(xi_b_arcsec2, dtype=np.float64)
    xi_tot = np.maximum(xe + xb, 0.0)

    # Coadd PSF trace broadening from multi-epoch relative astrometric scatter
    var_factor = max(1.0 - 1.0 / max(n_exp, 1.0), 0.0)
    delta_t_aniso = 2.0 * var_factor * (sigma_atmo_axis_arcsec ** 2)
    delta_t_over_t_psf = delta_t_aniso / t_psf_arcsec2
    # Worst-case unmodeled multiplicative bias if stars did NOT share the broadening
    # (note: in real coadds PSFEx stars ARE broadened identically, so net bias is much smaller)
    dm_if_unmodeled = -(t_psf_arcsec2 / t_gal_arcsec2) * delta_t_over_t_psf

    # Additive shear RMS per component (in shear g = e / 2) from N_exp independent astrometric realizations:
    # For 2D Gaussian displacement with per-axis variance s^2, Var(S_xx - S_yy) = 4*(N_exp - 1)/N_exp^2 * sigma_atmo^4
    # In distortion e = (M_xx - M_yy)/T_gal, rms(Delta e_1) = 2 * sqrt(N_exp - 1)/N_exp * (sigma_atmo^2 / T_gal)
    # Converting distortion e to weak-lensing shear g = e / 2 gives the exact factor 0.5:
    c_rms_per_axis = (
        np.sqrt(max(n_exp - 1.0, 0.0)) / max(n_exp, 1.0)
        * (sigma_atmo_axis_arcsec ** 2) / t_gal_arcsec2
    )

    # Spatially correlated shear 2-point function (4th-order cumulant of Gaussian vector field, in shear g^2 = e^2 / 4):
    xi_shear_tot = (
        0.25 * (max(n_exp - 1.0, 0.0) / (max(n_exp, 1.0) ** 2))
        * (xi_tot ** 2) / (t_gal_arcsec2 ** 2)
    )
    # Equal E/B split for quadratic spin-2 product of spin-1 vector field
    delta_xi_b = 0.5 * xi_shear_tot

    return {
        "n_exp": float(n_exp),
        "sigma_atmo_axis_arcsec": float(sigma_atmo_axis_arcsec),
        "delta_t_aniso_arcsec2": float(delta_t_aniso),
        "delta_t_over_t_psf": float(delta_t_over_t_psf),
        "dm_if_unmodeled": float(dm_if_unmodeled),
        "additive_shear_rms_per_axis": float(c_rms_per_axis),
        "xi_shear_total": xi_shear_tot,
        "delta_xi_b": delta_xi_b,
        "max_delta_xi_b": float(np.nanmax(delta_xi_b)) if delta_xi_b.size else 0.0,
    }


def propagate_multiepoch_dcr_to_shear(
    sigma_xx: float,
    sigma_yy: float,
    sigma_xy: float,
    bin_stats: dict[str, dict[str, float]],
    k_dcr: float = UNIONS_K_DCR_ARCSEC,
    star_gr_ref: float = UNIONS_STAR_GR_REF,
    t_psf: float = UNIONS_TYPICAL_T_PSF,
) -> dict[str, Any]:
    """Propagate multi-epoch DCR coadd tensor ``Sigma_DCR`` to UNIONS S1-S4 shear biases.

    Parameters
    ----------
    sigma_xx, sigma_yy, sigma_xy : float
        Survey-mean (or stratum-mean) multi-epoch DCR dispersion tensor components
        ``Cov_k[tan(z_k) sin(q_k), tan(z_k) cos(q_k)]``.
    bin_stats : dict
        Per-bin dict keyed by ``"S1".."S4"`` containing:
        - ``mean_gr``: mean galaxy ``(g - r)`` color
        - ``std_gr``: std of galaxy ``(g - r)`` color (so ``<(g-r - gr_ref)^2> = (mean - ref)^2 + std^2``)
        - ``dm_per_dt_over_t_mcal``: multiplicative shear sensitivity ``d(Delta m)/d(Delta T / T_PSF)``
        - ``dm_per_dt_over_t_gs``: genshear multiplicative sensitivity (optional, defaults to mcal)
        - ``t_psf_over_t_gal``: ratio ``T_PSF / T_gal`` for additive shear propagation
    """
    out: dict[str, Any] = {
        "sigma_xx": float(sigma_xx),
        "sigma_yy": float(sigma_yy),
        "sigma_xy": float(sigma_xy),
        "trace_sigma_dcr": float(sigma_xx + sigma_yy),
        "aniso_e1_sigma_dcr": float(sigma_xx - sigma_yy),
        "aniso_e2_sigma_dcr": float(2.0 * sigma_xy),
        "bins": {},
    }

    max_abs_dm_mcal = 0.0
    max_abs_dm_gs = 0.0
    max_abs_dc_mcal = 0.0
    max_abs_dc_gs = 0.0

    for bname, st in bin_stats.items():
        dgr_mean = float(st["mean_gr"]) - float(star_gr_ref)
        dgr_std = float(st.get("std_gr", 0.0))
        # Exact second moment <(Delta(g-r))^2> = (mean Delta(g-r))^2 + Var(g-r)
        mean_dgr2 = dgr_mean ** 2 + dgr_std ** 2
        rms_dgr = float(np.sqrt(mean_dgr2))

        shift = coadd_dcr_moment_shift(
            sigma_xx=sigma_xx,
            sigma_yy=sigma_yy,
            sigma_xy=sigma_xy,
            delta_gr=rms_dgr,
            k_dcr=k_dcr,
            t_psf=t_psf,
        )
        dt_over_t = float(shift.delta_t_over_t)
        de1_psf = float(shift.delta_e1)
        de2_psf = float(shift.delta_e2)

        sens_mcal = float(st["dm_per_dt_over_t_mcal"])
        sens_gs = float(st.get("dm_per_dt_over_t_gs", sens_mcal * 1.05))
        t_ratio = float(st["t_psf_over_t_gal"])
        t_ratio_gs = float(st.get("t_psf_over_t_gal_gs", t_ratio * 1.05))

        dm_mcal = sens_mcal * dt_over_t
        dm_gs = sens_gs * dt_over_t
        # Unmodeled positive PSF distortion Delta e_PSF leaves +0.5 * (T_PSF / T_gal) * Delta e_PSF in shear g = e / 2
        dc1_mcal = 0.5 * t_ratio * de1_psf
        dc2_mcal = 0.5 * t_ratio * de2_psf
        dc1_gs = 0.5 * t_ratio_gs * de1_psf
        dc2_gs = 0.5 * t_ratio_gs * de2_psf

        # Leading-order fractional cosmic shear xi_+ shift: Delta xi_+ / xi_+ ~ 2 * Delta m
        dxip_mcal = 2.0 * dm_mcal
        dxip_gs = 2.0 * dm_gs

        max_abs_dm_mcal = max(max_abs_dm_mcal, abs(dm_mcal))
        max_abs_dm_gs = max(max_abs_dm_gs, abs(dm_gs))
        max_abs_dc_mcal = max(max_abs_dc_mcal, abs(dc1_mcal), abs(dc2_mcal))
        max_abs_dc_gs = max(max_abs_dc_gs, abs(dc1_gs), abs(dc2_gs))

        out["bins"][bname] = {
            "dgr_mean": dgr_mean,
            "dgr_rms": rms_dgr,
            "delta_t_arcsec2": float(shift.delta_t_arcsec2),
            "delta_t_over_t_psf": dt_over_t,
            "delta_e1_psf": de1_psf,
            "delta_e2_psf": de2_psf,
            "dm_metacal": dm_mcal,
            "dm_genshear": dm_gs,
            "dc1_metacal": dc1_mcal,
            "dc2_metacal": dc2_mcal,
            "dc1_genshear": dc1_gs,
            "dc2_genshear": dc2_gs,
            "delta_xip_over_xip_metacal": dxip_mcal,
            "delta_xip_over_xip_genshear": dxip_gs,
            "pass_dm_budget": (abs(dm_mcal) < UNIONS_DM_BUDGET) and (abs(dm_gs) < UNIONS_DM_BUDGET),
            "pass_dc_budget": (
                max(abs(dc1_mcal), abs(dc2_mcal), abs(dc1_gs), abs(dc2_gs)) < UNIONS_DC_BUDGET
            ),
        }

    out["max_abs_dm_metacal"] = max_abs_dm_mcal
    out["max_abs_dm_genshear"] = max_abs_dm_gs
    out["max_abs_dc_metacal"] = max_abs_dc_mcal
    out["max_abs_dc_genshear"] = max_abs_dc_gs
    out["passes_all_unions_budgets"] = (
        max(max_abs_dm_mcal, max_abs_dm_gs) < UNIONS_DM_BUDGET
        and max(max_abs_dc_mcal, max_abs_dc_gs) < UNIONS_DC_BUDGET
    )
    return out


def _measure_hsm_regaus_or_moments(
    gal_img: galsim.Image,
    psf_img: galsim.Image,
) -> tuple[float, float, float, float] | None:
    """Measure HSM REGAUSS shear ``(e1, e2)`` and PSF-corrected moments."""
    try:
        res = galsim.hsm.EstimateShear(gal_img, psf_img, shear_est="REGAUSS", strict=False)
        if res.error_message != "":
            return None
        return float(res.corrected_e1), float(res.corrected_e2), float(res.moments_sigma), float(res.resolution_factor)
    except Exception:
        return None


def simulate_multiepoch_dcr_coadd_vs_joint(
    tanz_sinq_epochs: np.ndarray,
    tanz_cosq_epochs: np.ndarray,
    delta_gr: float = -0.75,
    k_dcr: float = UNIONS_K_DCR_ARCSEC,
    psf_fwhm_arcsec: float = 0.65,
    gal_hlr_arcsec: float = 0.35,
    n_pairs: int = 80,
    g1_true: float = 0.02,
    pix_scale: float = MEGACAM_PIX_SCALE,
    stamp_size: int = 48,
    seed: int = 20261217,
) -> dict[str, Any]:
    """Paired-CRN 5-exposure GalSim verification: coadd vs DCR-shifted coadd vs joint fit.

    Constructs ``N_exp`` synthetic exposures where a blue galaxy (``delta_gr < 0``) is
    shifted in each exposure by ``delta_k = -k_dcr * delta_gr * [tan(z_k) sin(q_k), tan(z_k) cos(q_k)]``
    relative to the red star PSF anchor, and compares:
      1. **coadd_naive**: straight shift-and-add coadd using the unshifted star PSF
         (suffers full multi-epoch DCR broadening & ellipticity anisotropy),
      2. **coadd_dcr_shifted**: per-exposure DCR-shifted resampling before coadding
         (removes multi-epoch DCR smearing),
      3. **joint_single_epoch**: fitting each exposure's stamp separately against its
         exposure PSF and averaging the shear estimates (zero multi-epoch coadd smearing).

    Uses paired 90-degree-rotated noiseless-CRN galaxies (plus small intrinsic ellipticity
    scatter) to measure ``(Delta m, Delta c_1, Delta c_2)`` with sub-``1e-5`` precision.
    """
    rng = np.random.default_rng(seed)
    vx = np.asarray(tanz_sinq_epochs, dtype=np.float64)
    vy = np.asarray(tanz_cosq_epochs, dtype=np.float64)
    n_exp = vx.size

    # Exposure-to-exposure DCR shifts relative to red star frame (arcsec)
    # Subtract mean shift so coadd is centered at (0,0) and only dispersion broadens it
    dx_k = -k_dcr * delta_gr * (vx - np.mean(vx))
    dy_k = -k_dcr * delta_gr * (vy - np.mean(vy))

    psf_base = galsim.Moffat(beta=3.5, fwhm=psf_fwhm_arcsec)
    psf_img = psf_base.drawImage(nx=stamp_size, ny=stamp_size, scale=pix_scale)

    # Analytic prediction for the effective coadd PSF broadening
    sxx, syy, sxy = dcr_dispersion_tensor(vx, vy)
    psf_mom = galsim.hsm.FindAdaptiveMom(psf_img)
    t_psf_meas = 2.0 * (psf_mom.moments_sigma * pix_scale) ** 2
    analytic = coadd_dcr_moment_shift(sxx, syy, sxy, delta_gr=delta_gr, k_dcr=k_dcr, t_psf=t_psf_meas)

    modes = ("coadd_naive", "coadd_dcr_shifted", "joint_single_epoch")
    e1_plus = {m: [] for m in modes}
    e1_minus = {m: [] for m in modes}
    e2_zero = {m: [] for m in modes}

    for _ in range(n_pairs):
        e_int = rng.uniform(0.0, 0.25)
        phi = rng.uniform(0.0, np.pi)
        hlr = gal_hlr_arcsec * rng.uniform(0.85, 1.15)
        for rot in (0.0, 0.5 * np.pi):
            g_base = galsim.Exponential(half_light_radius=hlr).shear(
                g=e_int, beta=(phi + rot) * galsim.radians
            )
            for sign, store_e1 in ((+1.0, e1_plus), (-1.0, e1_minus)):
                g_sheared = g_base.shear(g1=sign * g1_true, g2=0.0)
                obs_base = galsim.Convolve([g_sheared, psf_base])

                # Build N_exp single-exposure stamps
                coadd_naive_arr = np.zeros((stamp_size, stamp_size), dtype=np.float64)
                coadd_dcr_arr = np.zeros((stamp_size, stamp_size), dtype=np.float64)
                se_e1s = []
                se_e2s = []
                for k in range(n_exp):
                    img_k = obs_base.shift(dx=float(dx_k[k]), dy=float(dy_k[k])).drawImage(
                        nx=stamp_size, ny=stamp_size, scale=pix_scale
                    )
                    coadd_naive_arr += img_k.array / n_exp

                    # DCR-shifted resampling removes the known per-exposure DCR offset
                    img_corr = obs_base.drawImage(nx=stamp_size, ny=stamp_size, scale=pix_scale)
                    coadd_dcr_arr += img_corr.array / n_exp

                    # Joint single-epoch fit: each exposure fit with its own centroid
                    r_se = _measure_hsm_regaus_or_moments(img_k, psf_img)
                    if r_se is not None:
                        se_e1s.append(0.5 * r_se[0])  # distortion e -> shear g ~ e/2 for small shear
                        se_e2s.append(0.5 * r_se[1])

                img_naive = galsim.ImageD(coadd_naive_arr, scale=pix_scale)
                img_dcr = galsim.ImageD(coadd_dcr_arr, scale=pix_scale)

                r_naive = _measure_hsm_regaus_or_moments(img_naive, psf_img)
                r_dcr = _measure_hsm_regaus_or_moments(img_dcr, psf_img)
                if r_naive is not None and r_dcr is not None and len(se_e1s) == n_exp:
                    store_e1["coadd_naive"].append(0.5 * r_naive[0])
                    store_e1["coadd_dcr_shifted"].append(0.5 * r_dcr[0])
                    store_e1["joint_single_epoch"].append(float(np.mean(se_e1s)))
                    if sign > 0:
                        e2_zero["coadd_naive"].append(0.5 * r_naive[1])
                        e2_zero["coadd_dcr_shifted"].append(0.5 * r_dcr[1])
                        e2_zero["joint_single_epoch"].append(float(np.mean(se_e2s)))

    # Compute differential bias relative to the zero-DCR-smearing baseline (coadd_dcr_shifted)
    summary: dict[str, Any] = {
        "n_exp": int(n_exp),
        "n_pairs": int(n_pairs),
        "delta_gr": float(delta_gr),
        "sigma_xx": float(sxx),
        "sigma_yy": float(syy),
        "sigma_xy": float(sxy),
        "t_psf_arcsec2": float(t_psf_meas),
        "analytic_delta_t_over_t": float(analytic.delta_t_over_t),
        "analytic_delta_e1_psf": float(analytic.delta_e1),
        "analytic_delta_e2_psf": float(analytic.delta_e2),
        "modes": {},
    }

    # First compute absolute (m, c1, c2) per mode
    raw_mode = {}
    for m in modes:
        ep = np.asarray(e1_plus[m], dtype=np.float64)
        em = np.asarray(e1_minus[m], dtype=np.float64)
        e2 = np.asarray(e2_zero[m], dtype=np.float64)
        g_resp = (ep - em) / (2.0 * g1_true)
        c1_arr = 0.5 * (ep + em)
        raw_mode[m] = {
            "g_resp": g_resp,
            "c1_arr": c1_arr,
            "e2_arr": e2,
            "R_mean": float(np.mean(g_resp)),
            "c1_mean": float(np.mean(c1_arr)),
            "c2_mean": float(np.mean(e2)),
        }

    ref_R = raw_mode["coadd_dcr_shifted"]["R_mean"]
    ref_c1 = raw_mode["coadd_dcr_shifted"]["c1_mean"]
    ref_c2 = raw_mode["coadd_dcr_shifted"]["c2_mean"]

    for m in modes:
        dm_arr = (raw_mode[m]["g_resp"] - raw_mode["coadd_dcr_shifted"]["g_resp"]) / ref_R
        dc1_arr = raw_mode[m]["c1_arr"] - raw_mode["coadd_dcr_shifted"]["c1_arr"]
        dc2_arr = raw_mode[m]["e2_arr"] - raw_mode["coadd_dcr_shifted"]["e2_arr"]
        n_eff = max(len(dm_arr), 1)
        summary["modes"][m] = {
            "delta_m_vs_dcr_shifted": float(np.mean(dm_arr)),
            "delta_m_err": float(np.std(dm_arr) / np.sqrt(n_eff)),
            "delta_c1_vs_dcr_shifted": float(np.mean(dc1_arr)),
            "delta_c1_err": float(np.std(dc1_arr) / np.sqrt(n_eff)),
            "delta_c2_vs_dcr_shifted": float(np.mean(dc2_arr)),
            "delta_c2_err": float(np.std(dc2_arr) / np.sqrt(n_eff)),
            "raw_R": raw_mode[m]["R_mean"],
            "raw_c1": raw_mode[m]["c1_mean"] - ref_c1,
            "raw_c2": raw_mode[m]["c2_mean"] - ref_c2,
        }

    return summary
