"""Emission-line bandpass tomography and Euclid DR1 VIS / seeing-scaling forensics
for DESI DR1 quasars in CFHT MegaCam r.

Decomposes the +0.6%-0.8% high-redshift DESI DR1 quasar PSF size residual isolated in
Curiosity Delta Burst 14 into:
1. Exact MegaCam r bandpass effective wavelength lambda_eff(z) for a QSO power-law +
   broad/narrow emission-line + IGM Ly-alpha forest SED versus a smooth stellar SED at
   the same (g - r) color.
2. Seeing-scaling (1 / T_PSF fixed-angular-size halo vs constant-dT/T multiplicative
   chromaticity) regression with object-clustered standard errors.
3. Euclid DR1 VIS space-based morphology (half-light radius, point-like probability,
   ellipticity, and < 2" companion fraction) comparison against matched stars.

STRICT HARD BLINDING WALL:
- Stars and spectroscopically confirmed quasars ONLY.
- ZERO UNIONS galaxy shear catalogues or unblinded cosmology.
- Strictly Euclid DR1 MER/VIS (ZERO Euclid Q1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .chromatic import chromatic_psf_moments, load_bandpass, sed_photon_weights

__all__ = [
    "QSOEmissionLine",
    "DEFAULT_QSO_LINES",
    "build_qso_composite_sed",
    "igm_lya_transmission",
    "compute_qso_bandpass_tomography",
    "compute_star_powerlaw_lam_eff",
    "predict_chromatic_dt_from_lam_eff",
    "object_clustered_mean_se",
    "SeeingScalingFit",
    "fit_seeing_scaling_decomposition",
    "chord_from_arcsec",
    "radec_to_unit_xyz",
]


@dataclass(frozen=True)
class QSOEmissionLine:
    """Rest-frame quasar emission line specification (Vanden Berk+2001 / Selsing+2016)."""

    name: str
    wave_rest_a: float  # Rest-frame central wavelength [Angstrom]
    ew_rest_a: float  # Rest-frame equivalent width [Angstrom]
    fwhm_kms: float  # Line FWHM [km/s]


# Vanden Berk et al. (2001) + Selsing et al. (2016) composite QSO broad & narrow lines
DEFAULT_QSO_LINES: tuple[QSOEmissionLine, ...] = (
    QSOEmissionLine("Lybeta+OVI", 1033.0, 10.0, 5000.0),
    QSOEmissionLine("Lyalpha", 1215.67, 65.0, 4500.0),
    QSOEmissionLine("NV", 1240.14, 15.0, 4500.0),
    QSOEmissionLine("SiIV+OIV]", 1397.61, 10.0, 4800.0),
    QSOEmissionLine("CIV", 1549.06, 30.0, 4800.0),
    QSOEmissionLine("HeII", 1640.42, 4.0, 3500.0),
    QSOEmissionLine("CIII]", 1908.73, 21.0, 4500.0),
    QSOEmissionLine("FeII_UV1", 2380.0, 22.0, 18000.0),
    QSOEmissionLine("FeII_UV2", 2620.0, 25.0, 18000.0),
    QSOEmissionLine("MgII", 2798.75, 32.0, 4200.0),
    QSOEmissionLine("FeII_UV3", 2950.0, 15.0, 16000.0),
    QSOEmissionLine("[OII]", 3727.0, 2.0, 600.0),
    QSOEmissionLine("Hdelta", 4102.89, 5.0, 3800.0),
    QSOEmissionLine("Hgamma", 4341.68, 12.0, 3800.0),
    QSOEmissionLine("FeII_opt1", 4570.0, 20.0, 16000.0),
    QSOEmissionLine("Hbeta", 4862.68, 46.0, 4000.0),
    QSOEmissionLine("[OIII]4959", 4960.30, 5.0, 600.0),
    QSOEmissionLine("[OIII]5007", 5008.24, 15.0, 600.0),
    QSOEmissionLine("FeII_opt2", 5250.0, 18.0, 16000.0),
    QSOEmissionLine("Halpha", 6564.61, 195.0, 3800.0),
)


def igm_lya_transmission(wave_obs_a: np.ndarray, z: float) -> np.ndarray:
    """Mean intergalactic medium (IGM) Ly-alpha / Ly-beta forest transmission (Madau 1995 / Becker+2013).

    Applies smooth effective optical depth blueward of rest-frame 1215.67 A (Ly-alpha forest)
    and 1025.72 A (Ly-beta), plus Lyman-limit cutoff below 912 A.
    """
    w = np.asarray(wave_obs_a, dtype=np.float64)
    w_rest = w / (1.0 + float(z))
    tau = np.zeros_like(w, dtype=np.float64)

    # Ly-alpha forest (1025.72 < w_rest < 1215.67 A): Becker et al. (2013) empirical tau_eff(z_abs)
    in_lya = (w_rest < 1215.67) & (w_rest > 912.0)
    if np.any(in_lya):
        z_abs = np.maximum(w[in_lya] / 1215.67 - 1.0, 0.0)
        tau_lya = 0.0036 * (1.0 + z_abs) ** 3.46
        tau[in_lya] += tau_lya

    # Ly-beta forest (912 < w_rest < 1025.72 A)
    in_lyb = (w_rest < 1025.72) & (w_rest > 912.0)
    if np.any(in_lyb):
        z_abs_b = np.maximum(w[in_lyb] / 1025.72 - 1.0, 0.0)
        tau[in_lyb] += 0.0017 * (1.0 + z_abs_b) ** 3.46

    # Lyman limit (< 912 A)
    below_ll = w_rest <= 912.0
    if np.any(below_ll):
        tau[below_ll] = 20.0

    return np.exp(-np.clip(tau, 0.0, 50.0))


def build_qso_composite_sed(
    *,
    alpha_nu_uv: float = -0.44,
    alpha_nu_opt: float = -1.50,
    break_wave_a: float = 5000.0,
    ew_scale: float = 1.0,
    lines: tuple[QSOEmissionLine, ...] = DEFAULT_QSO_LINES,
    wave_min_a: float = 800.0,
    wave_max_a: float = 9500.0,
    n_grid: int = 8701,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a rest-frame QSO composite SED (wave_rest_nm, f_lam).

    Continuum follows Vanden Berk et al. (2001): f_nu ~ nu^(alpha_nu) =>
    f_lam ~ lam^(-(2 + alpha_nu)) with a break near 5000 A (where host galaxy light
    reddens the optical composite in low-z quasars, or pure power law when
    alpha_nu_opt == alpha_nu_uv).
    """
    wave_a = np.linspace(wave_min_a, wave_max_a, n_grid, dtype=np.float64)
    beta_uv = -(2.0 + float(alpha_nu_uv))
    beta_opt = -(2.0 + float(alpha_nu_opt))

    # Continuous broken power law normalized to 1 at break_wave_a
    cont = np.where(
        wave_a <= break_wave_a,
        (wave_a / break_wave_a) ** beta_uv,
        (wave_a / break_wave_a) ** beta_opt,
    )

    flam = cont.copy()
    c_kms = 299792.458
    if ew_scale != 0.0:
        for ln in lines:
            sigma_a = ln.wave_rest_a * (ln.fwhm_kms / c_kms) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
            c_at_line = float(np.interp(ln.wave_rest_a, wave_a, cont))
            # Gaussian line with exact integrated equivalent width ew_scale * ew_rest_a
            amp = c_at_line * (ew_scale * ln.ew_rest_a) / (np.sqrt(2.0 * np.pi) * sigma_a)
            flam += amp * np.exp(-0.5 * ((wave_a - ln.wave_rest_a) / sigma_a) ** 2)

    return wave_a / 10.0, flam


def _ab_mag_from_sed(
    wave_obs_nm: np.ndarray,
    flam_obs: np.ndarray,
    bandpass: str,
) -> float:
    """Compute AB magnitude (up to additive zero-point) of an observed-frame SED."""
    bp_nm, bp_t = load_bandpass(bandpass)
    f_i = np.interp(bp_nm, wave_obs_nm, flam_obs, left=0.0, right=0.0)
    # Photon-counting AB flux <f_nu> ~ int f_lam * T * lam dlam / int (T / lam) dlam
    num = float(np.trapezoid(f_i * bp_t * bp_nm, bp_nm))
    den = float(np.trapezoid(bp_t / bp_nm, bp_nm))
    f_nu = max(num / max(den, 1e-30), 1e-30)
    return -2.5 * np.log10(f_nu)


def compute_star_powerlaw_lam_eff(
    gr_colors: np.ndarray,
    *,
    bandpass_r: str = "cfht_megacam-r",
    bandpass_g: str = "cfht_megacam-g",
) -> np.ndarray:
    """Effective wavelength [nm] in MegaCam r for a smooth power-law SED matching (g - r)."""
    bp_r_nm, bp_r_t = load_bandpass(bandpass_r)
    bp_g_nm, bp_g_t = load_bandpass(bandpass_g)

    lam_g_eff = float(np.trapezoid(bp_g_nm * bp_g_t, bp_g_nm) / np.trapezoid(bp_g_t, bp_g_nm))
    lam_r_eff = float(np.trapezoid(bp_r_nm * bp_r_t, bp_r_nm) / np.trapezoid(bp_r_t, bp_r_nm))

    # Build exact monotonic lookup table from power-law index beta -> (g - r) and lam_eff_r
    betas = np.linspace(-5.0, 5.0, 401)
    gr_tab = np.empty_like(betas)
    lam_tab = np.empty_like(betas)
    wave_nm = np.linspace(min(bp_g_nm[0], bp_r_nm[0]) - 10.0, max(bp_g_nm[-1], bp_r_nm[-1]) + 10.0, 1200)
    for i, beta in enumerate(betas):
        flam = (wave_nm / lam_r_eff) ** beta
        mg = _ab_mag_from_sed(wave_nm, flam, bandpass_g)
        mr = _ab_mag_from_sed(wave_nm, flam, bandpass_r)
        gr_tab[i] = mg - mr
        lnodes, w = sed_photon_weights(wave_nm, flam, bandpass_r, n_lam=25, redshift=0.0)
        lam_tab[i] = float(np.sum(w * lnodes))

    order = np.argsort(gr_tab)
    return np.interp(np.asarray(gr_colors, dtype=np.float64), gr_tab[order], lam_tab[order])


def predict_chromatic_dt_from_lam_eff(
    lam_eff_nm: np.ndarray,
    lam_ref_nm: float,
    *,
    alpha_eff: float = -0.4293014481554305,
    dcr_var_excess_rel: np.ndarray | float = 0.0,
) -> np.ndarray:
    """Zero-free-parameter chromatic size residual dT/T = (lam_eff / lam_ref)^(2*alpha_eff) - 1 + dcr."""
    lam = np.asarray(lam_eff_nm, dtype=np.float64)
    return (lam / float(lam_ref_nm)) ** (2.0 * float(alpha_eff)) - 1.0 + np.asarray(
        dcr_var_excess_rel, dtype=np.float64
    )


def compute_qso_bandpass_tomography(
    z_grid: np.ndarray,
    *,
    alpha_eff: float = -0.4293014481554305,
    lam_star_ref_nm: float = 640.0,
    fwhm_ref_arcsec: float = 0.69,
    zenith_deg: float = 35.0,
    alpha_nu_uv: float = -0.44,
    alpha_nu_opt: float = -0.44,
    ew_scale: float = 1.0,
    include_igm: bool = True,
    bandpass_r: str = "cfht_megacam-r",
    bandpass_g: str = "cfht_megacam-g",
    bandpass_i: str = "cfht_megacam-i",
) -> dict[str, np.ndarray]:
    """Compute exact MegaCam r bandpass effective wavelength lambda_eff(z) and chromatic dT/T(z)
    for a QSO composite SED across redshift z_grid, alongside a continuum-only (EW=0) baseline
    and a smooth stellar power-law SED at the same synthetic (g - r).

    Uses ``narcissus.images.psf.chromatic`` (``sed_photon_weights`` and ``chromatic_psf_moments``)
    so MegaCam r throughput, emission-line photon weights, and Maunakea DCR variance are exact.
    """
    z_arr = np.asarray(z_grid, dtype=np.float64)
    w_rest_nm, flam_qso = build_qso_composite_sed(
        alpha_nu_uv=alpha_nu_uv,
        alpha_nu_opt=alpha_nu_opt,
        ew_scale=ew_scale,
    )
    _, flam_cont = build_qso_composite_sed(
        alpha_nu_uv=alpha_nu_uv,
        alpha_nu_opt=alpha_nu_opt,
        ew_scale=0.0,
    )

    n = len(z_arr)
    lam_eff_qso = np.empty(n, dtype=np.float64)
    lam_eff_cont = np.empty(n, dtype=np.float64)
    dt_qso_total = np.empty(n, dtype=np.float64)
    dt_cont_total = np.empty(n, dtype=np.float64)
    dcr_var_qso = np.empty(n, dtype=np.float64)
    syn_gr = np.empty(n, dtype=np.float64)
    syn_ri = np.empty(n, dtype=np.float64)

    # Reference star DCR variance (smooth flat-ish star at lam_star_ref_nm)
    bp_r_nm, _ = load_bandpass(bandpass_r)
    w_ref_grid = np.linspace(bp_r_nm[0] - 5.0, bp_r_nm[-1] + 5.0, 500)
    # Match a smooth power law to lam_star_ref_nm via simple scan
    betas_ref = np.linspace(-3.0, 4.0, 141)
    lams_ref = []
    for b in betas_ref:
        ln, pw = sed_photon_weights(w_ref_grid, (w_ref_grid / lam_star_ref_nm) ** b, bandpass_r, n_lam=25)
        lams_ref.append(float(np.sum(pw * ln)))
    b_ref = float(np.interp(lam_star_ref_nm, lams_ref, betas_ref))
    ln_ref, pw_ref = sed_photon_weights(
        w_ref_grid, (w_ref_grid / lam_star_ref_nm) ** b_ref, bandpass_r, n_lam=25
    )
    mom_ref = chromatic_psf_moments(
        ln_ref,
        pw_ref,
        fwhm_ref_arcsec=fwhm_ref_arcsec,
        lam_ref_nm=lam_star_ref_nm,
        seeing_alpha=alpha_eff,
        zenith_deg=zenith_deg,
        pressure_kpa=61.5,  # Maunakea 4200 m
        temp_k=275.15,
        h2o_pressure_kpa=0.35,
    )

    for i, z in enumerate(z_arr):
        w_obs_nm = w_rest_nm * (1.0 + z)
        trans_igm = igm_lya_transmission(w_obs_nm * 10.0, z) if include_igm else np.ones_like(w_obs_nm)
        f_obs_qso = flam_qso * trans_igm
        f_obs_cont = flam_cont * trans_igm

        ln_q, pw_q = sed_photon_weights(w_obs_nm, f_obs_qso, bandpass_r, n_lam=35, redshift=0.0)
        ln_c, pw_c = sed_photon_weights(w_obs_nm, f_obs_cont, bandpass_r, n_lam=35, redshift=0.0)

        mom_q = chromatic_psf_moments(
            ln_q,
            pw_q,
            fwhm_ref_arcsec=fwhm_ref_arcsec,
            lam_ref_nm=lam_star_ref_nm,
            seeing_alpha=alpha_eff,
            zenith_deg=zenith_deg,
            pressure_kpa=61.5,
            temp_k=275.15,
            h2o_pressure_kpa=0.35,
        )
        mom_c = chromatic_psf_moments(
            ln_c,
            pw_c,
            fwhm_ref_arcsec=fwhm_ref_arcsec,
            lam_ref_nm=lam_star_ref_nm,
            seeing_alpha=alpha_eff,
            zenith_deg=zenith_deg,
            pressure_kpa=61.5,
            temp_k=275.15,
            h2o_pressure_kpa=0.35,
        )

        lam_eff_qso[i] = mom_q.lam_eff_nm
        lam_eff_cont[i] = mom_c.lam_eff_nm
        dt_qso_total[i] = mom_q.total_t_rel / mom_ref.total_t_rel - 1.0
        dt_cont_total[i] = mom_c.total_t_rel / mom_ref.total_t_rel - 1.0
        dcr_var_qso[i] = mom_q.dcr_var_arcsec2

        mg = _ab_mag_from_sed(w_obs_nm, f_obs_qso, bandpass_g)
        mr = _ab_mag_from_sed(w_obs_nm, f_obs_qso, bandpass_r)
        mi = _ab_mag_from_sed(w_obs_nm, f_obs_qso, bandpass_i)
        syn_gr[i] = mg - mr
        syn_ri[i] = mr - mi

    lam_eff_star_at_gr = compute_star_powerlaw_lam_eff(syn_gr, bandpass_r=bandpass_r, bandpass_g=bandpass_g)
    dt_star_at_gr = predict_chromatic_dt_from_lam_eff(
        lam_eff_star_at_gr, lam_star_ref_nm, alpha_eff=alpha_eff
    )

    return {
        "z": z_arr,
        "lam_eff_qso_nm": lam_eff_qso,
        "lam_eff_cont_nm": lam_eff_cont,
        "lam_eff_star_at_gr_nm": lam_eff_star_at_gr,
        "delta_lam_line_nm": lam_eff_qso - lam_eff_cont,
        "delta_lam_vs_star_nm": lam_eff_qso - lam_eff_star_at_gr,
        "dt_qso_total": dt_qso_total,
        "dt_cont_total": dt_cont_total,
        "dt_star_at_gr": dt_star_at_gr,
        "dt_line_jump": dt_qso_total - dt_cont_total,
        "dcr_var_qso_arcsec2": dcr_var_qso,
        "syn_gr": syn_gr,
        "syn_ri": syn_ri,
    }


def object_clustered_mean_se(
    y: np.ndarray, obj_id: np.ndarray
) -> tuple[float, float, int, int]:
    """Mean and object-clustered standard error accounting for multi-exposure repeats."""
    y_arr = np.asarray(y, dtype=np.float64)
    oid = np.asarray(obj_id)
    n = len(y_arr)
    if n < 2:
        return float("nan"), float("nan"), int(n), int(len(np.unique(oid))) if n > 0 else 0
    mu = float(np.mean(y_arr))
    _, inv = np.unique(oid, return_inverse=True)
    g = int(np.max(inv) + 1)
    if g < 2:
        return mu, float(np.std(y_arr, ddof=1) / np.sqrt(n)), int(n), g
    s = np.bincount(inv, weights=y_arr - mu)
    se = float(np.sqrt(g / (g - 1.0) * np.sum(s * s)) / n)
    return mu, se, int(n), g


@dataclass(frozen=True)
class SeeingScalingFit:
    """Result of fitting dT/T_resid = a_mult + T_host / T_PSF across seeing bins."""

    a_mult: float
    a_mult_se: float
    t_host_arcsec2: float
    t_host_se_arcsec2: float
    corr_a_t: float
    chi2_joint: float
    dof_joint: int
    # Nested pure-multiplicative model (T_host = 0)
    a_only: float
    a_only_se: float
    chi2_mult_only: float
    dof_mult_only: int
    # Nested pure-fixed-halo model (a_mult = 0)
    t_only_arcsec2: float
    t_only_se_arcsec2: float
    chi2_halo_only: float
    dof_halo_only: int
    # Physical angular size estimates from t_only (and joint t_host if > 0)
    fwhm_equiv_halo_only_arcsec: float
    fwhm_equiv_joint_arcsec: float
    delta_chi2_halo_vs_mult: float


def fit_seeing_scaling_decomposition(
    t_psf_bins: np.ndarray,
    dt_resid_bins: np.ndarray,
    dt_resid_se_bins: np.ndarray,
) -> SeeingScalingFit:
    """Fit ``dT/T_resid = a_mult + T_host / T_PSF`` by exact WLS across seeing bins.

    Distinguishes:
    - Fixed-angular-size physical halo/host (``delta_T = T_host = const``, ``dT/T ~ 1/T_PSF``)
    - Multiplicative chromatic/atmospheric offset (``dT/T = a_mult = const``)
    """
    tp = np.asarray(t_psf_bins, dtype=np.float64)
    y = np.asarray(dt_resid_bins, dtype=np.float64)
    se = np.asarray(dt_resid_se_bins, dtype=np.float64)
    ok = np.isfinite(tp) & (tp > 0) & np.isfinite(y) & np.isfinite(se) & (se > 0)
    tp, y, se = tp[ok], y[ok], se[ok]
    if len(tp) < 3:
        raise ValueError(f"need at least 3 valid seeing bins, got {len(tp)}")

    w = 1.0 / (se * se)
    inv_tp = 1.0 / tp

    # Joint 2-parameter WLS: X = [1, 1/T_PSF]
    xmat = np.column_stack([np.ones_like(inv_tp), inv_tp])
    xtwx = xmat.T @ (w[:, None] * xmat)
    cov = np.linalg.inv(xtwx)
    beta = cov @ (xmat.T @ (w * y))
    a_mult, t_host = float(beta[0]), float(beta[1])
    a_se = float(np.sqrt(cov[0, 0]))
    t_se = float(np.sqrt(cov[1, 1]))
    corr = float(cov[0, 1] / max(a_se * t_se, 1e-30))
    chi2_joint = float(np.sum(w * (y - xmat @ beta) ** 2))
    dof_joint = int(len(tp) - 2)

    # Pure multiplicative (T_host = 0)
    a_only = float(np.sum(w * y) / np.sum(w))
    a_only_se = float(1.0 / np.sqrt(np.sum(w)))
    chi2_mult = float(np.sum(w * (y - a_only) ** 2))
    dof_mult = int(len(tp) - 1)

    # Pure fixed-angular-size halo (a_mult = 0)
    t_only = float(np.sum(w * inv_tp * y) / np.sum(w * inv_tp * inv_tp))
    t_only_se = float(1.0 / np.sqrt(np.sum(w * inv_tp * inv_tp)))
    chi2_halo = float(np.sum(w * (y - t_only * inv_tp) ** 2))
    dof_halo = int(len(tp) - 1)

    # Gaussian-equivalent FWHM = sqrt(4 * ln(2) * T_host)
    fwhm_halo_only = float(np.sqrt(4.0 * np.log(2.0) * max(t_only, 0.0)))
    fwhm_joint = float(np.sqrt(4.0 * np.log(2.0) * max(t_host, 0.0)))

    return SeeingScalingFit(
        a_mult=a_mult,
        a_mult_se=a_se,
        t_host_arcsec2=t_host,
        t_host_se_arcsec2=t_se,
        corr_a_t=corr,
        chi2_joint=chi2_joint,
        dof_joint=dof_joint,
        a_only=a_only,
        a_only_se=a_only_se,
        chi2_mult_only=chi2_mult,
        dof_mult_only=dof_mult,
        t_only_arcsec2=t_only,
        t_only_se_arcsec2=t_only_se,
        chi2_halo_only=chi2_halo,
        dof_halo_only=dof_halo,
        fwhm_equiv_halo_only_arcsec=fwhm_halo_only,
        fwhm_equiv_joint_arcsec=fwhm_joint,
        delta_chi2_halo_vs_mult=float(chi2_mult - chi2_halo),
    )


def chord_from_arcsec(arcsec: float) -> float:
    """Euclidean chord length on the unit sphere corresponding to angular separation [arcsec]."""
    rad = np.deg2rad(float(arcsec) / 3600.0)
    return float(2.0 * np.sin(0.5 * rad))


def radec_to_unit_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    """Convert ICRS (RA, Dec) in degrees to (N, 3) unit Cartesian vectors."""
    ra = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))
    cdec = np.cos(dec)
    return np.column_stack([cdec * np.cos(ra), cdec * np.sin(ra), np.sin(dec)])
