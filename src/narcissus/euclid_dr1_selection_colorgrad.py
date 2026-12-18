"""Euclid DR1-only selection-response (R_shear + R_sel) decomposition and bulge-disk
color-gradient shear bias utilities for UNIONS.

Strictly blind single-object photometry/morphology and mock image-simulation utilities:
- Uses Euclid DR1 MER/VIS/NISP exclusively (NEVER Euclid Q1).
- NEVER computes real-data galaxy-galaxy E-mode shear auto-spectra (xi_pm, E_n, C_ell^EE) or cosmology.
- Decomposes total ensemble shear response R_tot = R_shear + R_sel under shear-dependent
  detection, SNR, size-ratio (T_gal / T_PSF), and ellipticity selection cuts for:
    (1) co-sheared physical same-z pairs vs differentially sheared chance projections;
    (2) Euclid DR1 space-resolved morphology vs narcissus.population priors.
- Quantifies empirical bulge vs disk radial color gradients from UNIONS GAaP multi-aperture
  photometry (0.7" vs 1.0") and Euclid DR1 VIS/NIR morphology (n_VIS, n_NIR, VIS-H), and
  propagates them through a chromatic MegaCam r-band PSF (Kolmogorov lambda^-0.2 seeing +
  Maunakea DCR) in 90-degree CRN GalSim simulations to measure Delta m_colorgrad(S1..S4).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .euclid_dr1_morphology import (
    _make_galaxy_profile,
    _measure_hsm_shear,
    _weighted_quantile,
    sersic_n_to_bulge_fraction,
)

__all__ = [
    "SelectionCuts",
    "BranchResponseSummary",
    "SelectionBlendResponseResult",
    "MorphologySelectionBiasResult",
    "ColorGradientBiasResult",
    "summarize_color_gradient_stratum",
    "fit_color_vs_bulge_fraction",
    "estimate_gaap_aperture_dilution",
    "build_megacam_r_bandpass_grid",
    "sed_from_gr_color",
    "make_chromatic_megacam_r_psf",
    "compute_selection_response_from_branches",
    "simulate_selection_and_shear_blend_response",
    "combine_dr1_blend_selection_bias",
    "simulate_morphology_selection_and_shear_bias",
    "simulate_color_gradient_shear_bias",
]


# ---------------------------------------------------------------------------
# 1. Empirical Euclid DR1 x UNIONS Radial Color-Gradient Census Utilities
# ---------------------------------------------------------------------------


def _weighted_mean_se(values: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """Weighted mean and Kish effective-N standard error on finite positive-weight samples."""
    ok = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if np.sum(ok) < 2:
        return float("nan"), float("nan")
    v = values[ok]
    w = weights[ok]
    wsum = float(np.sum(w))
    mean = float(np.sum(w * v) / wsum)
    var = float(np.sum(w * (v - mean) ** 2) / wsum)
    n_eff = (wsum * wsum) / float(np.sum(w * w))
    se = float(np.sqrt(var / max(n_eff, 1.0)))
    return mean, se


def summarize_color_gradient_stratum(
    mask: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    g_minus_r: np.ndarray | None = None,
    r_minus_i: np.ndarray | None = None,
    g_minus_i: np.ndarray | None = None,
    vis_minus_h: np.ndarray | None = None,
    y_minus_h: np.ndarray | None = None,
    d_gr_07_10: np.ndarray | None = None,
    d_ri_07_10: np.ndarray | None = None,
    d_gi_07_10: np.ndarray | None = None,
    d_iz_07_10: np.ndarray | None = None,
    n_vis: np.ndarray | None = None,
    n_nir: np.ndarray | None = None,
    clip_abs_grad: float = 1.5,
) -> dict[str, Any]:
    """Summarize integrated colors, GAaP 0.7\"-1.0\" radial color gradients, and n_NIR - n_VIS."""
    m = np.asarray(mask, dtype=bool)
    n_tot = int(np.sum(m))
    if weights is None:
        w = np.ones(len(m), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)

    out: dict[str, Any] = {"n_total": n_tot}
    if n_tot < 10:
        return out

    def _add_scalar(name: str, arr: np.ndarray | None, clip_lo: float, clip_hi: float) -> None:
        if arr is None:
            return
        a = np.asarray(arr, dtype=np.float64)
        ok = m & np.isfinite(a) & (a > clip_lo) & (a < clip_hi) & np.isfinite(w) & (w > 0.0)
        n_ok = int(np.sum(ok))
        if n_ok < 10:
            out[name] = {"n": n_ok}
            return
        mean, se = _weighted_mean_se(a[ok], w[ok])
        q25, q50, q75 = _weighted_quantile(a[ok], w[ok], [0.25, 0.50, 0.75])
        out[name] = {
            "n": n_ok,
            "mean_w": mean,
            "se_w": se,
            "med_w": q50,
            "iqr_w": [q25, q75],
        }

    _add_scalar("g_minus_r", g_minus_r, -2.0, 5.0)
    _add_scalar("r_minus_i", r_minus_i, -2.0, 5.0)
    _add_scalar("g_minus_i", g_minus_i, -2.0, 6.0)
    _add_scalar("vis_minus_h", vis_minus_h, -3.0, 6.0)
    _add_scalar("y_minus_h", y_minus_h, -3.0, 5.0)

    _add_scalar("d_gr_07_10", d_gr_07_10, -clip_abs_grad, clip_abs_grad)
    _add_scalar("d_ri_07_10", d_ri_07_10, -clip_abs_grad, clip_abs_grad)
    _add_scalar("d_gi_07_10", d_gi_07_10, -clip_abs_grad, clip_abs_grad)
    _add_scalar("d_iz_07_10", d_iz_07_10, -clip_abs_grad, clip_abs_grad)

    if n_vis is not None and n_nir is not None:
        nv = np.asarray(n_vis, dtype=np.float64)
        nn = np.asarray(n_nir, dtype=np.float64)
        ok_n = (
            m
            & np.isfinite(nv)
            & np.isfinite(nn)
            & (nv > 0.31)
            & (nv < 7.95)
            & (nn > 0.31)
            & (nn < 7.95)
            & np.isfinite(w)
            & (w > 0.0)
        )
        n_ok = int(np.sum(ok_n))
        if n_ok >= 10:
            dn = nn[ok_n] - nv[ok_n]
            mean_dn, se_dn = _weighted_mean_se(dn, w[ok_n])
            q25, q50, q75 = _weighted_quantile(dn, w[ok_n], [0.25, 0.50, 0.75])
            mean_v, _ = _weighted_mean_se(nv[ok_n], w[ok_n])
            mean_ir, _ = _weighted_mean_se(nn[ok_n], w[ok_n])
            out["dn_nir_minus_vis"] = {
                "n": n_ok,
                "mean_w": mean_dn,
                "se_w": se_dn,
                "med_w": q50,
                "iqr_w": [q25, q75],
                "mean_n_vis": mean_v,
                "mean_n_nir": mean_ir,
            }
        else:
            out["dn_nir_minus_vis"] = {"n": n_ok}

    return out


def fit_color_vs_bulge_fraction(
    sersic_n: np.ndarray,
    color: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    clip_lo: float = -2.0,
    clip_hi: float = 5.0,
) -> dict[str, float | int]:
    """Fit weighted linear relation color = c_disk + delta_c_BD * (B/T) using DR1 Sersic index.

    Also computes the direct nonparametric contrast between DR1 bulge-dominated (n >= 2.5)
    and disk-dominated (n < 1.5) galaxies.
    """
    n_ser = np.asarray(sersic_n, dtype=np.float64)
    col = np.asarray(color, dtype=np.float64)
    w = np.ones_like(col) if weights is None else np.asarray(weights, dtype=np.float64)

    ok = (
        np.isfinite(n_ser)
        & (n_ser >= 0.29)
        & (n_ser <= 8.05)
        & np.isfinite(col)
        & (col > clip_lo)
        & (col < clip_hi)
        & np.isfinite(w)
        & (w > 0.0)
    )
    if np.sum(ok) < 20:
        return {"n": int(np.sum(ok))}

    bt = sersic_n_to_bulge_fraction(n_ser[ok])
    c = col[ok]
    ws = w[ok]
    wsum = float(np.sum(ws))
    bt_bar = float(np.sum(ws * bt) / wsum)
    c_bar = float(np.sum(ws * c) / wsum)
    var_bt = float(np.sum(ws * (bt - bt_bar) ** 2) / wsum)
    if var_bt < 1e-10:
        return {"n": int(np.sum(ok))}

    slope = float(np.sum(ws * (bt - bt_bar) * (c - c_bar)) / (wsum * var_bt))
    intercept = c_bar - slope * bt_bar
    resid = c - (intercept + slope * bt)
    # Sandwich variance estimator for weighted OLS
    num = float(np.sum((ws * (bt - bt_bar) * resid) ** 2))
    den = (wsum * var_bt) ** 2
    slope_se = float(np.sqrt(num / max(den, 1e-30)))

    m_disk = n_ser[ok] < 1.5
    m_bulge = n_ser[ok] >= 2.5
    c_disk_m, c_disk_se = _weighted_mean_se(c[m_disk], ws[m_disk])
    c_bulge_m, c_bulge_se = _weighted_mean_se(c[m_bulge], ws[m_bulge])
    dc_bd = c_bulge_m - c_disk_m
    dc_bd_se = float(np.hypot(c_bulge_se, c_disk_se))

    return {
        "n": int(np.sum(ok)),
        "c_disk_intercept": float(intercept),
        "delta_c_bd_slope": slope,
        "delta_c_bd_slope_se": slope_se,
        "c_disk_lt1p5_mean": c_disk_m,
        "c_bulge_ge2p5_mean": c_bulge_m,
        "delta_c_bulge_minus_disk": float(dc_bd),
        "delta_c_bulge_minus_disk_se": dc_bd_se,
    }


def estimate_gaap_aperture_dilution(
    hlr_arcsec: float,
    bulge_frac: float,
    *,
    gaap_sigma_inner: float = 0.7 / 2.35482,
    gaap_sigma_outer: float = 1.0 / 2.35482,
    psf_sigma: float = 0.70 / 2.35482,
    bulge_hlr_scale: float = 0.65,
    disk_hlr_scale: float = 1.18,
) -> float:
    """Compute the dilution factor k_ap = Delta(c)_{inner-outer} / Delta(c)_{bulge-disk}
    for a Gaussian-PSF-convolved two-component bulge+disk galaxy measured in two circular
    Gaussian apertures (GAaP).

    Uses a radial Gaussian-mixture approximation for the PSF-convolved bulge and disk
    second-moment widths:
        f_comp(sigma_ap) = sigma_ap^2 / (sigma_ap^2 + sigma_psf^2 + sigma_comp^2)
    which is exact for Gaussian profiles and accurate to ~15% for Sersic profiles, giving
    a clean, deterministic calibration of how strongly finite seeing + aperture overlap
    dilutes the true internal bulge-minus-disk color contrast.
    """
    bt = float(np.clip(bulge_frac, 0.0, 1.0))
    if bt <= 1e-4 or bt >= 1.0 - 1e-4:
        return 0.0
    # Convert half-light radii to equivalent Gaussian sigma (hlr / 1.1774)
    sig_b = (bulge_hlr_scale * max(hlr_arcsec, 0.05)) / 1.17741
    sig_d = (disk_hlr_scale * max(hlr_arcsec, 0.05)) / 1.17741

    def _bulge_flux_frac(sig_ap: float) -> float:
        wb = sig_ap**2 / (sig_ap**2 + psf_sigma**2 + sig_b**2)
        wd = sig_ap**2 / (sig_ap**2 + psf_sigma**2 + sig_d**2)
        fb = bt * wb
        fd = (1.0 - bt) * wd
        return fb / max(fb + fd, 1e-12)

    fb_in = _bulge_flux_frac(gaap_sigma_inner)
    fb_out = _bulge_flux_frac(gaap_sigma_outer)
    return float(max(fb_in - fb_out, 0.0))


# ---------------------------------------------------------------------------
# 2. Chromatic MegaCam r-Band PSF + DCR & Color-Gradient Shear Bias Simulator
# ---------------------------------------------------------------------------


def build_megacam_r_bandpass_grid(n_lam: int = 15) -> tuple[np.ndarray, np.ndarray]:
    """Return wavelength grid (nm) and normalized MegaCam r-band throughput T(lambda).

    Uses ``speclite`` ``cfht_megacam-r`` when installed, falling back to an accurate smooth
    trapezoidal MegaCam r3 throughput (555–695 nm, lambda_eff ~ 625 nm) otherwise.
    """
    n_pts = max(int(n_lam), 5)
    try:
        import speclite.filters as spf

        filt = spf.load_filter("cfht_megacam-r")
        lam_all = np.asarray(filt.wavelength, dtype=np.float64) / 10.0  # Angstrom -> nm
        t_all = np.asarray(filt.response, dtype=np.float64)
        mask = t_all > 0.01 * np.max(t_all)
        lam_min, lam_max = float(lam_all[mask][0]), float(lam_all[mask][-1])
        lam = np.linspace(lam_min, lam_max, n_pts)
        trans = np.interp(lam, lam_all, t_all)
    except Exception:
        lam = np.linspace(555.0, 695.0, n_pts)
        # Smooth super-Gaussian approximation to CFHT MegaCam r3 filter
        trans = np.exp(-0.5 * ((lam - 625.0) / 56.0) ** 8)
    trans = np.maximum(trans, 0.0)
    trans /= np.trapezoid(trans, lam)
    return lam, trans


def sed_from_gr_color(
    lam_nm: np.ndarray,
    gr_color: float,
    *,
    lam_g_nm: float = 477.0,
    lam_r_nm: float = 625.0,
) -> np.ndarray:
    """Photon-rate SED dN/dlambda proportional to f_nu(lambda) / lambda matching a given AB (g - r).

    For power-law f_nu(lambda) = (lambda / lam_r)^alpha:
        g - r = -2.5 log10(f_nu(lam_g) / f_nu(lam_r)) = 2.5 * alpha * log10(lam_r / lam_g)
        => alpha = (g - r) / (2.5 * log10(lam_r / lam_g)).
    Since photon flux density per unit wavelength is f_lambda / (h c / lambda) ~ f_nu / lambda,
    the photon weight per unit lambda is (lambda / lam_r)^(alpha - 1).
    """
    lam = np.asarray(lam_nm, dtype=np.float64)
    alpha = float(gr_color) / (2.5 * np.log10(lam_r_nm / lam_g_nm))
    return (lam / lam_r_nm) ** (alpha - 1.0)


def make_chromatic_megacam_r_psf(
    galsim_mod: Any,
    gr_color: float,
    *,
    psf_fwhm_arcsec: float = 0.70,
    psf_beta: float = 3.5,
    lam_ref_nm: float = 625.0,
    kolmogorov_alpha: float = -0.2,
    zenith_deg: float = 35.0,
    parallactic_rad: float = 0.0,
    include_seeing_chrom: bool = True,
    include_dcr: bool = True,
    pressure_kpa: float = 61.5,
    temp_k: float = 275.0,
    n_lam: int = 15,
) -> Any:
    """Build exact bandpass-integrated chromatic MegaCam r-band PSF GSObject for a given (g - r).

    Combines wavelength-dependent atmospheric seeing FWHM(lambda) = FWHM_0 * (lambda / lam_ref)^alpha
    and Maunakea differential chromatic refraction R(lambda) - R(lam_ref) along parallactic_rad.
    """
    lam, trans = build_megacam_r_bandpass_grid(n_lam=n_lam)
    sed = sed_from_gr_color(lam, gr_color)
    dlam = np.gradient(lam)
    weights = trans * sed * dlam
    weights = np.maximum(weights, 0.0)
    weights /= np.sum(weights)

    if include_dcr and zenith_deg > 1e-3:
        z_ang = zenith_deg * galsim_mod.degrees
        r_ref = galsim_mod.dcr.get_refraction(
            lam_ref_nm, z_ang, pressure=pressure_kpa, temperature=temp_k, H2O_pressure=0.1
        )
        r_lam = np.array(
            [
                galsim_mod.dcr.get_refraction(
                    float(l_nm), z_ang, pressure=pressure_kpa, temperature=temp_k, H2O_pressure=0.1
                )
                for l_nm in lam
            ],
            dtype=np.float64,
        )
        # Refraction shift in arcsec along parallactic angle
        shift_arcsec = np.degrees(r_lam - r_ref) * 3600.0
    else:
        shift_arcsec = np.zeros_like(lam)

    # Subtract flux-weighted mean centroid shift? NO: keep absolute DCR centroid relative to lam_ref
    # so bulge and disk at different colors have their true relative DCR astrometric offset!
    c_p = float(np.cos(parallactic_rad))
    s_p = float(np.sin(parallactic_rad))

    comps = []
    for l_nm, w_l, sh_l in zip(lam, weights, shift_arcsec):
        if w_l <= 0.0:
            continue
        fwhm_l = (
            psf_fwhm_arcsec * (float(l_nm) / lam_ref_nm) ** kolmogorov_alpha
            if include_seeing_chrom
            else psf_fwhm_arcsec
        )
        m = galsim_mod.Moffat(beta=psf_beta, fwhm=fwhm_l, flux=float(w_l))
        if abs(sh_l) > 1e-9:
            m = m.shift(float(sh_l) * c_p, float(sh_l) * s_p)
        comps.append(m)
    return galsim_mod.Add(comps)


@dataclass(frozen=True)
class ColorGradientBiasResult:
    """90-degree CRN MegaCam r-band chromatic PSF and radial color-gradient shear bias."""

    shear_est: str
    n_requested: int
    n_measured: int
    pass_rate: float
    delta_gr_bd_input: float
    star_gr_ref: float
    zenith_deg: float
    m_achrom: float
    m_achrom_err: float
    m_no_cg: float
    m_no_cg_err: float
    m_cg_seeing: float
    m_cg_seeing_err: float
    m_cg_dcr_single: float
    m_cg_dcr_single_err: float
    m_cg_full_single: float
    m_cg_full_single_err: float
    m_cg_full_coadd: float
    m_cg_full_coadd_err: float
    # Pure radial color-gradient biases (relative to matched integrated-color galaxy no_cg)
    dm_colorgrad_seeing: float
    dm_colorgrad_seeing_err: float
    dm_colorgrad_dcr_single: float
    dm_colorgrad_dcr_single_err: float
    dm_colorgrad_full_single: float
    dm_colorgrad_full_single_err: float
    dm_colorgrad_full_coadd: float
    dm_colorgrad_full_coadd_err: float
    # Integrated galaxy-vs-star color mismatch bias (no_cg - achrom)
    dm_gal_star_color: float
    dm_gal_star_color_err: float
    # Total chromatic bias (cg_full_coadd - achrom)
    dm_chrom_total_coadd: float
    dm_chrom_total_coadd_err: float


def simulate_color_gradient_shear_bias(
    hlr_arcsec: np.ndarray,
    sersic_n: np.ndarray,
    e_mag: np.ndarray,
    gal_gr_color: np.ndarray,
    *,
    delta_gr_bd: float = 0.45,
    star_gr_ref: float = 0.65,
    snr: np.ndarray | float = 25.0,
    shear_est: str = "REGAUSS",
    psf_fwhm_arcsec: float = 0.70,
    psf_beta: float = 3.5,
    kolmogorov_alpha: float = -0.2,
    zenith_deg: float = 35.0,
    n_coadd_epochs: int = 4,
    pixel_scale_arcsec: float = 0.187,
    stamp_size: int = 48,
    shear_step: float = 0.02,
    t_ratio_min: float = 0.50,
    seed: int = 2026,
) -> ColorGradientBiasResult:
    """Exact 90-degree CRN GalSim simulation of MegaCam r-band bulge-disk color-gradient shear bias.

    For each galaxy with bulge-to-total fraction B/T = sersic_n_to_bulge_fraction(n) and integrated
    color c_gal = (g - r):
        c_bulge = c_gal + (1 - B/T) * delta_gr_bd
        c_disk  = c_gal - (B/T) * delta_gr_bd
    so that the flux-weighted integrated color is preserved exactly: B/T * c_bulge + (1 - B/T) * c_disk = c_gal.
    Deconvolves every branch using the stellar reference PSF P_star(star_gr_ref), isolating:
      - dm_colorgrad_seeing: pure radial color-gradient bias from lambda^-0.2 Kolmogorov seeing;
      - dm_colorgrad_dcr_single: pure radial color-gradient bias from single-epoch DCR (aligned with shear);
      - dm_colorgrad_full_single: seeing + single-epoch DCR;
      - dm_colorgrad_full_coadd: seeing + multi-epoch coadded DCR (random parallactic angles);
      - dm_gal_star_color: integrated galaxy-vs-star chromatic PSF mismatch bias.
    """
    import galsim

    hlr = np.asarray(hlr_arcsec, dtype=np.float64)
    n_ser = np.asarray(sersic_n, dtype=np.float64)
    em = np.clip(np.asarray(e_mag, dtype=np.float64), 0.0, 0.70)
    gr = np.clip(np.asarray(gal_gr_color, dtype=np.float64), -0.5, 2.5)
    n_gal = len(hlr)
    snr_arr = np.broadcast_to(np.asarray(snr, dtype=np.float64), (n_gal,))

    rng = np.random.default_rng(seed)
    phi = rng.uniform(0.0, np.pi, size=n_gal)

    # Precompute a compact lookup table of chromatic PSFs over (g - r) in [-0.6, 2.8] at 0.05 mag spacing
    # so per-galaxy chromatic convolution is exact to <1e-5 and fast!
    gr_grid = np.round(np.arange(-0.6, 2.85, 0.05), 2)

    def _build_psf_lut(
        *, include_seeing: bool, include_dcr: bool, parallactic_rad: float
    ) -> dict[float, Any]:
        return {
            float(c): make_chromatic_megacam_r_psf(
                galsim,
                float(c),
                psf_fwhm_arcsec=psf_fwhm_arcsec,
                psf_beta=psf_beta,
                kolmogorov_alpha=kolmogorov_alpha,
                zenith_deg=zenith_deg,
                parallactic_rad=parallactic_rad,
                include_seeing_chrom=include_seeing,
                include_dcr=include_dcr,
            )
            for c in gr_grid
        }

    def _lookup(lut: dict[float, Any], c_val: float) -> Any:
        c_q = float(np.clip(np.round(c_val * 20.0) / 20.0, gr_grid[0], gr_grid[-1]))
        return lut[c_q]

    lut_seeing = _build_psf_lut(include_seeing=True, include_dcr=False, parallactic_rad=0.0)
    lut_dcr0 = _build_psf_lut(include_seeing=False, include_dcr=True, parallactic_rad=0.0)
    lut_full0 = _build_psf_lut(include_seeing=True, include_dcr=True, parallactic_rad=0.0)

    # Multi-epoch coadd PSF: average over n_coadd_epochs uniformly spaced parallactic angles in [0, pi)
    # (isotropic cancellation of linear DCR shift, retaining quadratic DCR variance broadening)
    coadd_angles = np.linspace(0.0, np.pi, max(int(n_coadd_epochs), 2), endpoint=False)
    lut_coadd: dict[float, Any] = {}
    for c in gr_grid:
        ep_psfs = [
            make_chromatic_megacam_r_psf(
                galsim,
                float(c),
                psf_fwhm_arcsec=psf_fwhm_arcsec,
                psf_beta=psf_beta,
                kolmogorov_alpha=kolmogorov_alpha,
                zenith_deg=zenith_deg,
                parallactic_rad=float(ang),
                include_seeing_chrom=True,
                include_dcr=True,
            )
            for ang in coadd_angles
        ]
        lut_coadd[float(c)] = galsim.Add(ep_psfs) / float(len(ep_psfs))

    # Reference stellar PSFs used for deconvolution
    psf_star_seeing = _lookup(lut_seeing, star_gr_ref)
    psf_star_dcr0 = _lookup(lut_dcr0, star_gr_ref)
    psf_star_full0 = _lookup(lut_full0, star_gr_ref)
    psf_star_coadd = _lookup(lut_coadd, star_gr_ref)

    psf_im_seeing = psf_star_seeing.drawImage(nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec)
    psf_im_dcr0 = psf_star_dcr0.drawImage(nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec)
    psf_im_full0 = psf_star_full0.drawImage(nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec)
    psf_im_coadd = psf_star_coadd.drawImage(nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec)

    keys = (
        "achrom",
        "no_cg_seeing",
        "no_cg_dcr0",
        "no_cg_full0",
        "no_cg_coadd",
        "cg_seeing",
        "cg_dcr0",
        "cg_full0",
        "cg_coadd",
    )
    m_lists: dict[str, list[float]] = {k: [] for k in keys}

    bt_all = sersic_n_to_bulge_fraction(n_ser)

    for i in range(n_gal):
        bt = float(bt_all[i])
        h_i = float(np.clip(hlr[i], 0.08, 2.5))
        e1_0 = float(em[i] * np.cos(2.0 * phi[i]))
        e2_0 = float(em[i] * np.sin(2.0 * phi[i]))

        c_gal = float(gr[i])
        c_bulge = c_gal + (1.0 - bt) * float(delta_gr_bd)
        c_disk = c_gal - bt * float(delta_gr_bd)

        bulge_base = galsim.DeVaucouleurs(half_light_radius=max(0.05, 0.65 * h_i), flux=bt) if bt > 1e-4 else None
        disk_base = galsim.Exponential(half_light_radius=1.18 * h_i, flux=1.0 - bt) if bt < 1.0 - 1e-4 else None
        if bulge_base is not None and disk_base is not None:
            tot_base = bulge_base + disk_base
        elif bulge_base is not None:
            tot_base = bulge_base
        else:
            tot_base = disk_base

        # Shared noise realization calibrated on the achromatic image
        ref_arr = galsim.Convolve(tot_base.shear(g1=e1_0, g2=e2_0), psf_star_coadd).drawImage(
            nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec
        ).array
        noise_sigma = float(np.sqrt(np.sum(ref_arr**2)) / max(float(snr_arr[i]), 5.0))
        noise_0 = rng.normal(0.0, noise_sigma, size=(stamp_size, stamp_size))
        noise_90 = rng.normal(0.0, noise_sigma, size=(stamp_size, stamp_size))

        p_tot_see = _lookup(lut_seeing, c_gal)
        p_tot_dcr0 = _lookup(lut_dcr0, c_gal)
        p_tot_f0 = _lookup(lut_full0, c_gal)
        p_tot_co = _lookup(lut_coadd, c_gal)

        p_b_see, p_d_see = _lookup(lut_seeing, c_bulge), _lookup(lut_seeing, c_disk)
        p_b_dcr0, p_d_dcr0 = _lookup(lut_dcr0, c_bulge), _lookup(lut_dcr0, c_disk)
        p_b_f0, p_d_f0 = _lookup(lut_full0, c_bulge), _lookup(lut_full0, c_disk)
        p_b_co, p_d_co = _lookup(lut_coadd, c_bulge), _lookup(lut_coadd, c_disk)

        def _conv_bd(b_obj: Any, d_obj: Any, pb: Any, pd: Any) -> Any:
            if b_obj is not None and d_obj is not None:
                return galsim.Convolve(b_obj, pb) + galsim.Convolve(d_obj, pd)
            if b_obj is not None:
                return galsim.Convolve(b_obj, pb)
            return galsim.Convolve(d_obj, pd)

        gal_ok = True
        g_vals: dict[str, list[float]] = {k: [] for k in keys}

        for rot_sign, noise_arr in [(1.0, noise_0), (-1.0, noise_90)]:
            b_rot = bulge_base.shear(g1=rot_sign * e1_0, g2=rot_sign * e2_0) if bulge_base is not None else None
            d_rot = disk_base.shear(g1=rot_sign * e1_0, g2=rot_sign * e2_0) if disk_base is not None else None
            t_rot = tot_base.shear(g1=rot_sign * e1_0, g2=rot_sign * e2_0)

            for g_app in (+shear_step, -shear_step):
                b_sh = b_rot.shear(g1=g_app, g2=0.0) if b_rot is not None else None
                d_sh = d_rot.shear(g1=g_app, g2=0.0) if d_rot is not None else None
                t_sh = t_rot.shear(g1=g_app, g2=0.0)

                # Each chromatic mode is paired with its exact matched-integrated-color no_cg control
                branches = [
                    ("achrom", galsim.Convolve(t_sh, psf_star_coadd), psf_im_coadd),
                    ("no_cg_seeing", galsim.Convolve(t_sh, p_tot_see), psf_im_seeing),
                    ("no_cg_dcr0", galsim.Convolve(t_sh, p_tot_dcr0), psf_im_dcr0),
                    ("no_cg_full0", galsim.Convolve(t_sh, p_tot_f0), psf_im_full0),
                    ("no_cg_coadd", galsim.Convolve(t_sh, p_tot_co), psf_im_coadd),
                    ("cg_seeing", _conv_bd(b_sh, d_sh, p_b_see, p_d_see), psf_im_seeing),
                    ("cg_dcr0", _conv_bd(b_sh, d_sh, p_b_dcr0, p_d_dcr0), psf_im_dcr0),
                    ("cg_full0", _conv_bd(b_sh, d_sh, p_b_f0, p_d_f0), psf_im_full0),
                    ("cg_coadd", _conv_bd(b_sh, d_sh, p_b_co, p_d_co), psf_im_coadd),
                ]
                for key, conv_obj, psf_im_ref in branches:
                    arr = conv_obj.drawImage(
                        nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec
                    ).array + noise_arr
                    ok, g1_m, _g2_m, tr = _measure_hsm_shear(
                        arr, psf_im_ref, pixel_scale_arcsec, galsim, shear_est=shear_est
                    )
                    if not ok or tr < t_ratio_min:
                        gal_ok = False
                        break
                    g_vals[key].append(g1_m)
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

    n_meas = len(m_lists["achrom"])
    if n_meas < 2:
        nan = float("nan")
        return ColorGradientBiasResult(
            shear_est=shear_est, n_requested=n_gal, n_measured=n_meas, pass_rate=n_meas / max(n_gal, 1),
            delta_gr_bd_input=float(delta_gr_bd), star_gr_ref=float(star_gr_ref), zenith_deg=float(zenith_deg),
            m_achrom=nan, m_achrom_err=nan, m_no_cg=nan, m_no_cg_err=nan,
            m_cg_seeing=nan, m_cg_seeing_err=nan, m_cg_dcr_single=nan, m_cg_dcr_single_err=nan,
            m_cg_full_single=nan, m_cg_full_single_err=nan, m_cg_full_coadd=nan, m_cg_full_coadd_err=nan,
            dm_colorgrad_seeing=nan, dm_colorgrad_seeing_err=nan,
            dm_colorgrad_dcr_single=nan, dm_colorgrad_dcr_single_err=nan,
            dm_colorgrad_full_single=nan, dm_colorgrad_full_single_err=nan,
            dm_colorgrad_full_coadd=nan, dm_colorgrad_full_coadd_err=nan,
            dm_gal_star_color=nan, dm_gal_star_color_err=nan,
            dm_chrom_total_coadd=nan, dm_chrom_total_coadd_err=nan,
        )

    arrs = {k: np.asarray(m_lists[k], dtype=np.float64) for k in keys}

    def _ms(a: np.ndarray) -> tuple[float, float]:
        return float(np.mean(a)), float(np.std(a, ddof=1) / np.sqrt(len(a)))

    m_ach, m_ach_e = _ms(arrs["achrom"])
    m_ncg, m_ncg_e = _ms(arrs["no_cg_coadd"])
    m_see, m_see_e = _ms(arrs["cg_seeing"])
    m_dcr, m_dcr_e = _ms(arrs["cg_dcr0"])
    m_f0, m_f0_e = _ms(arrs["cg_full0"])
    m_co, m_co_e = _ms(arrs["cg_coadd"])

    dm_see, dm_see_e = _ms(arrs["cg_seeing"] - arrs["no_cg_seeing"])
    dm_dcr, dm_dcr_e = _ms(arrs["cg_dcr0"] - arrs["no_cg_dcr0"])
    dm_f0, dm_f0_e = _ms(arrs["cg_full0"] - arrs["no_cg_full0"])
    dm_co, dm_co_e = _ms(arrs["cg_coadd"] - arrs["no_cg_coadd"])
    dm_gs, dm_gs_e = _ms(arrs["no_cg_coadd"] - arrs["achrom"])
    dm_tot, dm_tot_e = _ms(arrs["cg_coadd"] - arrs["achrom"])

    return ColorGradientBiasResult(
        shear_est=shear_est,
        n_requested=n_gal,
        n_measured=n_meas,
        pass_rate=float(n_meas / max(n_gal, 1)),
        delta_gr_bd_input=float(delta_gr_bd),
        star_gr_ref=float(star_gr_ref),
        zenith_deg=float(zenith_deg),
        m_achrom=m_ach,
        m_achrom_err=m_ach_e,
        m_no_cg=m_ncg,
        m_no_cg_err=m_ncg_e,
        m_cg_seeing=m_see,
        m_cg_seeing_err=m_see_e,
        m_cg_dcr_single=m_dcr,
        m_cg_dcr_single_err=m_dcr_e,
        m_cg_full_single=m_f0,
        m_cg_full_single_err=m_f0_e,
        m_cg_full_coadd=m_co,
        m_cg_full_coadd_err=m_co_e,
        dm_colorgrad_seeing=dm_see,
        dm_colorgrad_seeing_err=dm_see_e,
        dm_colorgrad_dcr_single=dm_dcr,
        dm_colorgrad_dcr_single_err=dm_dcr_e,
        dm_colorgrad_full_single=dm_f0,
        dm_colorgrad_full_single_err=dm_f0_e,
        dm_colorgrad_full_coadd=dm_co,
        dm_colorgrad_full_coadd_err=dm_co_e,
        dm_gal_star_color=dm_gs,
        dm_gal_star_color_err=dm_gs_e,
        dm_chrom_total_coadd=dm_tot,
        dm_chrom_total_coadd_err=dm_tot_e,
    )


# ---------------------------------------------------------------------------
# 3. Full Shear-Response (R_shear) vs Detection/Selection-Response (R_sel)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SelectionCuts:
    """UNIONS ShapePipe/Metacal-like detection and shear selection cuts."""

    snr_min: float = 10.0
    t_ratio_min: float = 0.50  # T_gal / T_PSF >= 0.50 <=> SIZE_RATIO >= 0.707
    e_max: float = 0.80
    detect_peak_snr_min: float = 4.5


@dataclass(frozen=True)
class BranchResponseSummary:
    """Decomposed R_tot = R_shear + R_sel for a single simulation branch."""

    n_pairs: int
    pass_rate_0: float
    pass_rate_p: float
    pass_rate_m: float
    R_tot: float
    R_tot_err: float
    R_shear: float
    R_shear_err: float
    R_sel: float
    R_sel_err: float
    R_sel_sh: float
    R_sel_sh_err: float
    closure_diff: float  # R_tot - (R_shear + R_sel_sh)


def _measure_hsm_with_selection(
    img_arr: np.ndarray,
    psf_im: Any,
    psf_kernel_norm: np.ndarray,
    noise_sigma: float,
    scale: float,
    galsim_mod: Any,
    cuts: SelectionCuts,
    *,
    shear_est: str = "REGAUSS",
) -> tuple[bool, float, float, float, float]:
    """Measure HSM shear + adaptive-moment SNR + peak detection SNR, applying SelectionCuts.

    Returns ``(passed, g1, g2, snr_meas, t_ratio)``. Even if cuts fail, ``g1`` is returned
    when HSM itself converged so Sheldon-Huff R_sel can evaluate e_0 on objects passing s+ or s-.
    """
    # Matched-filter peak detection check near stamp center (within +/- 3 pixels)
    cy, cx = img_arr.shape[0] // 2, img_arr.shape[1] // 2
    sub = img_arr[cy - 3 : cy + 4, cx - 3 : cx + 4]
    peak_snr = float(np.max(sub) / max(noise_sigma, 1e-12))
    # Matched-filter SNR at center using PSF template
    mf_snr = float(np.sum(img_arr * psf_kernel_norm) / max(noise_sigma, 1e-12))

    im = galsim_mod.ImageF(img_arr.astype(np.float32), scale=scale)
    try:
        res = galsim_mod.hsm.EstimateShear(im, psf_im, shear_est=shear_est, strict=True)
    except Exception:
        return False, np.nan, np.nan, mf_snr, np.nan
    if res.error_message != "":
        return False, np.nan, np.nan, mf_snr, np.nan

    if shear_est.upper() == "KSB":
        g1, g2 = float(res.corrected_g1), float(res.corrected_g2)
        if not (np.isfinite(g1) and np.isfinite(g2)) or (g1 * g1 + g2 * g2 > 1.0):
            return False, np.nan, np.nan, mf_snr, np.nan
    else:
        e1, e2 = float(res.corrected_e1), float(res.corrected_e2)
        if not (np.isfinite(e1) and np.isfinite(e2)):
            return False, np.nan, np.nan, mf_snr, np.nan
        e2_sq = e1 * e1 + e2 * e2
        if e2_sq >= 0.9999:
            return False, np.nan, np.nan, mf_snr, np.nan
        denom = 1.0 + np.sqrt(1.0 - e2_sq)
        g1, g2 = e1 / denom, e2 / denom

    R = float(res.resolution_factor)
    t_ratio = R / max(1.0 - R, 1e-4) if R > 0 else 0.0
    sig_m = float(res.moments_sigma)
    amp_m = float(res.moments_amp)
    snr_hsm = (
        float(amp_m / (max(noise_sigma, 1e-12) * np.sqrt(4.0 * np.pi * sig_m * sig_m)))
        if (np.isfinite(sig_m) and sig_m > 0.2 and np.isfinite(amp_m))
        else mf_snr
    )
    e_abs = float(np.hypot(g1, g2))

    passed = (
        (peak_snr >= cuts.detect_peak_snr_min)
        and (snr_hsm >= cuts.snr_min)
        and (t_ratio >= cuts.t_ratio_min)
        and (e_abs <= cuts.e_max)
    )
    return bool(passed), g1, g2, snr_hsm, t_ratio


def compute_selection_response_from_branches(
    e0: np.ndarray,
    ep: np.ndarray,
    em: np.ndarray,
    s0: np.ndarray,
    sp: np.ndarray,
    sm: np.ndarray,
    shear_step: float,
    *,
    n_jk_blocks: int = 40,
) -> BranchResponseSummary:
    """Compute R_tot, R_shear, R_sel (= R_tot - R_shear), and Sheldon-Huff R_sel_sh with block jackknife SE.

    Inputs have shape ``(n_pairs, 2)`` where axis 1 holds the 0-deg and 90-deg rotated instances.
    """
    e0 = np.asarray(e0, dtype=np.float64)
    ep = np.asarray(ep, dtype=np.float64)
    em = np.asarray(em, dtype=np.float64)
    s0 = np.asarray(s0, dtype=bool)
    sp = np.asarray(sp, dtype=bool)
    sm = np.asarray(sm, dtype=bool)
    n_pairs = e0.shape[0]
    two_g = 2.0 * float(shear_step)

    def _eval(idx: np.ndarray) -> tuple[float, float, float, float]:
        e0s, eps, ems = e0[idx], ep[idx], em[idx]
        s0s, sps, sms = s0[idx], sp[idx], sm[idx]
        # Total ensemble response: (<e+>_{s+} - <e->_{s-}) / (2g)
        np_c = int(np.sum(sps))
        nm_c = int(np.sum(sms))
        if np_c < 2 or nm_c < 2:
            return np.nan, np.nan, np.nan, np.nan
        r_tot = (float(np.mean(eps[sps])) - float(np.mean(ems[sms]))) / two_g
        # Pure shear response on unsheared-selected objects with valid +/-g shapes
        m_sh = s0s & np.isfinite(eps) & np.isfinite(ems)
        if np.sum(m_sh) < 2:
            return r_tot, np.nan, np.nan, np.nan
        r_sh = float(np.mean(eps[m_sh] - ems[m_sh])) / two_g
        r_sel = r_tot - r_sh
        # Exact Sheldon-Huff selection response: (<e0>_{s+ & valid e0} - <e0>_{s- & valid e0}) / (2g)
        mp0 = sps & np.isfinite(e0s)
        mm0 = sms & np.isfinite(e0s)
        if np.sum(mp0) < 2 or np.sum(mm0) < 2:
            r_sel_sh = np.nan
        else:
            r_sel_sh = (float(np.mean(e0s[mp0])) - float(np.mean(e0s[mm0]))) / two_g
        return r_tot, r_sh, r_sel, r_sel_sh

    all_idx = np.arange(n_pairs)
    r_tot, r_sh, r_sel, r_sel_sh = _eval(all_idx)

    nb = min(int(n_jk_blocks), max(n_pairs // 2, 2))
    blocks = np.array_split(all_idx, nb)
    jk_vals = np.empty((nb, 4), dtype=np.float64)
    for b in range(nb):
        keep = np.concatenate([blocks[j] for j in range(nb) if j != b])
        jk_vals[b] = _eval(keep)

    def _jk_se(col: int) -> float:
        v = jk_vals[:, col]
        ok = np.isfinite(v)
        k = int(np.sum(ok))
        if k < 2:
            return float("nan")
        return float(np.sqrt((k - 1) / k * np.sum((v[ok] - np.mean(v[ok])) ** 2)))

    return BranchResponseSummary(
        n_pairs=n_pairs,
        pass_rate_0=float(np.mean(s0)),
        pass_rate_p=float(np.mean(sp)),
        pass_rate_m=float(np.mean(sm)),
        R_tot=float(r_tot),
        R_tot_err=_jk_se(0),
        R_shear=float(r_sh),
        R_shear_err=_jk_se(1),
        R_sel=float(r_sel),
        R_sel_err=_jk_se(2),
        R_sel_sh=float(r_sel_sh),
        R_sel_sh_err=_jk_se(3),
        closure_diff=float(r_tot - (r_sh + r_sel_sh)) if np.isfinite(r_sel_sh) else float("nan"),
    )


def _paired_dm_jackknife(
    b_blend: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    b_iso: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    shear_step: float,
    n_jk_blocks: int = 40,
) -> dict[str, float]:
    """Paired CRN jackknife for dm_tot, dm_shear, dm_sel = (R_blend - R_iso) / R_tot_iso."""
    e0b, epb, emb, s0b, spb, smb = b_blend
    e0i, epi, emi, s0i, spi, smi = b_iso
    n_pairs = e0b.shape[0]
    two_g = 2.0 * float(shear_step)

    def _eval(idx: np.ndarray) -> np.ndarray:
        def _r(e0: np.ndarray, ep: np.ndarray, em: np.ndarray, s0: np.ndarray, sp: np.ndarray, sm: np.ndarray) -> tuple[float, float, float]:
            rt = (float(np.mean(ep[sp])) - float(np.mean(em[sm]))) / two_g
            msh = s0 & np.isfinite(ep) & np.isfinite(em)
            rsh = float(np.mean(ep[msh] - em[msh])) / two_g
            return rt, rsh, rt - rsh

        rt_i, rsh_i, rsel_i = _r(e0i[idx], epi[idx], emi[idx], s0i[idx], spi[idx], smi[idx])
        rt_b, rsh_b, rsel_b = _r(e0b[idx], epb[idx], emb[idx], s0b[idx], spb[idx], smb[idx])
        denom = rt_i if abs(rt_i) > 1e-6 else np.nan
        return np.array(
            [
                (rt_b - rt_i) / denom,
                (rsh_b - rsh_i) / denom,
                (rsel_b - rsel_i) / denom,
            ],
            dtype=np.float64,
        )

    all_idx = np.arange(n_pairs)
    est = _eval(all_idx)
    nb = min(int(n_jk_blocks), max(n_pairs // 2, 2))
    blocks = np.array_split(all_idx, nb)
    jk = np.array([_eval(np.concatenate([blocks[j] for j in range(nb) if j != b])) for b in range(nb)])
    se = np.sqrt((nb - 1) / nb * np.sum((jk - np.mean(jk, axis=0)) ** 2, axis=0))
    return {
        "dm_tot": float(est[0]),
        "dm_tot_err": float(se[0]),
        "dm_shear": float(est[1]),
        "dm_shear_err": float(se[1]),
        "dm_sel": float(est[2]),
        "dm_sel_err": float(se[2]),
    }


@dataclass(frozen=True)
class SelectionBlendResponseResult:
    """Full R_tot = R_shear + R_sel decomposition for co-sheared vs chance-projection blends."""

    shear_est: str
    cuts: SelectionCuts
    iso: BranchResponseSummary
    coshear: BranchResponseSummary
    primary: BranchResponseSummary
    companion: BranchResponseSummary
    gal_star: BranchResponseSummary
    dm_coshear: dict[str, float]
    dm_primary: dict[str, float]
    dm_gal_star: dict[str, float]


def simulate_selection_and_shear_blend_response(
    sep_arcsec: np.ndarray,
    flux_ratio: np.ndarray,
    *,
    hlr_primary_arcsec: np.ndarray | float = 0.35,
    hlr_secondary_arcsec: np.ndarray | float = 0.28,
    sersic_n_primary: np.ndarray | float = 1.0,
    sersic_n_secondary: np.ndarray | float = 1.0,
    e_mag_primary: np.ndarray | None = None,
    e_mag_secondary: np.ndarray | None = None,
    snr_primary: np.ndarray | float = 20.0,
    galaxy_model: str = "sersic",
    shear_est: str = "REGAUSS",
    cuts: SelectionCuts | None = None,
    psf_fwhm_arcsec: float = 0.70,
    psf_beta: float = 3.5,
    pixel_scale_arcsec: float = 0.187,
    stamp_size: int = 48,
    shear_step: float = 0.02,
    seed: int = 42,
) -> SelectionBlendResponseResult:
    """Exact 90-degree CRN GalSim simulator decomposing R_tot = R_shear + R_sel for blends.

    Unlike joint-pass CRN (which forces R_sel = 0), each shear branch (0, +g, -g) applies
    independent detection, SNR, size-ratio, and ellipticity selection cuts, directly measuring
    how shear-dependent selection cancels or amplifies co-sheared vs projection blend bias.
    """
    import galsim

    sel_cuts = SelectionCuts() if cuts is None else cuts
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
    psf_arr = psf_im.array.astype(np.float64)
    psf_kernel_norm = psf_arr / np.sqrt(np.sum(psf_arr**2))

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

    scene_names = ("iso", "co", "prim", "comp", "gs")
    e0_d = {k: np.full((n_pairs, 2), np.nan) for k in scene_names}
    ep_d = {k: np.full((n_pairs, 2), np.nan) for k in scene_names}
    em_d = {k: np.full((n_pairs, 2), np.nan) for k in scene_names}
    s0_d = {k: np.zeros((n_pairs, 2), dtype=bool) for k in scene_names}
    sp_d = {k: np.zeros((n_pairs, 2), dtype=bool) for k in scene_names}
    sm_d = {k: np.zeros((n_pairs, 2), dtype=bool) for k in scene_names}

    for i in range(n_pairs):
        dx = float(sep[i] * np.cos(pa_comp[i]))
        dy = float(sep[i] * np.sin(pa_comp[i]))
        e1_0 = float(em1[i] * np.cos(2.0 * phi1[i]))
        e2_0 = float(em1[i] * np.sin(2.0 * phi1[i]))
        e1_2 = float(em2[i] * np.cos(2.0 * phi2[i]))
        e2_2 = float(em2[i] * np.sin(2.0 * phi2[i]))

        p_base0 = _make_galaxy_profile(
            galsim, hlr_arcsec=float(hlr1[i]), flux=1.0, sersic_n=float(n1[i]), model=galaxy_model, rng=rng
        )
        c_base0 = _make_galaxy_profile(
            galsim, hlr_arcsec=float(hlr2[i]), flux=float(fr[i]), sersic_n=float(n2[i]), model=galaxy_model, rng=rng
        )
        s_base0 = galsim.DeltaFunction(flux=float(fr[i]))

        ref_arr = galsim.Convolve(p_base0.shear(g1=e1_0, g2=e2_0), psf).drawImage(
            nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec
        ).array
        noise_sigma = float(np.sqrt(np.sum(ref_arr**2)) / max(float(snr1[i]), 5.0))
        noises = [
            rng.normal(0.0, noise_sigma, size=(stamp_size, stamp_size)),
            rng.normal(0.0, noise_sigma, size=(stamp_size, stamp_size)),
        ]

        for r_idx, rot_sign in enumerate((1.0, -1.0)):
            noise_arr = noises[r_idx]
            p_rot = p_base0.shear(g1=rot_sign * e1_0, g2=rot_sign * e2_0)
            c_rot = c_base0.shear(g1=rot_sign * e1_2, g2=rot_sign * e2_2)
            c_unsh = c_rot.shift(dx, dy)
            s_unsh = s_base0.shift(dx, dy)

            # Unsheared (g = 0) scenes: co, prim, comp share the exact same g=0 scene!
            g0_scenes = {
                "iso": p_rot,
                "blend0": p_rot + c_unsh,
                "gs": p_rot + s_unsh,
            }
            g0_res: dict[str, tuple[bool, float]] = {}
            for k0, obj0 in g0_scenes.items():
                arr0 = galsim.Convolve(obj0, psf).drawImage(
                    nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec
                ).array + noise_arr
                ok0, g1_0, _, _, _ = _measure_hsm_with_selection(
                    arr0, psf_im, psf_kernel_norm, noise_sigma, pixel_scale_arcsec, galsim, sel_cuts, shear_est=shear_est
                )
                g0_res[k0] = (ok0, g1_0)

            s0_d["iso"][i, r_idx], e0_d["iso"][i, r_idx] = g0_res["iso"]
            s0_d["gs"][i, r_idx], e0_d["gs"][i, r_idx] = g0_res["gs"]
            for bk in ("co", "prim", "comp"):
                s0_d[bk][i, r_idx], e0_d[bk][i, r_idx] = g0_res["blend0"]

            for g_app, s_dict, e_dict in [(+shear_step, sp_d, ep_d), (-shear_step, sm_d, em_d)]:
                p_sh = p_rot.shear(g1=g_app, g2=0.0)
                c_co = c_rot.shear(g1=g_app, g2=0.0).shift(dx * (1.0 + g_app), dy * (1.0 - g_app))
                c_sh_only = c_rot.shear(g1=g_app, g2=0.0).shift(dx, dy)
                scenes = {
                    "iso": p_sh,
                    "co": p_sh + c_co,
                    "prim": p_sh + c_unsh,
                    "comp": p_rot + c_sh_only,
                    "gs": p_sh + s_unsh,
                }
                for key, obj in scenes.items():
                    arr = galsim.Convolve(obj, psf).drawImage(
                        nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec
                    ).array + noise_arr
                    ok, g1_m, _, _, _ = _measure_hsm_with_selection(
                        arr, psf_im, psf_kernel_norm, noise_sigma, pixel_scale_arcsec, galsim, sel_cuts, shear_est=shear_est
                    )
                    s_dict[key][i, r_idx] = ok
                    e_dict[key][i, r_idx] = g1_m

    summaries = {
        k: compute_selection_response_from_branches(e0_d[k], ep_d[k], em_d[k], s0_d[k], sp_d[k], sm_d[k], shear_step)
        for k in scene_names
    }
    iso_tup = (e0_d["iso"], ep_d["iso"], em_d["iso"], s0_d["iso"], sp_d["iso"], sm_d["iso"])
    dm_co = _paired_dm_jackknife(
        (e0_d["co"], ep_d["co"], em_d["co"], s0_d["co"], sp_d["co"], sm_d["co"]), iso_tup, shear_step
    )
    dm_pr = _paired_dm_jackknife(
        (e0_d["prim"], ep_d["prim"], em_d["prim"], s0_d["prim"], sp_d["prim"], sm_d["prim"]), iso_tup, shear_step
    )
    dm_gs = _paired_dm_jackknife(
        (e0_d["gs"], ep_d["gs"], em_d["gs"], s0_d["gs"], sp_d["gs"], sm_d["gs"]), iso_tup, shear_step
    )

    return SelectionBlendResponseResult(
        shear_est=shear_est,
        cuts=sel_cuts,
        iso=summaries["iso"],
        coshear=summaries["co"],
        primary=summaries["prim"],
        companion=summaries["comp"],
        gal_star=summaries["gs"],
        dm_coshear=dm_co,
        dm_primary=dm_pr,
        dm_gal_star=dm_gs,
    )


def combine_dr1_blend_selection_bias(
    f_unrec_gg: float,
    f_unrec_gs: float,
    f_phys: float,
    f_mid: float,
    f_proj: float,
    dm_coshear: dict[str, float],
    dm_primary: dict[str, float],
    dm_gal_star: dict[str, float],
    *,
    mid_phys_weight: float = 0.5,
) -> dict[str, float]:
    """Propagate DR1 physical/projection fractions into population Delta m_tot = Delta m_shear + Delta m_sel."""
    f_norm = max(f_phys + f_mid + f_proj, 1e-12)
    f_eff_phys = (f_phys + mid_phys_weight * f_mid) / f_norm
    f_eff_proj = 1.0 - f_eff_phys

    out: dict[str, float] = {
        "f_unrec_gg": float(f_unrec_gg),
        "f_unrec_gs": float(f_unrec_gs),
        "f_eff_phys": float(f_eff_phys),
        "f_eff_proj": float(f_eff_proj),
    }
    for comp in ("tot", "shear", "sel"):
        k = f"dm_{comp}"
        ke = f"dm_{comp}_err"
        naive_proj = f_unrec_gg * dm_primary[k] + f_unrec_gs * dm_gal_star[k]
        dr1_w = f_unrec_gg * (f_eff_phys * dm_coshear[k] + f_eff_proj * dm_primary[k]) + f_unrec_gs * dm_gal_star[k]
        dr1_e = float(
            np.sqrt(
                (f_unrec_gg * f_eff_phys * dm_coshear[ke]) ** 2
                + (f_unrec_gg * f_eff_proj * dm_primary[ke]) ** 2
                + (f_unrec_gs * dm_gal_star[ke]) ** 2
            )
        )
        out[f"pop_naive_proj_{k}"] = float(naive_proj)
        out[f"pop_dr1_{k}"] = float(dr1_w)
        out[f"pop_dr1_{ke}"] = dr1_e

    if abs(out["pop_naive_proj_dm_tot"]) > 1e-12:
        out["coshear_mitigation_tot"] = float(1.0 - out["pop_dr1_dm_tot"] / out["pop_naive_proj_dm_tot"])
    else:
        out["coshear_mitigation_tot"] = 0.0
    return out


@dataclass(frozen=True)
class MorphologySelectionBiasResult:
    """Full R_tot = R_shear + R_sel decomposition for Euclid DR1 vs narcissus.population morphology."""

    shear_est: str
    cuts: SelectionCuts
    narcissus_sersic: BranchResponseSummary
    dr1_sersic: BranchResponseSummary
    dr1_bulge_disk: BranchResponseSummary
    dm_dr1_sersic_vs_narcissus: dict[str, float]
    dm_dr1_bd_vs_narcissus: dict[str, float]
    dm_dr1_bd_vs_dr1_sersic: dict[str, float]


def simulate_morphology_selection_and_shear_bias(
    hlr_narcissus: np.ndarray,
    sersic_n_narcissus: np.ndarray,
    e_mag_narcissus: np.ndarray,
    hlr_dr1: np.ndarray,
    sersic_n_dr1: np.ndarray,
    e_mag_dr1: np.ndarray,
    *,
    snr: np.ndarray | float = 20.0,
    shear_est: str = "REGAUSS",
    cuts: SelectionCuts | None = None,
    psf_fwhm_arcsec: float = 0.70,
    psf_beta: float = 3.5,
    pixel_scale_arcsec: float = 0.187,
    stamp_size: int = 48,
    shear_step: float = 0.02,
    seed: int = 123,
) -> MorphologySelectionBiasResult:
    """Decompose the DR1 vs narcissus.population morphology shift into R_shear and R_sel under UNIONS cuts."""
    import galsim

    sel_cuts = SelectionCuts() if cuts is None else cuts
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
    psf_arr = psf_im.array.astype(np.float64)
    psf_kernel_norm = psf_arr / np.sqrt(np.sum(psf_arr**2))
    phi = rng.uniform(0.0, np.pi, size=n_gal)

    keys = ("narc_ser", "dr1_ser", "dr1_bd")
    e0_d = {k: np.full((n_gal, 2), np.nan) for k in keys}
    ep_d = {k: np.full((n_gal, 2), np.nan) for k in keys}
    em_d = {k: np.full((n_gal, 2), np.nan) for k in keys}
    s0_d = {k: np.zeros((n_gal, 2), dtype=bool) for k in keys}
    sp_d = {k: np.zeros((n_gal, 2), dtype=bool) for k in keys}
    sm_d = {k: np.zeros((n_gal, 2), dtype=bool) for k in keys}

    for i in range(n_gal):
        c2 = float(np.cos(2.0 * phi[i]))
        s2 = float(np.sin(2.0 * phi[i]))
        e1_n, e2_n = float(e_narc[i] * c2), float(e_narc[i] * s2)
        e1_d, e2_d = float(e_dr1[i] * c2), float(e_dr1[i] * s2)

        profs = {
            "narc_ser": (
                _make_galaxy_profile(galsim, hlr_arcsec=float(h_narc[i]), flux=1.0, sersic_n=float(n_narc[i]), model="sersic"),
                e1_n,
                e2_n,
            ),
            "dr1_ser": (
                _make_galaxy_profile(galsim, hlr_arcsec=float(h_dr1[i]), flux=1.0, sersic_n=float(n_dr1[i]), model="sersic"),
                e1_d,
                e2_d,
            ),
            "dr1_bd": (
                _make_galaxy_profile(galsim, hlr_arcsec=float(h_dr1[i]), flux=1.0, sersic_n=float(n_dr1[i]), model="bulge_disk"),
                e1_d,
                e2_d,
            ),
        }
        z_noises = [
            rng.normal(0.0, 1.0, size=(stamp_size, stamp_size)),
            rng.normal(0.0, 1.0, size=(stamp_size, stamp_size)),
        ]

        for k, (prof, e1_0, e2_0) in profs.items():
            ref_arr = galsim.Convolve(prof.shear(g1=e1_0, g2=e2_0), psf).drawImage(
                nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec
            ).array
            noise_sigma = float(np.sqrt(np.sum(ref_arr**2)) / max(float(snr_arr[i]), 5.0))
            for r_idx, rot_sign in enumerate((1.0, -1.0)):
                p_rot = prof.shear(g1=rot_sign * e1_0, g2=rot_sign * e2_0)
                noise_arr = noise_sigma * z_noises[r_idx]
                for g_app, s_dict, e_dict in [
                    (0.0, s0_d, e0_d),
                    (+shear_step, sp_d, ep_d),
                    (-shear_step, sm_d, em_d),
                ]:
                    obj = p_rot if g_app == 0.0 else p_rot.shear(g1=g_app, g2=0.0)
                    arr = galsim.Convolve(obj, psf).drawImage(
                        nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec
                    ).array + noise_arr
                    ok, g1_m, _, _, _ = _measure_hsm_with_selection(
                        arr, psf_im, psf_kernel_norm, noise_sigma, pixel_scale_arcsec, galsim, sel_cuts, shear_est=shear_est
                    )
                    s_dict[k][i, r_idx] = ok
                    e_dict[k][i, r_idx] = g1_m

    summaries = {
        k: compute_selection_response_from_branches(e0_d[k], ep_d[k], em_d[k], s0_d[k], sp_d[k], sm_d[k], shear_step)
        for k in keys
    }
    narc_tup = (e0_d["narc_ser"], ep_d["narc_ser"], em_d["narc_ser"], s0_d["narc_ser"], sp_d["narc_ser"], sm_d["narc_ser"])
    dr1s_tup = (e0_d["dr1_ser"], ep_d["dr1_ser"], em_d["dr1_ser"], s0_d["dr1_ser"], sp_d["dr1_ser"], sm_d["dr1_ser"])
    dr1b_tup = (e0_d["dr1_bd"], ep_d["dr1_bd"], em_d["dr1_bd"], s0_d["dr1_bd"], sp_d["dr1_bd"], sm_d["dr1_bd"])

    return MorphologySelectionBiasResult(
        shear_est=shear_est,
        cuts=sel_cuts,
        narcissus_sersic=summaries["narc_ser"],
        dr1_sersic=summaries["dr1_ser"],
        dr1_bulge_disk=summaries["dr1_bd"],
        dm_dr1_sersic_vs_narcissus=_paired_dm_jackknife(dr1s_tup, narc_tup, shear_step),
        dm_dr1_bd_vs_narcissus=_paired_dm_jackknife(dr1b_tup, narc_tup, shear_step),
        dm_dr1_bd_vs_dr1_sersic=_paired_dm_jackknife(dr1b_tup, dr1s_tup, shear_step),
    )
