"""Real MegaCam PSF-star chromatic PSF shear bias (Pickles + kcorrect SEDs, Galactic-latitude
drift, and per-object delta_T_PSF(g-r) correction) and UNIONS ngmix-faithful positive-R_sel
selection-response closure for co-sheared blends and Euclid DR1 morphology.

STRICT HARD BLINDING WALL:
- Star catalogs, single-object galaxy colors/morphology, DR1 star purity, and synthetic
  90-degree CRN GalSim image simulations ONLY.
- NEVER computes real-data galaxy-galaxy E-mode shear auto-spectra (xi_pm, E_n, C_ell^EE)
  or real cosmology.
- Uses Euclid DR1 MER/VIS/NISP exclusively (NEVER Euclid Q1).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

from .euclid_dr1_morphology import _make_galaxy_profile, _measure_hsm_shear, _weighted_quantile
from .euclid_dr1_selection_colorgrad import (
    BranchResponseSummary,
    _paired_dm_jackknife,
    compute_selection_response_from_branches,
    sed_from_gr_color,
)

__all__ = [
    "MegacamSEDLibrary",
    "ChromaticPSFSummary",
    "ChromaticPSFCorrectionFit",
    "TwoColorChromaticPSFCorrectionFit",
    "BfeChromaticitySummary",
    "SpatialChromaticPowerBiasResult",
    "RealisticChromaticBiasResult",
    "NgmixSelectionCuts",
    "PositiveRselBlendResult",
    "PositiveRselMorphologyResult",
    "equatorial_to_galactic_b",
    "load_megacam_sed_library",
    "make_sed_chromatic_megacam_r_psf",
    "decompose_bfe_and_chromaticity",
    "fit_effective_chromatic_alpha",
    "fit_chromatic_psf_size_correction",
    "fit_two_color_chromatic_psf_correction",
    "simulate_realistic_chromatic_psf_bias",
    "compute_spatial_chromatic_cl_and_xip_bias",
    "measure_ngmix_like_moments",
    "calibrate_positive_rsel_t_cut",
    "simulate_positive_rsel_blend_response",
    "simulate_positive_rsel_morphology_bias",
]

_SED_DATA_PATH = Path(__file__).resolve().parent / "galaxies" / "data" / "population_seds.npz"


# ---------------------------------------------------------------------------
# 1. Galactic Coordinates & Realistic MegaCam SED Library (Pickles + kcorrect)
# ---------------------------------------------------------------------------


def equatorial_to_galactic_b(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    """Compute exact ICRS/J2000 Galactic latitude b (degrees) using IAU 1958 / Hipparcos pole.

    NGP (J2000): alpha_G = 192.85948 deg, delta_G = +27.12825 deg.
    Exact to < 1e-4 deg vs astropy.coordinates.SkyCoord without astropy overhead.
    """
    ra = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))
    ra_ngp = np.deg2rad(192.85948)
    dec_ngp = np.deg2rad(27.12825)
    sin_b = np.sin(dec) * np.sin(dec_ngp) + np.cos(dec) * np.cos(dec_ngp) * np.cos(ra - ra_ngp)
    return np.rad2deg(np.arcsin(np.clip(sin_b, -1.0, 1.0)))


def _synth_ab_flux(
    wave_a: np.ndarray,
    f_lam: np.ndarray,
    bp_w: np.ndarray,
    bp_r: np.ndarray,
) -> float:
    """Photon-counting AB flux density proportional to <f_nu> in a bandpass (Angstrom)."""
    f_i = np.interp(bp_w, wave_a, f_lam, left=0.0, right=0.0)
    num = float(np.trapezoid(f_i * bp_r * bp_w, bp_w))
    den = float(np.trapezoid((bp_r / bp_w), bp_w))
    return max(num / max(den, 1e-30), 1e-30)


@dataclass
class MegacamSEDLibrary:
    """Bundled CFHT MegaCam g,r,i bandpasses + Pickles (1998) stars + kcorrect v4 galaxies."""

    bp_g_w: np.ndarray  # Angstrom
    bp_g_r: np.ndarray
    bp_r_w: np.ndarray  # Angstrom
    bp_r_r: np.ndarray
    bp_i_w: np.ndarray  # Angstrom
    bp_i_r: np.ndarray
    star_wave: np.ndarray  # Angstrom
    star_flam: np.ndarray  # (n_star, n_wave)
    star_names: np.ndarray
    star_gr: np.ndarray  # synthetic MegaCam (g - r) AB
    star_ri: np.ndarray  # synthetic MegaCam (r - i) AB
    gal_wave: np.ndarray  # Angstrom (rest-frame)
    gal_flam: np.ndarray  # (5, n_wave)
    r_grid_nm: np.ndarray  # compact wavelength grid inside MegaCam r (nm)
    r_trans_grid: np.ndarray  # normalized throughput T(lambda) on r_grid_nm

    def star_photon_weights_from_gr(self, gr_color: float) -> np.ndarray:
        """Interpolate Pickles main-sequence stellar photon-rate weights on r_grid_nm for (g - r).

        Photon rate per unit wavelength is proportional to lambda * f_lambda(lambda) * T(lambda).
        """
        c = float(np.clip(gr_color, self.star_gr[0], self.star_gr[-1]))
        # Sort by synthetic (g - r) (Pickles main sequence is nearly monotonic A0V -> M6V)
        order = np.argsort(self.star_gr)
        gr_s = self.star_gr[order]
        idx = int(np.searchsorted(gr_s, c))
        if idx <= 0:
            flam = self.star_flam[order[0]]
        elif idx >= len(gr_s):
            flam = self.star_flam[order[-1]]
        else:
            i0, i1 = order[idx - 1], order[idx]
            g0, g1 = self.star_gr[i0], self.star_gr[i1]
            t = (c - g0) / max(g1 - g0, 1e-6)
            # Normalize templates in MegaCam r before mixing
            f0 = self.star_flam[i0] / _synth_ab_flux(self.star_wave, self.star_flam[i0], self.bp_r_w, self.bp_r_r)
            f1 = self.star_flam[i1] / _synth_ab_flux(self.star_wave, self.star_flam[i1], self.bp_r_w, self.bp_r_r)
            flam = (1.0 - t) * f0 + t * f1
        return self._flam_to_r_photon_weights(self.star_wave, flam)

    def galaxy_template_weights_from_colors(
        self,
        gr_color: float,
        ri_color: float,
        z: float,
    ) -> np.ndarray:
        """Solve non-negative simplex mixture of 5 kcorrect v4 templates at redshift z matching (g-r, r-i)."""
        z_eff = float(np.clip(z, 0.01, 2.0))
        w_obs = self.gal_wave * (1.0 + z_eff)
        # Normalize each template to unit r-band AB flux so mixture coefficients are r-band flux fractions
        fg = np.empty(5, dtype=np.float64)
        fi = np.empty(5, dtype=np.float64)
        for k in range(5):
            fr_k = _synth_ab_flux(w_obs, self.gal_flam[k], self.bp_r_w, self.bp_r_r)
            fg[k] = _synth_ab_flux(w_obs, self.gal_flam[k], self.bp_g_w, self.bp_g_r) / fr_k
            fi[k] = _synth_ab_flux(w_obs, self.gal_flam[k], self.bp_i_w, self.bp_i_r) / fr_k

        target_fg = 10.0 ** (-0.4 * float(np.clip(gr_color, -0.5, 3.0)))
        target_fi = 10.0 ** (+0.4 * float(np.clip(ri_color, -0.5, 2.5)))

        # Minimize relative color-flux residual + tiny L2 regularization toward smooth mixture
        def _obj(a: np.ndarray) -> float:
            mg = float(np.dot(a, fg))
            mi = float(np.dot(a, fi))
            dg = -2.5 * np.log10(max(mg, 1e-12)) - float(gr_color)
            di = +2.5 * np.log10(max(mi, 1e-12)) - float(ri_color)
            return dg * dg + di * di + 1e-3 * float(np.sum((a - 0.2) ** 2))

        res = minimize(
            _obj,
            np.full(5, 0.2, dtype=np.float64),
            method="SLSQP",
            bounds=[(0.0, 1.0)] * 5,
            constraints={"type": "eq", "fun": lambda a: float(np.sum(a) - 1.0)},
            options={"ftol": 1e-8, "maxiter": 60},
        )
        coeffs = np.clip(res.x, 0.0, 1.0)
        s = float(np.sum(coeffs))
        return coeffs / s if s > 0 else np.full(5, 0.2)

    def galaxy_photon_weights_from_colors(
        self,
        gr_color: float,
        ri_color: float,
        z: float,
    ) -> np.ndarray:
        """Return MegaCam r-band photon-rate weights on r_grid_nm for a redshifted kcorrect v4 galaxy."""
        z_eff = float(np.clip(z, 0.01, 2.0))
        w_obs = self.gal_wave * (1.0 + z_eff)
        coeffs = self.galaxy_template_weights_from_colors(gr_color, ri_color, z_eff)
        flam_mix = np.zeros_like(self.gal_wave, dtype=np.float64)
        for k in range(5):
            if coeffs[k] <= 1e-9:
                continue
            fr_k = _synth_ab_flux(w_obs, self.gal_flam[k], self.bp_r_w, self.bp_r_r)
            flam_mix += coeffs[k] * (self.gal_flam[k] / fr_k)
        return self._flam_to_r_photon_weights(w_obs, flam_mix)

    def powerlaw_photon_weights_from_gr(self, gr_color: float) -> np.ndarray:
        """Power-law SED photon-rate weights on r_grid_nm (Burst 10 baseline for direct comparison)."""
        sed = sed_from_gr_color(self.r_grid_nm, gr_color)
        dlam = np.gradient(self.r_grid_nm)
        w = np.maximum(self.r_trans_grid * sed * dlam, 0.0)
        return w / max(float(np.sum(w)), 1e-30)

    def _flam_to_r_photon_weights(self, wave_a: np.ndarray, flam: np.ndarray) -> np.ndarray:
        """Convert f_lambda(Angstrom) to normalized photon-rate weights on r_grid_nm."""
        lam_a = self.r_grid_nm * 10.0
        f_i = np.interp(lam_a, wave_a, flam, left=0.0, right=0.0)
        dlam = np.gradient(self.r_grid_nm)
        # Photon count rate per dlambda ~ lambda * f_lambda * T(lambda) * dlambda
        w = np.maximum(lam_a * f_i * self.r_trans_grid * dlam, 0.0)
        s = float(np.sum(w))
        if s <= 0.0:
            w = np.maximum(self.r_trans_grid * dlam, 0.0)
            s = float(np.sum(w))
        return w / s

    def chromatic_psf_moments(
        self,
        photon_weights: np.ndarray,
        *,
        lam_ref_nm: float = 625.0,
        kolmogorov_alpha: float = -0.2,
        zenith_deg: float = 35.0,
        psf_fwhm_arcsec: float = 0.70,
        pressure_kpa: float = 61.5,
        temp_k: float = 275.0,
    ) -> dict[str, float]:
        """Compute effective wavelength, Kolmogorov seeing size ratio, and DCR shift/broadening."""
        import galsim

        w = np.asarray(photon_weights, dtype=np.float64)
        w = w / max(float(np.sum(w)), 1e-30)
        lam = self.r_grid_nm
        lam_eff = float(np.sum(w * lam))
        # Second-moment seeing size T ~ FWHM^2 ~ (lambda / lam_ref)^(2 * alpha)
        seeing_t_rel = float(np.sum(w * (lam / lam_ref_nm) ** (2.0 * kolmogorov_alpha)))

        if zenith_deg > 1e-3:
            z_ang = zenith_deg * galsim.degrees
            r_ref = galsim.dcr.get_refraction(
                lam_ref_nm, z_ang, pressure=pressure_kpa, temperature=temp_k, H2O_pressure=0.1
            )
            sh = np.array(
                [
                    np.degrees(
                        galsim.dcr.get_refraction(
                            float(l_nm), z_ang, pressure=pressure_kpa, temperature=temp_k, H2O_pressure=0.1
                        )
                        - r_ref
                    )
                    * 3600.0
                    for l_nm in lam
                ],
                dtype=np.float64,
            )
            dcr_mean_arcsec = float(np.sum(w * sh))
            dcr_var_arcsec2 = float(np.sum(w * (sh - dcr_mean_arcsec) ** 2))
        else:
            dcr_mean_arcsec = 0.0
            dcr_var_arcsec2 = 0.0

        # Reference Moffat beta=3.5 Gaussian-equivalent T_0 ~ 2 * (FWHM / 2.35482)^2
        sig0 = psf_fwhm_arcsec / 2.35482
        t0 = 2.0 * sig0 * sig0
        # Total relative trace size (seeing + DCR variance along zenith)
        total_t_rel = seeing_t_rel + dcr_var_arcsec2 / max(t0, 1e-12)
        return {
            "lam_eff_nm": lam_eff,
            "seeing_t_rel": seeing_t_rel,
            "dcr_mean_arcsec": dcr_mean_arcsec,
            "dcr_var_arcsec2": dcr_var_arcsec2,
            "total_t_rel": total_t_rel,
        }


def load_megacam_sed_library(
    n_lam: int = 25,
    data_path: Path | None = None,
) -> MegacamSEDLibrary:
    """Load CFHT MegaCam g,r,i bandpasses + Pickles (1998) stars + kcorrect v4 galaxies."""
    path = _SED_DATA_PATH if data_path is None else Path(data_path)
    d = np.load(path, allow_pickle=True)

    bp_g_w = np.asarray(d["bandpass:cfht_megacam-g:wavelength"], dtype=np.float64)
    bp_g_r = np.asarray(d["bandpass:cfht_megacam-g:response"], dtype=np.float64)
    bp_r_w = np.asarray(d["bandpass:cfht_megacam-r:wavelength"], dtype=np.float64)
    bp_r_r = np.asarray(d["bandpass:cfht_megacam-r:response"], dtype=np.float64)
    bp_i_w = np.asarray(d["bandpass:cfht_megacam-i:wavelength"], dtype=np.float64)
    bp_i_r = np.asarray(d["bandpass:cfht_megacam-i:response"], dtype=np.float64)

    star_wave = np.asarray(d["star_wavelength"], dtype=np.float64)
    star_flam = np.asarray(d["star_templates"], dtype=np.float64)
    star_names = np.asarray(d["star_names"])
    gal_wave = np.asarray(d["galaxy_wavelength"], dtype=np.float64)
    gal_flam = np.asarray(d["galaxy_templates"], dtype=np.float64)

    n_stars = len(star_names)
    star_gr = np.empty(n_stars, dtype=np.float64)
    star_ri = np.empty(n_stars, dtype=np.float64)
    for i in range(n_stars):
        fg = _synth_ab_flux(star_wave, star_flam[i], bp_g_w, bp_g_r)
        fr = _synth_ab_flux(star_wave, star_flam[i], bp_r_w, bp_r_r)
        fi = _synth_ab_flux(star_wave, star_flam[i], bp_i_w, bp_i_r)
        star_gr[i] = -2.5 * np.log10(fg / fr)
        star_ri[i] = -2.5 * np.log10(fr / fi)

    # Compact uniform grid over >1% MegaCam r transmission (captures 4000A break & emission lines cleanly)
    mask = bp_r_r > 0.01 * np.max(bp_r_r)
    lam_min_nm = float(bp_r_w[mask][0]) / 10.0
    lam_max_nm = float(bp_r_w[mask][-1]) / 10.0
    r_grid_nm = np.linspace(lam_min_nm, lam_max_nm, max(int(n_lam), 9))
    r_trans = np.maximum(np.interp(r_grid_nm * 10.0, bp_r_w, bp_r_r, left=0.0, right=0.0), 0.0)
    r_trans /= np.trapezoid(r_trans, r_grid_nm)

    return MegacamSEDLibrary(
        bp_g_w=bp_g_w,
        bp_g_r=bp_g_r,
        bp_r_w=bp_r_w,
        bp_r_r=bp_r_r,
        bp_i_w=bp_i_w,
        bp_i_r=bp_i_r,
        star_wave=star_wave,
        star_flam=star_flam,
        star_names=star_names,
        star_gr=star_gr,
        star_ri=star_ri,
        gal_wave=gal_wave,
        gal_flam=gal_flam,
        r_grid_nm=r_grid_nm,
        r_trans_grid=r_trans,
    )


def make_sed_chromatic_megacam_r_psf(
    galsim_mod: Any,
    lam_nm: np.ndarray,
    photon_weights: np.ndarray,
    *,
    psf_fwhm_arcsec: float = 0.70,
    psf_beta: float = 3.5,
    lam_ref_nm: float = 625.0,
    kolmogorov_alpha: float = -0.2,
    zenith_deg: float = 35.0,
    n_coadd_epochs: int = 4,
    include_seeing_chrom: bool = True,
    include_dcr: bool = True,
    pressure_kpa: float = 61.5,
    temp_k: float = 275.0,
) -> Any:
    """Build exact bandpass-integrated chromatic MegaCam r-band coadd PSF from photon_weights(lambda)."""
    lam = np.asarray(lam_nm, dtype=np.float64)
    w = np.asarray(photon_weights, dtype=np.float64)
    w = np.maximum(w, 0.0)
    w /= max(float(np.sum(w)), 1e-30)

    if include_dcr and zenith_deg > 1e-3:
        z_ang = zenith_deg * galsim_mod.degrees
        r_ref = galsim_mod.dcr.get_refraction(
            lam_ref_nm, z_ang, pressure=pressure_kpa, temperature=temp_k, H2O_pressure=0.1
        )
        shift_arcsec = np.array(
            [
                np.degrees(
                    galsim_mod.dcr.get_refraction(
                        float(l_nm), z_ang, pressure=pressure_kpa, temperature=temp_k, H2O_pressure=0.1
                    )
                    - r_ref
                )
                * 3600.0
                for l_nm in lam
            ],
            dtype=np.float64,
        )
        # Subtract photon-weighted mean shift so single-object centroid is centered (retaining DCR spread)
        shift_arcsec = shift_arcsec - float(np.sum(w * shift_arcsec))
    else:
        shift_arcsec = np.zeros_like(lam)

    angles = (
        np.linspace(0.0, np.pi, max(int(n_coadd_epochs), 2), endpoint=False)
        if (include_dcr and zenith_deg > 1e-3)
        else np.array([0.0])
    )
    ep_weight = 1.0 / float(len(angles))

    comps = []
    for l_nm, w_l, sh_l in zip(lam, w, shift_arcsec):
        if w_l <= 1e-9:
            continue
        fwhm_l = (
            psf_fwhm_arcsec * (float(l_nm) / lam_ref_nm) ** kolmogorov_alpha
            if include_seeing_chrom
            else psf_fwhm_arcsec
        )
        if abs(sh_l) > 1e-9:
            for ang in angles:
                m = galsim_mod.Moffat(beta=psf_beta, fwhm=fwhm_l, flux=float(w_l * ep_weight))
                comps.append(m.shift(float(sh_l * np.cos(ang)), float(sh_l * np.sin(ang))))
        else:
            comps.append(galsim_mod.Moffat(beta=psf_beta, fwhm=fwhm_l, flux=float(w_l)))
    return galsim_mod.Add(comps)


@dataclass(frozen=True)
class ChromaticPSFSummary:
    """Summary of chromatic PSF moments for a population of objects."""

    n: int
    gr_med: float
    ri_med: float
    lam_eff_nm_mean: float
    seeing_t_rel_mean: float
    total_t_rel_mean: float


@dataclass(frozen=True)
class ChromaticPSFCorrectionFit:
    """Linear per-object color-dependent PSF size correction delta_T_PSF / T_PSF = c0 + c1 * (g-r - gr_ref)."""

    gr_ref: float
    c0: float
    c1: float
    rms_residual_before: float
    rms_residual_after: float

    def predict_delta_t_over_t(self, gr_color: float | np.ndarray) -> np.ndarray:
        """Predict fractional PSF trace-size shift delta_T / T_PSF relative to gr_ref."""
        return self.c0 + self.c1 * (np.asarray(gr_color, dtype=np.float64) - self.gr_ref)


def fit_chromatic_psf_size_correction(
    gr_colors: np.ndarray,
    total_t_rel: np.ndarray,
    *,
    gr_ref: float,
    t_rel_ref: float,
    weights: np.ndarray | None = None,
) -> ChromaticPSFCorrectionFit:
    """Fit simple linear chromatic PSF size correction delta_T / T_star = c0 + c1 * (g-r - gr_ref)."""
    gr = np.asarray(gr_colors, dtype=np.float64)
    dt = (np.asarray(total_t_rel, dtype=np.float64) - float(t_rel_ref)) / max(float(t_rel_ref), 1e-12)
    w = np.ones_like(gr) if weights is None else np.asarray(weights, dtype=np.float64)
    ok = np.isfinite(gr) & np.isfinite(dt) & np.isfinite(w) & (w > 0.0)
    x = gr[ok] - float(gr_ref)
    y = dt[ok]
    ws = w[ok]
    ws = ws / np.sum(ws)

    x_bar = float(np.sum(ws * x))
    y_bar = float(np.sum(ws * y))
    var_x = float(np.sum(ws * (x - x_bar) ** 2))
    c1 = float(np.sum(ws * (x - x_bar) * (y - y_bar)) / max(var_x, 1e-12))
    c0 = float(y_bar - c1 * x_bar)
    pred = c0 + c1 * x
    rms_before = float(np.sqrt(np.sum(ws * y * y)))
    rms_after = float(np.sqrt(np.sum(ws * (y - pred) ** 2)))
    return ChromaticPSFCorrectionFit(
        gr_ref=float(gr_ref),
        c0=c0,
        c1=c1,
        rms_residual_before=rms_before,
        rms_residual_after=rms_after,
    )


@dataclass(frozen=True)
class TwoColorChromaticPSFCorrectionFit:
    """Two-color linear chromatic PSF size correction:
    delta_T_PSF / T_PSF = c0 + c1 * (g-r - gr_ref) + c2 * (r-i - ri_ref).
    """

    gr_ref: float
    ri_ref: float
    c0: float
    c1: float
    c2: float
    rms_residual_before: float
    rms_residual_after: float

    def predict_delta_t_over_t(
        self, gr_color: float | np.ndarray, ri_color: float | np.ndarray
    ) -> np.ndarray:
        """Predict fractional PSF trace-size shift delta_T / T_PSF relative to (gr_ref, ri_ref)."""
        return (
            self.c0
            + self.c1 * (np.asarray(gr_color, dtype=np.float64) - self.gr_ref)
            + self.c2 * (np.asarray(ri_color, dtype=np.float64) - self.ri_ref)
        )


def fit_two_color_chromatic_psf_correction(
    gr_colors: np.ndarray,
    ri_colors: np.ndarray,
    total_t_rel: np.ndarray,
    *,
    gr_ref: float,
    ri_ref: float,
    t_rel_ref: float,
    weights: np.ndarray | None = None,
) -> TwoColorChromaticPSFCorrectionFit:
    """Fit weighted 2-color linear chromatic PSF size correction delta_T/T_star(g-r, r-i)."""
    gr = np.asarray(gr_colors, dtype=np.float64)
    ri = np.asarray(ri_colors, dtype=np.float64)
    dt = (np.asarray(total_t_rel, dtype=np.float64) - float(t_rel_ref)) / max(float(t_rel_ref), 1e-12)
    w = np.ones_like(gr) if weights is None else np.asarray(weights, dtype=np.float64)
    ok = np.isfinite(gr) & np.isfinite(ri) & np.isfinite(dt) & np.isfinite(w) & (w > 0.0)
    x1 = gr[ok] - float(gr_ref)
    x2 = ri[ok] - float(ri_ref)
    y = dt[ok]
    ws = w[ok]
    ws = ws / np.sum(ws)
    sw = np.sqrt(ws)
    X = np.column_stack([np.ones_like(x1), x1, x2])
    coef, _, _, _ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    pred = X @ coef
    rms_before = float(np.sqrt(np.sum(ws * y * y)))
    rms_after = float(np.sqrt(np.sum(ws * (y - pred) ** 2)))
    return TwoColorChromaticPSFCorrectionFit(
        gr_ref=float(gr_ref),
        ri_ref=float(ri_ref),
        c0=float(coef[0]),
        c1=float(coef[1]),
        c2=float(coef[2]),
        rms_residual_before=rms_before,
        rms_residual_after=rms_after,
    )


@dataclass(frozen=True)
class RealisticChromaticBiasResult:
    """90-degree CRN GalSim chromatic PSF shear bias: realistic kcorrect/Pickles vs power-law,
    and residual after per-object delta_T_PSF(g-r) correction."""

    label: str
    shear_est: str
    n_requested: int
    n_measured: int
    pass_rate: float
    star_gr_ref: float
    z_med: float
    # Uncorrected integrated chromatic shear bias (realistic kcorrect galaxy vs Pickles star)
    dm_chrom_realistic: float
    dm_chrom_realistic_err: float
    # Uncorrected integrated chromatic shear bias (Burst 10 power-law baseline)
    dm_chrom_powerlaw: float
    dm_chrom_powerlaw_err: float
    # Difference (realistic - powerlaw) isolating 4000A/Balmer-break + emission-line structure
    dm_sed_structure_delta: float
    dm_sed_structure_delta_err: float
    # Residual after simple per-object delta_T_PSF(g-r) correction
    dm_chrom_corrected: float
    dm_chrom_corrected_err: float
    # Mean fractional PSF size mismatch delta_T / T_PSF before and after correction
    mean_dt_over_t_before: float
    mean_dt_over_t_after: float
    correction_c1_per_mag: float


def simulate_realistic_chromatic_psf_bias(
    hlr_arcsec: np.ndarray,
    sersic_n: np.ndarray,
    e_mag: np.ndarray,
    gal_gr_color: np.ndarray,
    gal_ri_color: np.ndarray,
    gal_z: np.ndarray,
    *,
    star_gr_samples: np.ndarray | float,
    label: str = "S1",
    correction_fit: ChromaticPSFCorrectionFit | None = None,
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
    sed_cache_dcolor: float = 0.05,
    sed_cache_dz: float = 0.02,
    sed_lib: MegacamSEDLibrary | None = None,
    seed: int = 2026,
) -> RealisticChromaticBiasResult:
    """Exact 90-degree CRN GalSim simulation comparing:
      1. Realistic redshifted kcorrect v4 galaxy SEDs vs Pickles MegaCam PSF-star reference PSF;
      2. Burst 10 power-law SED baseline vs power-law star PSF;
      3. Per-object color-dependent PSF size correction delta_T_PSF(g-r) applied in deconvolution.
    """
    import galsim

    lib = load_megacam_sed_library() if sed_lib is None else sed_lib
    hlr = np.asarray(hlr_arcsec, dtype=np.float64)
    n_ser = np.asarray(sersic_n, dtype=np.float64)
    em = np.clip(np.asarray(e_mag, dtype=np.float64), 0.0, 0.70)
    gr = np.clip(np.asarray(gal_gr_color, dtype=np.float64), -0.4, 2.6)
    ri = np.clip(np.asarray(gal_ri_color, dtype=np.float64), -0.4, 2.0)
    z_arr = np.clip(np.asarray(gal_z, dtype=np.float64), 0.03, 1.8)
    n_gal = len(hlr)
    snr_arr = np.broadcast_to(np.asarray(snr, dtype=np.float64), (n_gal,))

    # Build population-averaged Pickles star PSF (and matched power-law star PSF)
    star_gr_arr = np.atleast_1d(np.asarray(star_gr_samples, dtype=np.float64))
    star_gr_arr = star_gr_arr[np.isfinite(star_gr_arr)]
    star_gr_ref = float(np.median(star_gr_arr))

    # Quantile-averaged stellar photon weights over the empirical MegaCam PSF star color distribution
    q_pts = np.linspace(0.05, 0.95, 19) if len(star_gr_arr) > 20 else np.array([0.5])
    star_gr_q = np.quantile(star_gr_arr, q_pts) if len(star_gr_arr) > 20 else star_gr_arr
    w_star_real = np.mean([lib.star_photon_weights_from_gr(float(c)) for c in star_gr_q], axis=0)
    w_star_pl = np.mean([lib.powerlaw_photon_weights_from_gr(float(c)) for c in star_gr_q], axis=0)

    psf_star_real = make_sed_chromatic_megacam_r_psf(
        galsim,
        lib.r_grid_nm,
        w_star_real,
        psf_fwhm_arcsec=psf_fwhm_arcsec,
        psf_beta=psf_beta,
        kolmogorov_alpha=kolmogorov_alpha,
        zenith_deg=zenith_deg,
        n_coadd_epochs=n_coadd_epochs,
    )
    psf_star_pl = make_sed_chromatic_megacam_r_psf(
        galsim,
        lib.r_grid_nm,
        w_star_pl,
        psf_fwhm_arcsec=psf_fwhm_arcsec,
        psf_beta=psf_beta,
        kolmogorov_alpha=kolmogorov_alpha,
        zenith_deg=zenith_deg,
        n_coadd_epochs=n_coadd_epochs,
    )
    psf_im_star_real = psf_star_real.drawImage(nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec)
    psf_im_star_pl = psf_star_pl.drawImage(nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec)

    star_mom = lib.chromatic_psf_moments(
        w_star_real, kolmogorov_alpha=kolmogorov_alpha, zenith_deg=zenith_deg, psf_fwhm_arcsec=psf_fwhm_arcsec
    )

    # Precompute galaxy photon weights & moments (quantized on fine (gr, ri, z) grid;
    # default dz=0.02 eliminates Burst 11's dz=0.10 4000A-break quantization artifact in S2)
    dcol = max(float(sed_cache_dcolor), 1e-4)
    dz = max(float(sed_cache_dz), 1e-4)

    def _sed_key(g_val: float, r_val: float, z_val: float) -> tuple[float, float, float]:
        return (
            round(g_val / dcol) * dcol,
            round(r_val / dcol) * dcol,
            round(z_val / dz) * dz,
        )

    gal_w_real = np.empty((n_gal, len(lib.r_grid_nm)), dtype=np.float64)
    gal_w_pl = np.empty((n_gal, len(lib.r_grid_nm)), dtype=np.float64)
    gal_t_rel = np.empty(n_gal, dtype=np.float64)
    sed_cache: dict[tuple[float, float, float], np.ndarray] = {}
    for i in range(n_gal):
        key = _sed_key(float(gr[i]), float(ri[i]), float(z_arr[i]))
        if key not in sed_cache:
            sed_cache[key] = lib.galaxy_photon_weights_from_colors(key[0], key[1], key[2])
        gal_w_real[i] = sed_cache[key]
        gal_w_pl[i] = lib.powerlaw_photon_weights_from_gr(float(gr[i]))
        mom = lib.chromatic_psf_moments(
            gal_w_real[i], kolmogorov_alpha=kolmogorov_alpha, zenith_deg=zenith_deg, psf_fwhm_arcsec=psf_fwhm_arcsec
        )
        gal_t_rel[i] = mom["total_t_rel"]

    # Fit (or apply provided) linear per-object delta_T_PSF correction (1-color or 2-color)
    if correction_fit is None:
        corr_fit: Any = fit_chromatic_psf_size_correction(
            gr, gal_t_rel, gr_ref=star_gr_ref, t_rel_ref=star_mom["total_t_rel"]
        )
    else:
        corr_fit = correction_fit

    dt_before = (gal_t_rel - star_mom["total_t_rel"]) / star_mom["total_t_rel"]
    if isinstance(corr_fit, TwoColorChromaticPSFCorrectionFit):
        dt_pred = corr_fit.predict_delta_t_over_t(gr, ri)
    else:
        dt_pred = corr_fit.predict_delta_t_over_t(gr)
    dt_after = (gal_t_rel / (star_mom["total_t_rel"] * (1.0 + dt_pred))) - 1.0

    # Cache GalSim PSF objects per quantized (gr, ri, z) and per quantized dilation factor
    psf_real_cache: dict[tuple[float, float, float], Any] = {}
    psf_pl_cache: dict[float, Any] = {}
    psf_corr_im_cache: dict[float, Any] = {}

    rng = np.random.default_rng(seed)
    phi = rng.uniform(0.0, np.pi, size=n_gal)

    keys = ("achrom_real", "chrom_real", "chrom_corr", "achrom_pl", "chrom_pl")
    m_lists: dict[str, list[float]] = {k: [] for k in keys}

    for i in range(n_gal):
        prof = _make_galaxy_profile(
            galsim, hlr_arcsec=float(np.clip(hlr[i], 0.08, 2.5)), flux=1.0, sersic_n=float(n_ser[i]), model="sersic"
        )
        e1_0 = float(em[i] * np.cos(2.0 * phi[i]))
        e2_0 = float(em[i] * np.sin(2.0 * phi[i]))

        k_sed = _sed_key(float(gr[i]), float(ri[i]), float(z_arr[i]))
        if k_sed not in psf_real_cache:
            psf_real_cache[k_sed] = make_sed_chromatic_megacam_r_psf(
                galsim,
                lib.r_grid_nm,
                sed_cache[k_sed],
                psf_fwhm_arcsec=psf_fwhm_arcsec,
                psf_beta=psf_beta,
                kolmogorov_alpha=kolmogorov_alpha,
                zenith_deg=zenith_deg,
                n_coadd_epochs=n_coadd_epochs,
            )
        p_gal_real = psf_real_cache[k_sed]

        k_pl = round(float(gr[i]) * 20.0) / 20.0
        if k_pl not in psf_pl_cache:
            psf_pl_cache[k_pl] = make_sed_chromatic_megacam_r_psf(
                galsim,
                lib.r_grid_nm,
                lib.powerlaw_photon_weights_from_gr(k_pl),
                psf_fwhm_arcsec=psf_fwhm_arcsec,
                psf_beta=psf_beta,
                kolmogorov_alpha=kolmogorov_alpha,
                zenith_deg=zenith_deg,
                n_coadd_epochs=n_coadd_epochs,
            )
        p_gal_pl = psf_pl_cache[k_pl]

        # Per-object color-corrected deconvolution PSF: dilate star PSF by sqrt(1 + delta_T/T)
        dil = float(np.sqrt(max(1.0 + float(dt_pred[i]), 0.85)))
        k_dil = round(dil * 2000.0) / 2000.0
        if k_dil not in psf_corr_im_cache:
            psf_corr_im_cache[k_dil] = psf_star_real.dilate(k_dil).drawImage(
                nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec
            )
        psf_im_corr = psf_corr_im_cache[k_dil]

        ref_arr = galsim.Convolve(prof.shear(g1=e1_0, g2=e2_0), psf_star_real).drawImage(
            nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec
        ).array
        noise_sigma = float(np.sqrt(np.sum(ref_arr**2)) / max(float(snr_arr[i]), 5.0))
        noises = [
            rng.normal(0.0, noise_sigma, size=(stamp_size, stamp_size)),
            rng.normal(0.0, noise_sigma, size=(stamp_size, stamp_size)),
        ]

        gal_ok = True
        g_vals: dict[str, list[float]] = {k: [] for k in keys}
        for r_idx, rot_sign in enumerate((1.0, -1.0)):
            p_rot = prof.shear(g1=rot_sign * e1_0, g2=rot_sign * e2_0)
            noise_arr = noises[r_idx]
            for g_app in (+shear_step, -shear_step):
                p_sh = p_rot.shear(g1=g_app, g2=0.0)
                arr_ach_r = (
                    galsim.Convolve(p_sh, psf_star_real)
                    .drawImage(nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec)
                    .array
                    + noise_arr
                )
                arr_chr_r = (
                    galsim.Convolve(p_sh, p_gal_real)
                    .drawImage(nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec)
                    .array
                    + noise_arr
                )
                arr_ach_p = (
                    galsim.Convolve(p_sh, psf_star_pl)
                    .drawImage(nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec)
                    .array
                    + noise_arr
                )
                arr_chr_p = (
                    galsim.Convolve(p_sh, p_gal_pl)
                    .drawImage(nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec)
                    .array
                    + noise_arr
                )
                branches = [
                    ("achrom_real", arr_ach_r, psf_im_star_real),
                    ("chrom_real", arr_chr_r, psf_im_star_real),
                    ("chrom_corr", arr_chr_r, psf_im_corr),
                    ("achrom_pl", arr_ach_p, psf_im_star_pl),
                    ("chrom_pl", arr_chr_p, psf_im_star_pl),
                ]
                for bkey, arr_b, pim in branches:
                    ok, g1_m, _g2_m, tr = _measure_hsm_shear(
                        arr_b, pim, pixel_scale_arcsec, galsim, shear_est=shear_est
                    )
                    if not ok or tr < t_ratio_min:
                        gal_ok = False
                        break
                    g_vals[bkey].append(g1_m)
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

    n_meas = len(m_lists["achrom_real"])
    if n_meas < 2:
        nan = float("nan")
        return RealisticChromaticBiasResult(
            label=label, shear_est=shear_est, n_requested=n_gal, n_measured=n_meas,
            pass_rate=n_meas / max(n_gal, 1), star_gr_ref=star_gr_ref, z_med=float(np.median(z_arr)),
            dm_chrom_realistic=nan, dm_chrom_realistic_err=nan,
            dm_chrom_powerlaw=nan, dm_chrom_powerlaw_err=nan,
            dm_sed_structure_delta=nan, dm_sed_structure_delta_err=nan,
            dm_chrom_corrected=nan, dm_chrom_corrected_err=nan,
            mean_dt_over_t_before=float(np.mean(dt_before)),
            mean_dt_over_t_after=float(np.mean(dt_after)),
            correction_c1_per_mag=corr_fit.c1,
        )

    arrs = {k: np.asarray(m_lists[k], dtype=np.float64) for k in keys}

    def _ms(a: np.ndarray) -> tuple[float, float]:
        return float(np.mean(a)), float(np.std(a, ddof=1) / np.sqrt(len(a)))

    dm_r_arr = arrs["chrom_real"] - arrs["achrom_real"]
    dm_p_arr = arrs["chrom_pl"] - arrs["achrom_pl"]
    dm_c_arr = arrs["chrom_corr"] - arrs["achrom_real"]

    dm_r, dm_re = _ms(dm_r_arr)
    dm_p, dm_pe = _ms(dm_p_arr)
    dm_sd, dm_sde = _ms(dm_r_arr - dm_p_arr)
    dm_c, dm_ce = _ms(dm_c_arr)

    return RealisticChromaticBiasResult(
        label=label,
        shear_est=shear_est,
        n_requested=n_gal,
        n_measured=n_meas,
        pass_rate=float(n_meas / max(n_gal, 1)),
        star_gr_ref=star_gr_ref,
        z_med=float(np.median(z_arr)),
        dm_chrom_realistic=dm_r,
        dm_chrom_realistic_err=dm_re,
        dm_chrom_powerlaw=dm_p,
        dm_chrom_powerlaw_err=dm_pe,
        dm_sed_structure_delta=dm_sd,
        dm_sed_structure_delta_err=dm_sde,
        dm_chrom_corrected=dm_c,
        dm_chrom_corrected_err=dm_ce,
        mean_dt_over_t_before=float(np.mean(dt_before)),
        mean_dt_over_t_after=float(np.mean(dt_after)),
        correction_c1_per_mag=corr_fit.c1,
    )


# ---------------------------------------------------------------------------
# 2. UNIONS ngmix/Metacal-Faithful Positive-R_sel Selection Model (No |e|<=0.80)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NgmixSelectionCuts:
    """UNIONS v2.0.0 ngmix/Metacal-faithful lower size-ratio and SNR cuts (NO hard |e| <= 0.80).

    Uses trace second-moment size ratio T_gal / T_PSF = (T_obs - T_PSF) / T_PSF where
    T_obs = Q_xx + Q_yy = 2 * sigma_det^2 / sqrt(1 - |e|^2). Because T_obs grows under shear
    for aligned galaxies, a lower T_gal / T_PSF cut yields positive R_sel (~+0.025..+0.035),
    matching real UNIONS v2.0.0 ngmix Metacal (R_sel = +0.0287).
    """

    snr_min: float = 10.0
    t_ratio_min: float = 0.65
    detect_peak_snr_min: float = 4.0
    e_max: float | None = None  # Explicitly disabled by default (matches UNIONS ngmix Metacal)


def _psf_second_moments(psf_im: Any, galsim_mod: Any) -> tuple[float, np.ndarray]:
    """Return PSF trace T_PSF and (Q_xx, Q_yy, Q_xy) in pixels^2 from FindAdaptiveMom."""
    m = galsim_mod.hsm.FindAdaptiveMom(psf_im, strict=True)
    e1, e2 = float(m.observed_shape.e1), float(m.observed_shape.e2)
    t_psf = 2.0 * float(m.moments_sigma) ** 2 / float(np.sqrt(max(1.0 - e1 * e1 - e2 * e2, 1e-6)))
    q_psf = np.array([0.5 * t_psf * (1.0 + e1), 0.5 * t_psf * (1.0 - e1), 0.5 * t_psf * e2], dtype=np.float64)
    return t_psf, q_psf


def measure_ngmix_like_moments(
    img_arr: np.ndarray,
    t_psf: float,
    q_psf: np.ndarray,
    noise_sigma: float,
    scale: float,
    galsim_mod: Any,
    cuts: NgmixSelectionCuts,
) -> tuple[bool, float, float, float, float]:
    """Measure UNIONS ngmix-faithful PSF-deconvolved adaptive moments & trace T_gal/T_PSF selection.

    Returns ``(passed, g1, g2, snr_meas, t_ratio)``. Never applies an artificial |e| <= 0.80 clip
    unless explicitly requested in ``cuts.e_max``.
    """
    cy, cx = img_arr.shape[0] // 2, img_arr.shape[1] // 2
    sub = img_arr[cy - 3 : cy + 4, cx - 3 : cx + 4]
    peak_snr = float(np.max(sub) / max(noise_sigma, 1e-12))

    im = galsim_mod.ImageF(img_arr.astype(np.float32), scale=scale)
    try:
        m = galsim_mod.hsm.FindAdaptiveMom(im, strict=True)
    except Exception:
        return False, np.nan, np.nan, np.nan, np.nan

    e1, e2 = float(m.observed_shape.e1), float(m.observed_shape.e2)
    e2_sq = e1 * e1 + e2 * e2
    sig = float(m.moments_sigma)
    amp = float(m.moments_amp)
    if not (np.isfinite(e1) and np.isfinite(e2) and np.isfinite(sig) and sig > 0.2 and e2_sq < 0.999):
        return False, np.nan, np.nan, np.nan, np.nan

    # Exact trace T_obs = Q_xx + Q_yy (grows with |e| at fixed area, driving positive R_sel!)
    t_obs = 2.0 * sig * sig / float(np.sqrt(1.0 - e2_sq))
    qxx = 0.5 * t_obs * (1.0 + e1) - float(q_psf[0])
    qyy = 0.5 * t_obs * (1.0 - e1) - float(q_psf[1])
    qxy = 0.5 * t_obs * e2 - float(q_psf[2])
    t_gal = qxx + qyy
    t_ratio = t_gal / max(t_psf, 1e-12)

    det = qxx * qyy - qxy * qxy
    if t_gal > 0.0 and det > 0.0:
        denom = t_gal + 2.0 * float(np.sqrt(det))
        g1 = (qxx - qyy) / denom
        g2 = (2.0 * qxy) / denom
    else:
        # Regularized fallback so Sheldon-Huff R_sel can evaluate e_0 cleanly near threshold
        g1 = (qxx - qyy) / max(t_obs, 1e-6)
        g2 = (2.0 * qxy) / max(t_obs, 1e-6)

    if not (np.isfinite(g1) and np.isfinite(g2)):
        return False, np.nan, np.nan, np.nan, t_ratio

    snr_meas = float(amp / (max(noise_sigma, 1e-12) * np.sqrt(4.0 * np.pi) * sig))
    passed = (
        (peak_snr >= cuts.detect_peak_snr_min)
        and (snr_meas >= cuts.snr_min)
        and (t_ratio >= cuts.t_ratio_min)
    )
    if cuts.e_max is not None:
        passed = passed and (float(np.hypot(g1, g2)) <= cuts.e_max)
    return bool(passed), float(g1), float(g2), snr_meas, float(t_ratio)


def calibrate_positive_rsel_t_cut(
    hlr_arcsec: np.ndarray,
    sersic_n: np.ndarray,
    e_mag: np.ndarray,
    snr: np.ndarray,
    *,
    target_rsel: float = 0.0287,
    t_grid: tuple[float, ...] = (0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.05, 1.15),
    snr_min: float = 10.0,
    hlr_preselect_scale: float = 1.0,
    psf_fwhm_arcsec: float = 0.70,
    psf_beta: float = 3.5,
    pixel_scale_arcsec: float = 0.187,
    stamp_size: int = 48,
    shear_step: float = 0.02,
    seed: int = 777,
) -> dict[str, Any]:
    """Calibrate lower trace T_gal/T_PSF threshold on isolated galaxies to match target positive R_sel."""
    import galsim

    n_gal = len(hlr_arcsec)
    hlr = np.clip(np.asarray(hlr_arcsec, dtype=np.float64) * float(hlr_preselect_scale), 0.06, 2.5)
    n_ser = np.clip(np.asarray(sersic_n, dtype=np.float64), 0.4, 5.0)
    em = np.clip(np.asarray(e_mag, dtype=np.float64), 0.0, 0.70)
    snr_arr = np.broadcast_to(np.asarray(snr, dtype=np.float64), (n_gal,))

    rng = np.random.default_rng(seed)
    phi = rng.uniform(0.0, np.pi, size=n_gal)
    psf = galsim.Moffat(beta=psf_beta, fwhm=psf_fwhm_arcsec)
    psf_im = psf.drawImage(nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec)
    t_psf, q_psf = _psf_second_moments(psf_im, galsim)

    e0 = np.full((n_gal, 2), np.nan)
    ep = np.full((n_gal, 2), np.nan)
    em_ = np.full((n_gal, 2), np.nan)
    tr0 = np.full((n_gal, 2), np.nan)
    trp = np.full((n_gal, 2), np.nan)
    trm = np.full((n_gal, 2), np.nan)
    sn0 = np.full((n_gal, 2), np.nan)
    snp = np.full((n_gal, 2), np.nan)
    snm = np.full((n_gal, 2), np.nan)
    pk0 = np.full((n_gal, 2), np.nan)
    pkp = np.full((n_gal, 2), np.nan)
    pkm = np.full((n_gal, 2), np.nan)

    dummy_cuts = NgmixSelectionCuts(snr_min=0.0, t_ratio_min=-10.0, detect_peak_snr_min=0.0, e_max=None)
    cy, cx = stamp_size // 2, stamp_size // 2
    for i in range(n_gal):
        prof = _make_galaxy_profile(galsim, hlr_arcsec=float(hlr[i]), flux=1.0, sersic_n=float(n_ser[i]), model="sersic")
        e1_0, e2_0 = float(em[i] * np.cos(2.0 * phi[i])), float(em[i] * np.sin(2.0 * phi[i]))
        ref = galsim.Convolve(prof.shear(g1=e1_0, g2=e2_0), psf).drawImage(
            nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec
        ).array
        nsig = float(np.sqrt(np.sum(ref**2)) / max(float(snr_arr[i]), 5.0))
        for r_idx, rs in enumerate((1.0, -1.0)):
            pr = prof.shear(g1=rs * e1_0, g2=rs * e2_0)
            narr = rng.normal(0.0, nsig, size=(stamp_size, stamp_size))
            for g_a, e_a, tr_a, sn_a, pk_a in [
                (0.0, e0, tr0, sn0, pk0),
                (+shear_step, ep, trp, snp, pkp),
                (-shear_step, em_, trm, snm, pkm),
            ]:
                obj = pr if g_a == 0.0 else pr.shear(g1=g_a, g2=0.0)
                arr = galsim.Convolve(obj, psf).drawImage(
                    nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec
                ).array + narr
                _, g1_m, _, snr_m, tr_m = measure_ngmix_like_moments(
                    arr, t_psf, q_psf, nsig, pixel_scale_arcsec, galsim, dummy_cuts
                )
                e_a[i, r_idx] = g1_m
                tr_a[i, r_idx] = tr_m
                sn_a[i, r_idx] = snr_m
                pk_a[i, r_idx] = float(np.max(arr[cy - 3 : cy + 4, cx - 3 : cx + 4]) / max(nsig, 1e-12))

    scan = []
    best_t = float(t_grid[0])
    best_diff = float("inf")
    for tmin in t_grid:
        s0 = np.isfinite(e0) & (tr0 >= tmin) & (sn0 >= snr_min) & (pk0 >= 4.0)
        sp = np.isfinite(ep) & (trp >= tmin) & (snp >= snr_min) & (pkp >= 4.0)
        sm = np.isfinite(em_) & (trm >= tmin) & (snm >= snr_min) & (pkm >= 4.0)
        summ = compute_selection_response_from_branches(e0, ep, em_, s0, sp, sm, shear_step)
        row = {
            "t_ratio_min": float(tmin),
            "pass_rate_0": summ.pass_rate_0,
            "R_tot": summ.R_tot,
            "R_shear": summ.R_shear,
            "R_sel": summ.R_sel,
            "R_sel_err": summ.R_sel_err,
        }
        scan.append(row)
        if np.isfinite(summ.R_sel) and abs(summ.R_sel - target_rsel) < best_diff:
            best_diff = abs(summ.R_sel - target_rsel)
            best_t = float(tmin)

    return {"best_t_ratio_min": best_t, "target_rsel": float(target_rsel), "scan": scan}


@dataclass(frozen=True)
class PositiveRselBlendResult:
    """UNIONS ngmix-faithful positive-R_sel decomposition for co-sheared vs projection blends."""

    cuts: NgmixSelectionCuts
    iso: BranchResponseSummary
    coshear: BranchResponseSummary
    primary: BranchResponseSummary
    companion: BranchResponseSummary
    gal_star: BranchResponseSummary
    dm_coshear: dict[str, float]
    dm_primary: dict[str, float]
    dm_gal_star: dict[str, float]


def simulate_positive_rsel_blend_response(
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
    cuts: NgmixSelectionCuts | None = None,
    psf_fwhm_arcsec: float = 0.70,
    psf_beta: float = 3.5,
    pixel_scale_arcsec: float = 0.187,
    stamp_size: int = 48,
    shear_step: float = 0.02,
    seed: int = 42,
) -> PositiveRselBlendResult:
    """90-degree CRN GalSim blend simulator using UNIONS ngmix-faithful positive-R_sel cuts."""
    import galsim

    sel_cuts = NgmixSelectionCuts() if cuts is None else cuts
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
    t_psf, q_psf = _psf_second_moments(psf_im, galsim)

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

            g0_scenes = {"iso": p_rot, "blend0": p_rot + c_unsh, "gs": p_rot + s_unsh}
            g0_res: dict[str, tuple[bool, float]] = {}
            for k0, obj0 in g0_scenes.items():
                arr0 = galsim.Convolve(obj0, psf).drawImage(
                    nx=stamp_size, ny=stamp_size, scale=pixel_scale_arcsec
                ).array + noise_arr
                ok0, g1_0, _, _, _ = measure_ngmix_like_moments(
                    arr0, t_psf, q_psf, noise_sigma, pixel_scale_arcsec, galsim, sel_cuts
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
                    ok, g1_m, _, _, _ = measure_ngmix_like_moments(
                        arr, t_psf, q_psf, noise_sigma, pixel_scale_arcsec, galsim, sel_cuts
                    )
                    s_dict[key][i, r_idx] = ok
                    e_dict[key][i, r_idx] = g1_m

    summaries = {
        k: compute_selection_response_from_branches(e0_d[k], ep_d[k], em_d[k], s0_d[k], sp_d[k], sm_d[k], shear_step)
        for k in scene_names
    }
    iso_tup = (e0_d["iso"], ep_d["iso"], em_d["iso"], s0_d["iso"], sp_d["iso"], sm_d["iso"])
    return PositiveRselBlendResult(
        cuts=sel_cuts,
        iso=summaries["iso"],
        coshear=summaries["co"],
        primary=summaries["prim"],
        companion=summaries["comp"],
        gal_star=summaries["gs"],
        dm_coshear=_paired_dm_jackknife((e0_d["co"], ep_d["co"], em_d["co"], s0_d["co"], sp_d["co"], sm_d["co"]), iso_tup, shear_step),
        dm_primary=_paired_dm_jackknife((e0_d["prim"], ep_d["prim"], em_d["prim"], s0_d["prim"], sp_d["prim"], sm_d["prim"]), iso_tup, shear_step),
        dm_gal_star=_paired_dm_jackknife((e0_d["gs"], ep_d["gs"], em_d["gs"], s0_d["gs"], sp_d["gs"], sm_d["gs"]), iso_tup, shear_step),
    )


@dataclass(frozen=True)
class PositiveRselMorphologyResult:
    """UNIONS ngmix-faithful positive-R_sel decomposition for DR1 vs narcissus.population morphology."""

    cuts: NgmixSelectionCuts
    narcissus_sersic: BranchResponseSummary
    dr1_sersic: BranchResponseSummary
    dr1_bulge_disk: BranchResponseSummary
    dm_dr1_sersic_vs_narcissus: dict[str, float]
    dm_dr1_bd_vs_narcissus: dict[str, float]
    dm_dr1_bd_vs_dr1_sersic: dict[str, float]


def simulate_positive_rsel_morphology_bias(
    hlr_narcissus: np.ndarray,
    sersic_n_narcissus: np.ndarray,
    e_mag_narcissus: np.ndarray,
    hlr_dr1: np.ndarray,
    sersic_n_dr1: np.ndarray,
    e_mag_dr1: np.ndarray,
    *,
    snr: np.ndarray | float = 20.0,
    cuts: NgmixSelectionCuts | None = None,
    psf_fwhm_arcsec: float = 0.70,
    psf_beta: float = 3.5,
    pixel_scale_arcsec: float = 0.187,
    stamp_size: int = 48,
    shear_step: float = 0.02,
    seed: int = 123,
) -> PositiveRselMorphologyResult:
    """Decompose DR1 vs narcissus.population morphology shift under positive-R_sel ngmix-like cuts."""
    import galsim

    sel_cuts = NgmixSelectionCuts() if cuts is None else cuts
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
    t_psf, q_psf = _psf_second_moments(psf_im, galsim)
    phi = rng.uniform(0.0, np.pi, size=n_gal)

    keys = ("narc_ser", "dr1_ser", "dr1_bd")
    e0_d = {k: np.full((n_gal, 2), np.nan) for k in keys}
    ep_d = {k: np.full((n_gal, 2), np.nan) for k in keys}
    em_d = {k: np.full((n_gal, 2), np.nan) for k in keys}
    s0_d = {k: np.zeros((n_gal, 2), dtype=bool) for k in keys}
    sp_d = {k: np.zeros((n_gal, 2), dtype=bool) for k in keys}
    sm_d = {k: np.zeros((n_gal, 2), dtype=bool) for k in keys}

    for i in range(n_gal):
        c2, s2 = float(np.cos(2.0 * phi[i])), float(np.sin(2.0 * phi[i]))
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
                    ok, g1_m, _, _, _ = measure_ngmix_like_moments(
                        arr, t_psf, q_psf, noise_sigma, pixel_scale_arcsec, galsim, sel_cuts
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

    return PositiveRselMorphologyResult(
        cuts=sel_cuts,
        narcissus_sersic=summaries["narc_ser"],
        dr1_sersic=summaries["dr1_ser"],
        dr1_bulge_disk=summaries["dr1_bd"],
        dm_dr1_sersic_vs_narcissus=_paired_dm_jackknife(dr1s_tup, narc_tup, shear_step),
        dm_dr1_bd_vs_narcissus=_paired_dm_jackknife(dr1b_tup, narc_tup, shear_step),
        dm_dr1_bd_vs_dr1_sersic=_paired_dm_jackknife(dr1b_tup, dr1s_tup, shear_step),
    )



# ---------------------------------------------------------------------------
# 3. BFE vs True Chromatic PSF Decomposition & 2D Spatial Power-Spectrum Bias
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BfeChromaticitySummary:
    """Deconfounded Brighter-Fatter Effect (BFE) vs true chromatic PSF size slope summary."""

    n: int
    dmag_dgr: float
    raw_dt_slope_per_mag: float
    raw_dt_slope_se: float
    np_mag_ctrl_dt_slope_per_mag: float
    np_mag_ctrl_dt_slope_se: float
    bfe_confound_delta_slope: float
    bfe_confound_fraction: float
    ols_gr_coef: float
    ols_gr_se: float
    ols_mag_coef: float
    ols_mag_se: float
    ols_flux19_coef: float
    ols_flux19_se: float


def decompose_bfe_and_chromaticity(
    gr_color: np.ndarray,
    mag: np.ndarray,
    dt_rel: np.ndarray,
    *,
    mag_lo: float = 18.0,
    mag_hi: float = 22.0,
    n_mag_bins: int = 40,
) -> BfeChromaticitySummary:
    """Separate raw d(dT/T)/d(g-r) into Brighter-Fatter x color-magnitude confound vs true chromaticity.

    Combines:
      1. Non-parametric fine-magnitude-bin demeaning (subtracting exact mean dT/T(MAG) in
         ``n_mag_bins`` bins over ``[mag_lo, mag_hi]``) before regressing on ``g - r``;
      2. Joint HC1-robust OLS ``dT/T ~ 1 + (g-r) + (MAG - 20) + 10^{-0.4(MAG - 19)}``.
    """
    gr = np.asarray(gr_color, dtype=np.float64)
    m = np.asarray(mag, dtype=np.float64)
    dt = np.asarray(dt_rel, dtype=np.float64)
    ok = np.isfinite(gr) & np.isfinite(m) & np.isfinite(dt) & (m >= mag_lo) & (m <= mag_hi)
    gr, m, dt = gr[ok], m[ok], dt[ok]
    n = len(gr)
    if n < 10:
        raise ValueError(f"Need >= 10 valid stars for BFE decomposition, got {n}")

    def _uni(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        dx = x - float(np.mean(x))
        dy = y - float(np.mean(y))
        sxx = float(np.sum(dx * dx))
        b = float(np.sum(dx * dy) / max(sxx, 1e-18))
        r = dy - b * dx
        se = float(np.sqrt(np.sum((dx * r) ** 2)) / max(sxx, 1e-18))
        return b, se

    dmag_dgr, _ = _uni(gr, m)
    raw_slope, raw_se = _uni(gr, dt)

    edges = np.linspace(mag_lo, mag_hi, max(int(n_mag_bins), 4) + 1)
    bidx = np.clip(np.digitize(m, edges) - 1, 0, len(edges) - 2)
    counts = np.bincount(bidx, minlength=len(edges) - 1).astype(np.float64)
    dt_means = np.where(counts > 0, np.bincount(bidx, weights=dt, minlength=len(edges) - 1) / np.maximum(counts, 1.0), 0.0)
    gr_means = np.where(counts > 0, np.bincount(bidx, weights=gr, minlength=len(edges) - 1) / np.maximum(counts, 1.0), 0.0)
    # Exact Frisch-Waugh-Lovell (FWL) within-magnitude-bin demeaning of BOTH y and x
    dt_ctrl = dt - dt_means[bidx]
    gr_ctrl = gr - gr_means[bidx]
    ctrl_slope, ctrl_se = _uni(gr_ctrl, dt_ctrl)

    flux19 = 10.0 ** (-0.4 * (m - 19.0))
    X = np.column_stack([np.ones(n, dtype=np.float64), gr, m - 20.0, flux19])
    xtx = X.T @ X
    beta = np.linalg.solve(xtx, X.T @ dt)
    resid = dt - X @ beta
    xtx_inv = np.linalg.inv(xtx)
    Xr = X * resid[:, None]
    cov = (n / max(n - X.shape[1], 1)) * (xtx_inv @ (Xr.T @ Xr) @ xtx_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))

    delta_bfe = raw_slope - ctrl_slope
    frac_bfe = delta_bfe / raw_slope if abs(raw_slope) > 1e-12 else 0.0

    return BfeChromaticitySummary(
        n=int(n),
        dmag_dgr=float(dmag_dgr),
        raw_dt_slope_per_mag=float(raw_slope),
        raw_dt_slope_se=float(raw_se),
        np_mag_ctrl_dt_slope_per_mag=float(ctrl_slope),
        np_mag_ctrl_dt_slope_se=float(ctrl_se),
        bfe_confound_delta_slope=float(delta_bfe),
        bfe_confound_fraction=float(frac_bfe),
        ols_gr_coef=float(beta[1]),
        ols_gr_se=float(se[1]),
        ols_mag_coef=float(beta[2]),
        ols_mag_se=float(se[2]),
        ols_flux19_coef=float(beta[3]),
        ols_flux19_se=float(se[3]),
    )


def fit_effective_chromatic_alpha(
    gr_mids: np.ndarray,
    dt_ctrl_means: np.ndarray,
    dt_ctrl_se: np.ndarray,
    *,
    zenith_deg: float = 35.0,
    psf_fwhm_arcsec: float = 0.70,
    sed_lib: MegacamSEDLibrary | None = None,
) -> dict[str, float]:
    """Fit effective wavelength power-law exponent alpha_eff (T ~ lambda^{2 alpha_eff} + DCR)
    to a magnitude-controlled stellar dT/T(g-r) curve."""
    from scipy.optimize import minimize_scalar

    lib = load_megacam_sed_library() if sed_lib is None else sed_lib
    gr_m = np.asarray(gr_mids, dtype=np.float64)
    yt = np.asarray(dt_ctrl_means, dtype=np.float64)
    se = np.asarray(dt_ctrl_se, dtype=np.float64)
    w_inv = 1.0 / np.maximum(se**2, 1e-14)
    w_stars = [lib.star_photon_weights_from_gr(float(c)) for c in gr_m]

    def _curve(alpha: float) -> np.ndarray:
        t_rel = np.array(
            [
                lib.chromatic_psf_moments(
                    w, kolmogorov_alpha=alpha, zenith_deg=zenith_deg, psf_fwhm_arcsec=psf_fwhm_arcsec
                )["total_t_rel"]
                for w in w_stars
            ],
            dtype=np.float64,
        )
        return (t_rel - np.mean(t_rel)) / np.mean(t_rel)

    def _chi2(alpha: float) -> float:
        ym = _curve(alpha)
        c0 = float(np.sum(w_inv * (yt - ym)) / np.sum(w_inv))
        return float(np.sum(w_inv * (yt - (ym + c0)) ** 2))

    opt = minimize_scalar(_chi2, bounds=(-1.2, 0.2), method="bounded")
    a_best = float(opt.x)
    ym_best = _curve(a_best)
    c0_best = float(np.sum(w_inv * (yt - ym_best)) / np.sum(w_inv))
    resid = yt - (ym_best + c0_best)
    return {
        "alpha_eff": a_best,
        "offset": c0_best,
        "rms_resid": float(np.sqrt(np.mean(resid**2))),
    }


@dataclass(frozen=True)
class SpatialChromaticPowerBiasResult:
    """2D footprint spatial chromatic bias on cosmic shear C_ell and xi_+(theta) (mock-only!)."""

    label: str
    m_mean: float
    m_std_footprint: float
    ell_centers: np.ndarray
    delta_cl_over_cl: np.ndarray
    delta_cl_over_cl_se: np.ndarray
    delta_cl_mean_only: float
    delta_cl_spatial_only: np.ndarray
    theta_arcmin: np.ndarray
    delta_xip_over_xip: np.ndarray
    w_m_theta: np.ndarray


def compute_spatial_chromatic_cl_and_xip_bias(
    m_map: np.ndarray,
    mask: np.ndarray,
    cl_theory_ee: np.ndarray,
    *,
    label: str = "S3",
    de1_map: np.ndarray | None = None,
    de2_map: np.ndarray | None = None,
    ell_bins: np.ndarray | None = None,
    theta_arcmin: np.ndarray | None = None,
    n_mc: int = 32,
    seed: int = 202612,
) -> SpatialChromaticPowerBiasResult:
    """Propagate a 2D spatial multiplicative chromatic bias map m(n) (and optional additive
    chromatic ellipticity maps de1(n), de2(n)) across a real survey footprint mask onto
    analytic/mock cosmic shear C_ell^{EE} and real-space xi_+(theta).

    STRICT HARD BLINDING WALL:
    - Uses ONLY star-photometry-derived spatial maps m(n) + analytic theory C_ell^{EE}
      and synthetic Gaussian lensing realizations (NEVER real galaxy shear!).
    """
    import healpy as hp

    m_arr = np.asarray(m_map, dtype=np.float64)
    msk = np.asarray(mask, dtype=bool)
    nside = hp.npix2nside(len(m_arr))
    lmax = min(len(cl_theory_ee) - 1, 3 * nside - 1)
    cl_ee = np.asarray(cl_theory_ee[: lmax + 1], dtype=np.float64)
    cl_zero = np.zeros_like(cl_ee)

    m_valid = m_arr[msk]
    m_mean = float(np.mean(m_valid))
    m_std = float(np.std(m_valid))
    dm_map = np.where(msk, m_arr - m_mean, 0.0)
    m_full = np.where(msk, m_arr, 0.0)
    w_mask = msk.astype(np.float64)

    has_add = de1_map is not None and de2_map is not None
    add_q = np.where(msk, np.asarray(de1_map, dtype=np.float64), 0.0) if has_add else None
    add_u = np.where(msk, np.asarray(de2_map, dtype=np.float64), 0.0) if has_add else None

    if ell_bins is None:
        ell_bins = np.array([10, 20, 35, 55, 80, 110, 150, 190], dtype=np.int32)
    ell_bins = np.asarray(ell_bins, dtype=np.int32)
    ell_bins = ell_bins[ell_bins <= lmax]
    ell_centers = 0.5 * (ell_bins[:-1] + ell_bins[1:])
    n_eb = len(ell_centers)

    # Exact Monte Carlo pseudo-C_ell comparison on the real footprint mask (CRN pairs: biased vs true!)
    rng = np.random.default_rng(seed)
    rel_tot = np.empty((n_mc, n_eb), dtype=np.float64)
    rel_spatial = np.empty((n_mc, n_eb), dtype=np.float64)
    ell_arr = np.arange(lmax + 1, dtype=np.float64)

    for k in range(n_mc):
        # Deterministic seed per realization via numpy RNG -> healpy synfast
        np.random.seed(int(rng.integers(0, 2**31 - 1)))
        _, q_true, u_true = hp.synfast([cl_zero, cl_ee, cl_zero, cl_zero], nside=nside, lmax=lmax, pol=True, new=True)
        q_m = q_true * w_mask
        u_m = u_true * w_mask
        cl_true_mc = hp.anafast([np.zeros_like(q_m), q_m, u_m], lmax=lmax, pol=True)[1]

        q_bias = q_m * (1.0 + m_full) + (add_q if has_add else 0.0)
        u_bias = u_m * (1.0 + m_full) + (add_u if has_add else 0.0)
        cl_bias_mc = hp.anafast([np.zeros_like(q_bias), q_bias, u_bias], lmax=lmax, pol=True)[1]

        # Spatial-modulation-only (zero-mean dm_map)
        q_sp = q_m * (1.0 + dm_map)
        u_sp = u_m * (1.0 + dm_map)
        cl_sp_mc = hp.anafast([np.zeros_like(q_sp), q_sp, u_sp], lmax=lmax, pol=True)[1]

        for bi in range(n_eb):
            lo, hi = int(ell_bins[bi]), int(ell_bins[bi + 1])
            sel = (ell_arr >= lo) & (ell_arr < hi)
            denom = float(np.mean(cl_true_mc[sel]))
            rel_tot[k, bi] = float(np.mean(cl_bias_mc[sel] - cl_true_mc[sel])) / max(denom, 1e-30)
            rel_spatial[k, bi] = float(np.mean(cl_sp_mc[sel] - cl_true_mc[sel])) / max(denom, 1e-30)

    dcl_mean = np.mean(rel_tot, axis=0)
    dcl_se = np.std(rel_tot, axis=0, ddof=1) / np.sqrt(max(n_mc, 1))
    dcl_sp = np.mean(rel_spatial, axis=0)

    # Real-space exact multiplicative relation: Delta xi_+ / xi_+ = 2*m_mean + m_mean^2 + w_m(theta)
    # Compute w_m(theta) directly from the angular power spectrum C_ell^{dm} of the masked dm_map / f_sky!
    f_sky = float(np.mean(w_mask))
    cl_dm = hp.anafast(dm_map, lmax=lmax) / max(f_sky, 1e-6)
    if theta_arcmin is None:
        theta_arcmin = np.geomspace(5.0, 250.0, 12)
    th_arc = np.asarray(theta_arcmin, dtype=np.float64)
    cos_th = np.cos(np.deg2rad(th_arc / 60.0))
    from scipy.special import eval_legendre

    w_m_th = np.empty(len(th_arc), dtype=np.float64)
    fac = (2.0 * ell_arr + 1.0) / (4.0 * np.pi)
    for ti, cth in enumerate(cos_th):
        p_ell = np.array([eval_legendre(int(l), cth) for l in ell_arr], dtype=np.float64)
        w_m_th[ti] = float(np.sum(fac * cl_dm * p_ell))

    # Optional additive xi_+^add / xi_+^true
    dxip_over_xip = (2.0 * m_mean + m_mean * m_mean) + w_m_th
    if has_add:
        cl_add_ee = hp.anafast([np.zeros_like(add_q), add_q, add_u], lmax=lmax, pol=True)[1] / max(f_sky, 1e-6)
        # Approximate xi_+ ratio using (2l+1) J_0(l theta) / 2pi (flat-sky accurate to <1% for theta < 4 deg)
        from scipy.special import j0

        th_rad = np.deg2rad(th_arc / 60.0)
        for ti, tr in enumerate(th_rad):
            k_j0 = (2.0 * ell_arr + 1.0) / (4.0 * np.pi) * j0(ell_arr * tr)
            xip_true = float(np.sum(k_j0[2:] * cl_ee[2:]))
            xip_add = float(np.sum(k_j0[2:] * cl_add_ee[2:]))
            if abs(xip_true) > 1e-20:
                dxip_over_xip[ti] += xip_add / xip_true

    return SpatialChromaticPowerBiasResult(
        label=label,
        m_mean=m_mean,
        m_std_footprint=m_std,
        ell_centers=ell_centers,
        delta_cl_over_cl=dcl_mean,
        delta_cl_over_cl_se=dcl_se,
        delta_cl_mean_only=float(2.0 * m_mean + m_mean * m_mean),
        delta_cl_spatial_only=dcl_sp,
        theta_arcmin=th_arc,
        delta_xip_over_xip=dxip_over_xip,
        w_m_theta=w_m_th,
    )


# ---------------------------------------------------------------------------
# 40-CCD MegaCam focal-plane chromatic optics, outer-row steps & QSO checks
# ---------------------------------------------------------------------------

MEGACAM_CCD_NX = 2048.0
MEGACAM_CCD_NY = 4612.0
MEGACAM_PIXSCALE_ARCSEC = 0.187


def megacam_ccd_grid_position(ccd_nb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (row, col, region_code) for CFHT MegaCam 40-CCD mosaic.

    Layout:
      - CCDs 0..35: central 4 rows x 9 columns (row = ccd // 9 in 0..3, col = ccd % 9 in 0..8)
      - CCDs 36..39: 4 outer 'ear' CCDs flanking rows 1 & 2:
          36 -> (row=1, col=-1), 37 -> (row=1, col=9),
          38 -> (row=2, col=-1), 39 -> (row=2, col=9)
    Region codes:
      - 0: inner rows (rows 1 & 2, CCDs 9..26)
      - 1: outer rows (rows 0 & 3, CCDs 0..8 and 27..35)
      - 2: ear CCDs (CCDs 36..39)
    """
    ccd = np.asarray(ccd_nb, dtype=np.int32)
    col = np.where(ccd < 36, ccd % 9, np.where((ccd == 36) | (ccd == 38), -1, 9)).astype(np.int32)
    row = np.where(ccd < 36, ccd // 9, np.where((ccd == 36) | (ccd == 37), 1, 2)).astype(np.int32)
    region = np.where(ccd >= 36, 2, np.where((row == 1) | (row == 2), 0, 1)).astype(np.int32)
    return row, col, region


def megacam_focal_plane_coords(
    ccd_nb: np.ndarray,
    x_pix: np.ndarray,
    y_pix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map MegaCam (CCD_NB, X, Y) to focal-plane (x_deg, y_deg, r_deg, phi_rad).

    Center of the 4x9 central mosaic is at (col=4.0, x=NX/2), (row=1.5, y=NY/2).
    """
    row, col, _ = megacam_ccd_grid_position(ccd_nb)
    x = np.asarray(x_pix, dtype=np.float64)
    y = np.asarray(y_pix, dtype=np.float64)
    pix_deg = MEGACAM_PIXSCALE_ARCSEC / 3600.0
    x_deg = ((col.astype(np.float64) - 4.0) * MEGACAM_CCD_NX + (x - 0.5 * MEGACAM_CCD_NX)) * pix_deg
    y_deg = ((row.astype(np.float64) - 1.5) * MEGACAM_CCD_NY + (y - 0.5 * MEGACAM_CCD_NY)) * pix_deg
    r_deg = np.hypot(x_deg, y_deg)
    phi_rad = np.arctan2(y_deg, x_deg)
    return x_deg, y_deg, r_deg, phi_rad


def project_radial_tangential_ellipticity(
    g1: np.ndarray,
    g2: np.ndarray,
    phi_rad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Project Cartesian (g1, g2) into tangential (g_t) and cross (g_x) components around origin.

    Convention:
      g_t = -(g1 cos(2 phi) + g2 sin(2 phi))  (>0 tangential, <0 radial)
      g_x =  (g1 sin(2 phi) - g2 cos(2 phi))  (45-degree cross mode)
    """
    c2 = np.cos(2.0 * phi_rad)
    s2 = np.sin(2.0 * phi_rad)
    g1_a = np.asarray(g1, dtype=np.float64)
    g2_a = np.asarray(g2, dtype=np.float64)
    g_t = -(g1_a * c2 + g2_a * s2)
    g_x = g1_a * s2 - g2_a * c2
    return g_t, g_x


@dataclass(frozen=True)
class FocalPlaneOpticsModelComparison:
    """Weighted model comparison separating 3 physical origins of MegaCam chromatic PSF slope."""

    n_ccds: int
    uniform_slope: float
    uniform_slope_se: float
    uniform_chi2: float
    uniform_dof: int
    intrinsic_chip_scatter: float
    radial_quad_c0: float
    radial_quad_c2_per_deg2: float
    radial_quad_c2_se: float
    radial_quad_chi2: float
    radial_quad_dof: int
    row_inner_mean: float
    row_outer_mean: float
    row_ear_mean: float
    row_outer_minus_inner: float
    row_outer_minus_inner_se: float
    row_ear_minus_inner: float
    row_ear_minus_inner_se: float
    row_step_chi2: float
    row_step_dof: int
    tilt_2d_c0: float
    tilt_2d_cx_per_deg: float
    tilt_2d_cx_se: float
    tilt_2d_cy_per_deg: float
    tilt_2d_cy_se: float
    tilt_2d_chi2: float
    tilt_2d_dof: int
    tilt_2d_resid_chip_scatter: float
    aic_uniform: float
    aic_radial_quad: float
    aic_row_step: float
    aic_tilt_2d: float
    bic_uniform: float
    bic_radial_quad: float
    bic_row_step: float
    bic_tilt_2d: float
    preferred_model: str


def fit_focal_plane_chromatic_models(
    ccd_nb: np.ndarray,
    r_fp_deg: np.ndarray,
    slopes: np.ndarray,
    slope_se: np.ndarray,
) -> FocalPlaneOpticsModelComparison:
    """Compare uniform floor vs smooth radial corrector (c0 + c2 r^2) vs discrete row/ear steps
    vs 2D focal-plane tilt (c0 + cx*x + cy*y, longitudinal chromatic aberration x focus wedge)
    across the 40 MegaCam CCDs using inverse-variance weighted least squares + AIC/BIC.
    """
    ccd = np.asarray(ccd_nb, dtype=np.int32)
    r = np.asarray(r_fp_deg, dtype=np.float64)
    y = np.asarray(slopes, dtype=np.float64)
    se = np.asarray(slope_se, dtype=np.float64)
    ok = np.isfinite(r) & np.isfinite(y) & np.isfinite(se) & (se > 0)
    ccd, r, y, se = ccd[ok], r[ok], y[ok], se[ok]
    n = len(y)
    if n < 4:
        raise ValueError("Need at least 4 valid CCDs to compare focal-plane models.")
    w = 1.0 / (se * se)
    _, _, reg = megacam_ccd_grid_position(ccd)
    x_c, y_c, _, _ = megacam_focal_plane_coords(
        ccd, np.full(n, 0.5 * MEGACAM_CCD_NX), np.full(n, 0.5 * MEGACAM_CCD_NY)
    )

    def _wls(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        Xw = X * w[:, None]
        cov = np.linalg.inv(X.T @ Xw)
        beta = cov @ (Xw.T @ y)
        resid = y - X @ beta
        chi2 = float(np.sum(w * resid * resid))
        return beta, np.sqrt(np.maximum(np.diag(cov), 0.0)), chi2

    w_sum = float(np.sum(w))
    w2_sum = float(np.sum(w * w))
    c_dl = w_sum - w2_sum / max(w_sum, 1e-30)

    # 1. Uniform floor (k=1)
    X_uni = np.ones((n, 1), dtype=np.float64)
    b_uni, se_uni, chi2_uni = _wls(X_uni)
    dof_uni = n - 1
    tau2 = max(0.0, (chi2_uni - dof_uni) / max(c_dl, 1e-30))
    sigma_chip = float(np.sqrt(tau2))

    # 2. Smooth radial quadratic wide-field corrector (k=2): s0 + s2 * r_fp^2
    X_rad = np.column_stack([np.ones(n, dtype=np.float64), r * r])
    b_rad, se_rad, chi2_rad = _wls(X_rad)
    dof_rad = n - 2

    # 3. Discrete row/ear step model (k=3): inner_rows (reg=0), outer_rows (reg=1), ears (reg=2)
    X_row = np.column_stack([
        (reg == 0).astype(np.float64),
        (reg == 1).astype(np.float64),
        (reg == 2).astype(np.float64),
    ])
    b_row, se_row, chi2_row = _wls(X_row)
    dof_row = n - 3

    # 4. 2D focal-plane tilt (k=3): c0 + cx * x_fp + cy * y_fp (LCA coupled to focal-plane tilt!)
    X_tilt = np.column_stack([np.ones(n, dtype=np.float64), x_c, y_c])
    b_tilt, se_tilt, chi2_tilt = _wls(X_tilt)
    dof_tilt = n - 3
    tau2_tilt = max(0.0, (chi2_tilt - dof_tilt) / max(c_dl, 1e-30))
    sigma_chip_tilt = float(np.sqrt(tau2_tilt))

    # Information criteria (chi2 + 2k for AIC, chi2 + k ln(n) for BIC)
    aic_u = chi2_uni + 2.0 * 1
    aic_r = chi2_rad + 2.0 * 2
    aic_s = chi2_row + 2.0 * 3
    aic_t = chi2_tilt + 2.0 * 3
    bic_u = chi2_uni + np.log(n) * 1
    bic_r = chi2_rad + np.log(n) * 2
    bic_s = chi2_row + np.log(n) * 3
    bic_t = chi2_tilt + np.log(n) * 3

    aics = {
        "uniform_floor": aic_u,
        "radial_corrector": aic_r,
        "row_ear_steps": aic_s,
        "focal_plane_tilt_2d": aic_t,
    }
    preferred = min(aics, key=aics.get)  # type: ignore[arg-type]

    return FocalPlaneOpticsModelComparison(
        n_ccds=int(n),
        uniform_slope=float(b_uni[0]),
        uniform_slope_se=float(se_uni[0]),
        uniform_chi2=chi2_uni,
        uniform_dof=int(dof_uni),
        intrinsic_chip_scatter=sigma_chip,
        radial_quad_c0=float(b_rad[0]),
        radial_quad_c2_per_deg2=float(b_rad[1]),
        radial_quad_c2_se=float(se_rad[1]),
        radial_quad_chi2=chi2_rad,
        radial_quad_dof=int(dof_rad),
        row_inner_mean=float(b_row[0]),
        row_outer_mean=float(b_row[1]),
        row_ear_mean=float(b_row[2]),
        row_outer_minus_inner=float(b_row[1] - b_row[0]),
        row_outer_minus_inner_se=float(np.hypot(se_row[1], se_row[0])),
        row_ear_minus_inner=float(b_row[2] - b_row[0]),
        row_ear_minus_inner_se=float(np.hypot(se_row[2], se_row[0])),
        row_step_chi2=chi2_row,
        row_step_dof=int(dof_row),
        tilt_2d_c0=float(b_tilt[0]),
        tilt_2d_cx_per_deg=float(b_tilt[1]),
        tilt_2d_cx_se=float(se_tilt[1]),
        tilt_2d_cy_per_deg=float(b_tilt[2]),
        tilt_2d_cy_se=float(se_tilt[2]),
        tilt_2d_chi2=chi2_tilt,
        tilt_2d_dof=int(dof_tilt),
        tilt_2d_resid_chip_scatter=sigma_chip_tilt,
        aic_uniform=float(aic_u),
        aic_radial_quad=float(aic_r),
        aic_row_step=float(aic_s),
        aic_tilt_2d=float(aic_t),
        bic_uniform=float(bic_u),
        bic_radial_quad=float(bic_r),
        bic_row_step=float(bic_s),
        bic_tilt_2d=float(bic_t),
        preferred_model=preferred,
    )


def predict_qso_chromatic_dt_rel(
    qso_gr: np.ndarray,
    *,
    star_gr_samples: np.ndarray,
    alpha_eff: float = -0.4293,
    zenith_deg: float = 35.0,
    psf_fwhm_arcsec: float = 0.69,
    sed_lib: MegacamSEDLibrary | None = None,
) -> tuple[np.ndarray, float]:
    """Zero-free-parameter prediction of MegaCam PSF size residual dT/T for unresolved blue
    quasars relative to the UNIONS PSF star population, using power-law QSO SEDs matched to
    observed (g-r) and Burst 12's BFE-deconfounded empirical MegaCam chromatic kernel alpha_eff.

    Returns (dt_rel_pred_per_qso, t_star_ref_rel).
    """
    lib = sed_lib if sed_lib is not None else load_megacam_sed_library()
    q_pts = np.linspace(0.05, 0.95, 19)
    star_q = np.quantile(np.asarray(star_gr_samples, dtype=np.float64), q_pts)
    w_star = np.mean([lib.star_photon_weights_from_gr(float(c)) for c in star_q], axis=0)
    t_star = float(
        lib.chromatic_psf_moments(
            w_star, kolmogorov_alpha=alpha_eff, zenith_deg=zenith_deg, psf_fwhm_arcsec=psf_fwhm_arcsec
        )["total_t_rel"]
    )

    # Build a smooth lookup table mapping power-law QSO continuum f_lambda ~ lambda^beta
    # to synthetic MegaCam (g-r) color and chromatic PSF size T_rel(beta)
    beta_grid = np.linspace(-3.5, 2.5, 121)
    wave_a = np.linspace(3500.0, 9500.0, 601)
    gr_grid = np.empty_like(beta_grid)
    t_grid = np.empty_like(beta_grid)
    for i, beta in enumerate(beta_grid):
        f_lam = (wave_a / 6200.0) ** beta
        fg = _synth_ab_flux(wave_a, f_lam, lib.bp_g_w, lib.bp_g_r)
        fr = _synth_ab_flux(wave_a, f_lam, lib.bp_r_w, lib.bp_r_r)
        gr_grid[i] = -2.5 * np.log10(max(fg / max(fr, 1e-30), 1e-30))
        w_q = lib._flam_to_r_photon_weights(wave_a, f_lam)
        t_grid[i] = float(
            lib.chromatic_psf_moments(
                w_q, kolmogorov_alpha=alpha_eff, zenith_deg=zenith_deg, psf_fwhm_arcsec=psf_fwhm_arcsec
            )["total_t_rel"]
        )

    order = np.argsort(gr_grid)
    gr_sorted = gr_grid[order]
    t_sorted = t_grid[order]
    q_gr = np.asarray(qso_gr, dtype=np.float64)
    t_qso = np.interp(np.clip(q_gr, gr_sorted[0], gr_sorted[-1]), gr_sorted, t_sorted)
    dt_pred = (t_qso - t_star) / t_star
    return dt_pred, t_star


@dataclass(frozen=True)
class FocalPlaneChromaticBiasImpact:
    """Propagated impact of 40-CCD focal-plane chromatic slope variation on shear bias."""

    bin_name: str
    uniform_2col_dm: float
    focalplane_2col_dm_mean: float
    focalplane_2col_dm_ccd_std: float
    focalplane_2col_dm_ccd_max_abs: float
    focalplane_2col_dm_outer_minus_inner: float
    uniform_delta_cl_max_abs: float
    focalplane_extra_cl_rms: float
    uniform_2col_sufficient: bool


def evaluate_focal_plane_chromatic_shear_impact(
    bin_name: str,
    *,
    ccd_slopes: np.ndarray,
    ccd_nb: np.ndarray,
    mean_star_slope: float,
    dm_uncorr_all: float,
    dm_2col_uniform_all: float,
    uniform_delta_cl_max_abs: float,
    ccd_weights: np.ndarray | None = None,
    budget_limit: float = 1.5e-3,
) -> FocalPlaneChromaticBiasImpact:
    """Propagate measured 40-CCD chromatic slope variation s_c around mean s_bar into per-CCD
    residual multiplicative bias under a uniform 2-color correction vs a 40-CCD template.

    If a uniform 2-color template cancels the focal-plane-averaged chromatic bias dm_uncorr_all
    down to dm_2col_uniform_all, then on CCD c whose true chromatic slope is s_c = (1 + eps_c) s_bar,
    the uncancelled chromatic mismatch is:
        dm_resid(c) = dm_2col_uniform_all + eps_c * dm_uncorr_all,
    where eps_c = (s_c - s_bar) / s_bar.
    """
    s_c = np.asarray(ccd_slopes, dtype=np.float64)
    ccd = np.asarray(ccd_nb, dtype=np.int32)
    w = np.ones_like(s_c) if ccd_weights is None else np.asarray(ccd_weights, dtype=np.float64)
    w = w / np.sum(w)
    eps = (s_c - mean_star_slope) / mean_star_slope
    dm_ccd = dm_2col_uniform_all + eps * dm_uncorr_all

    _, _, reg = megacam_ccd_grid_position(ccd)
    m_in = reg == 0
    m_out = reg == 1
    dm_in = float(np.sum(w[m_in] * dm_ccd[m_in]) / np.sum(w[m_in])) if np.any(m_in) else float("nan")
    dm_out = float(np.sum(w[m_out] * dm_ccd[m_out]) / np.sum(w[m_out])) if np.any(m_out) else float("nan")

    dm_mean = float(np.sum(w * dm_ccd))
    dm_std = float(np.sqrt(np.sum(w * (dm_ccd - dm_mean) ** 2)))
    dm_max = float(np.max(np.abs(dm_ccd)))

    # On coadd sky with ~5 dithered exposures per point, focal-plane CCD variance averages down
    # by 1/sqrt(N_exp) in the mean, while its spatial power contribution scales as dm_std^2 / N_exp.
    # Conservatively report both single-exposure max |dm_ccd| and 2*dm_std as focal-plane C_ell RMS bound.
    extra_cl_rms = float(2.0 * dm_std)
    sufficient = bool(dm_max < budget_limit and (uniform_delta_cl_max_abs + extra_cl_rms) < 3.0e-3)

    return FocalPlaneChromaticBiasImpact(
        bin_name=bin_name,
        uniform_2col_dm=float(dm_2col_uniform_all),
        focalplane_2col_dm_mean=dm_mean,
        focalplane_2col_dm_ccd_std=dm_std,
        focalplane_2col_dm_ccd_max_abs=dm_max,
        focalplane_2col_dm_outer_minus_inner=float(dm_out - dm_in),
        uniform_delta_cl_max_abs=float(uniform_delta_cl_max_abs),
        focalplane_extra_cl_rms=extra_cl_rms,
        uniform_2col_sufficient=sufficient,
    )
